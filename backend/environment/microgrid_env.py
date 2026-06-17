import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, Tuple, List, Any


class MicrogridEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "name": "MicrogridEnv-v0"}

    AGENT_NAMES = ["pv", "bess", "diesel", "flex_load"]

    def __init__(self, max_steps: int = 24, seed: int = None):
        super().__init__()
        self.max_steps = max_steps
        self.current_step = 0
        self.rng = np.random.RandomState(seed)

        self._init_physical_params()
        self._init_action_spaces()
        self._init_observation_spaces()

    def _init_physical_params(self):
        self.pv_rated = 100.0
        self.bess_capacity = 500.0
        self.bess_soc = 0.5
        self.bess_soc_min = 0.1
        self.bess_soc_max = 0.9
        self.bess_charge_max = 50.0
        self.bess_discharge_max = 50.0
        self.bess_efficiency = 0.95
        self.diesel_rated = 200.0
        self.diesel_min_output = 40.0
        self.diesel_fuel_cost = 0.3
        self.diesel_co2_emission = 0.8
        self.flex_load_base = 150.0
        self.flex_load_min = 100.0
        self.flex_load_max = 250.0
        self.grid_import_max = 300.0
        self.grid_export_max = 200.0
        self.base_voltage = 1.0

    def _init_action_spaces(self):
        self.action_spaces = {
            "pv": spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
            "bess": spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32),
            "diesel": spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
            "flex_load": spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
        }
        self.action_space = spaces.Dict(self.action_spaces)

    def _init_observation_spaces(self):
        self.observation_spaces = {
            "pv": spaces.Box(low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32),
            "bess": spaces.Box(low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32),
            "diesel": spaces.Box(low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32),
            "flex_load": spaces.Box(low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32),
        }
        self.observation_space = spaces.Dict(self.observation_spaces)

    def _generate_solar_irradiance(self, step: int) -> float:
        hour = step % 24
        base = max(0.0, np.sin((hour - 6) * np.pi / 12))
        noise = self.rng.normal(0, 0.05)
        return max(0.0, min(1.0, base + noise))

    def _generate_electricity_price(self, step: int) -> float:
        hour = step % 24
        if 7 <= hour <= 11 or 17 <= hour <= 21:
            base_price = 1.5
        elif 23 <= hour or hour <= 5:
            base_price = 0.5
        else:
            base_price = 1.0
        noise = self.rng.normal(0, 0.1)
        return max(0.3, base_price + noise)

    def _generate_load(self, step: int) -> float:
        hour = step % 24
        daily_pattern = 0.7 + 0.3 * np.sin((hour - 8) * np.pi / 12)
        base_load = self.flex_load_base * daily_pattern
        noise = self.rng.normal(0, 15.0)
        return max(50.0, base_load + noise)

    def _get_shared_observation(self) -> np.ndarray:
        solar = self._generate_solar_irradiance(self.current_step)
        price = self._generate_electricity_price(self.current_step)
        load = self._generate_load(self.current_step)
        hour_norm = (self.current_step % 24) / 24.0
        step_norm = self.current_step / self.max_steps
        return np.array(
            [solar, price, load, self.bess_soc, hour_norm, step_norm,
             self.pv_rated, self.bess_capacity, self.diesel_rated, self.flex_load_base],
            dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        self.current_step = 0
        self.bess_soc = 0.5
        self.power_flow_history = []
        obs = self._get_shared_observation()
        observations = {agent: obs.copy() for agent in self.AGENT_NAMES}
        info = self._get_info()
        return observations, info

    def step(self, actions: Dict[str, np.ndarray]):
        pv_action = float(np.clip(actions["pv"][0], 0.0, 1.0))
        bess_action = float(np.clip(actions["bess"][0], -1.0, 1.0))
        diesel_action = float(np.clip(actions["diesel"][0], 0.0, 1.0))
        flex_action = float(np.clip(actions["flex_load"][0], 0.0, 1.0))

        solar = self._generate_solar_irradiance(self.current_step)
        price = self._generate_electricity_price(self.current_step)
        base_load = self._generate_load(self.current_step)

        pv_output = pv_action * solar * self.pv_rated

        if bess_action >= 0:
            bess_power = -bess_action * self.bess_charge_max
            new_soc = self.bess_soc - bess_power * 0.95 / self.bess_capacity
        else:
            bess_power = bess_action * self.bess_discharge_max
            new_soc = self.bess_soc + bess_power / (0.95 * self.bess_capacity)
        new_soc = np.clip(new_soc, self.bess_soc_min, self.bess_soc_max)
        actual_bess_power = (self.bess_soc - new_soc) * self.bess_capacity
        self.bess_soc = new_soc

        diesel_output = diesel_action * self.diesel_rated
        diesel_output = max(self.diesel_min_output if diesel_output > 0 else 0.0,
                            min(self.diesel_rated, diesel_output))

        flex_load = self.flex_load_min + flex_action * (self.flex_load_max - self.flex_load_min)
        non_flex_load = base_load * 0.6
        total_load = non_flex_load + flex_load

        total_generation = pv_output - actual_bess_power + diesel_output
        grid_power = total_load - total_generation
        grid_power = np.clip(grid_power, -self.grid_export_max, self.grid_import_max)

        voltage_pu = self._calculate_voltage(pv_output, -actual_bess_power, diesel_output, total_load, grid_power)

        cost = self._calculate_cost(price, grid_power, diesel_output, pv_output, flex_load, base_load)
        emission = diesel_output * self.diesel_co2_emission * 0.001
        penalty = self._calculate_penalty(grid_power, diesel_output, voltage_pu)

        reward = -cost - 0.1 * emission - penalty

        self.power_flow_history.append({
            "step": self.current_step,
            "pv": pv_output,
            "bess": actual_bess_power,
            "diesel": diesel_output,
            "flex_load": flex_load,
            "grid": grid_power,
            "load": total_load,
            "voltage": voltage_pu,
            "price": price,
            "solar": solar,
            "reward": float(reward)
        })

        self.current_step += 1
        truncated = self.current_step >= self.max_steps
        terminated = False

        obs = self._get_shared_observation()
        observations = {agent: obs.copy() for agent in self.AGENT_NAMES}
        rewards = {agent: float(reward) for agent in self.AGENT_NAMES}
        info = self._get_info(pv_output, actual_bess_power, diesel_output, flex_load,
                              total_load, grid_power, voltage_pu, price, solar, cost, emission)

        return observations, rewards, terminated, truncated, info

    def _calculate_voltage(self, pv, bess, diesel, load, grid) -> float:
        power_diff = (pv + bess + diesel + grid) - load
        voltage_drop = 0.01 * power_diff / self.pv_rated
        return float(np.clip(self.base_voltage - voltage_drop, 0.9, 1.1))

    def _calculate_cost(self, price, grid_power, diesel_output, pv_output, flex_load, base_load) -> float:
        if grid_power > 0:
            grid_cost = grid_power * price
        else:
            grid_cost = grid_power * price * 0.8
        fuel_cost = diesel_output * self.diesel_fuel_cost
        flex_deviation_penalty = abs(flex_load - self.flex_load_base) * 0.05
        return float(grid_cost + fuel_cost + flex_deviation_penalty)

    def _calculate_penalty(self, grid_power, diesel_output, voltage_pu) -> float:
        penalty = 0.0
        if abs(grid_power) > 0.9 * self.grid_import_max:
            penalty += 10.0
        if voltage_pu < 0.92 or voltage_pu > 1.08:
            penalty += 20.0 * abs(voltage_pu - 1.0)
        return float(penalty)

    def _get_info(self, pv=0.0, bess=0.0, diesel=0.0, flex=0.0, load=0.0, grid=0.0,
                  voltage=1.0, price=1.0, solar=0.0, cost=0.0, emission=0.0) -> Dict[str, Any]:
        return {
            "step": self.current_step,
            "pv_output": float(pv),
            "bess_power": float(bess),
            "diesel_output": float(diesel),
            "flex_load": float(flex),
            "total_load": float(load),
            "grid_power": float(grid),
            "voltage_pu": float(voltage),
            "electricity_price": float(price),
            "solar_irradiance": float(solar),
            "soc": float(self.bess_soc),
            "cost": float(cost),
            "emission": float(emission),
            "power_flow": {
                "nodes": [
                    {"id": "pv", "type": "pv", "power": float(pv), "voltage": float(voltage)},
                    {"id": "bess", "type": "bess", "power": float(-bess), "voltage": float(voltage), "soc": float(self.bess_soc)},
                    {"id": "diesel", "type": "diesel", "power": float(diesel), "voltage": float(voltage)},
                    {"id": "flex_load", "type": "load", "power": float(-flex), "voltage": float(voltage)},
                    {"id": "grid", "type": "grid", "power": float(grid), "voltage": float(voltage)},
                    {"id": "bus", "type": "bus", "power": 0.0, "voltage": float(voltage)},
                ],
                "lines": [
                    {"id": "l1", "from": "pv", "to": "bus", "power": float(pv)},
                    {"id": "l2", "from": "bess", "to": "bus", "power": float(-bess)},
                    {"id": "l3", "from": "diesel", "to": "bus", "power": float(diesel)},
                    {"id": "l4", "from": "bus", "to": "flex_load", "power": float(flex)},
                    {"id": "l5", "from": "bus", "to": "grid", "power": float(grid)},
                ]
            }
        }

    def get_power_flow_history(self) -> List[Dict[str, Any]]:
        return self.power_flow_history.copy()
