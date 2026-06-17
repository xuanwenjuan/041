import numpy as np
import threading
from typing import Dict, List, Optional, Any, Tuple
from collections import deque

from ..environment import MicrogridEnv
from ..algorithms import MAPPO
from ..config import settings


class HumanMachineCoordinator:
    def __init__(self, mappo: MAPPO = None, env: MicrogridEnv = None):
        self.mappo = mappo
        self.env = env
        self._lock = threading.Lock()
        self._agent_names = MicrogridEnv.AGENT_NAMES
        self._locked_agents: Dict[str, bool] = {agent: False for agent in self._agent_names}
        self._manual_actions: Dict[str, np.ndarray] = {}
        self._telemetry_history: deque = deque(maxlen=1000)
        self._operation_mode: str = "auto"
        self._external_obs_override: Optional[Dict[str, np.ndarray]] = None
        self._initialize_default_actions()

    def _initialize_default_actions(self):
        for agent in self._agent_names:
            if agent in ["pv", "diesel", "flex_load"]:
                self._manual_actions[agent] = np.array([0.5], dtype=np.float32)
            else:
                self._manual_actions[agent] = np.array([0.0], dtype=np.float32)

    def _ensure_initialized(self):
        if not self.mappo:
            self.mappo = MAPPO(
                agent_names=self._agent_names,
                obs_dim=10,
                action_dim=1,
                device=settings.DEVICE
            )
        if not self.env:
            self.env = MicrogridEnv(max_steps=settings.MAX_STEPS)

    def lock_agent(self, agent_name: str, manual_action: Optional[List[float]] = None) -> Dict[str, Any]:
        if agent_name not in self._agent_names:
            return {"success": False, "error": f"Unknown agent: {agent_name}"}
        with self._lock:
            self._locked_agents[agent_name] = True
            if manual_action is not None:
                self._manual_actions[agent_name] = np.array(manual_action, dtype=np.float32)
            self._update_operation_mode()
            return {
                "success": True,
                "agent": agent_name,
                "locked": True,
                "manual_action": self._manual_actions[agent_name].tolist(),
                "operation_mode": self._operation_mode
            }

    def unlock_agent(self, agent_name: str) -> Dict[str, Any]:
        if agent_name not in self._agent_names:
            return {"success": False, "error": f"Unknown agent: {agent_name}"}
        with self._lock:
            self._locked_agents[agent_name] = False
            self._update_operation_mode()
            return {
                "success": True,
                "agent": agent_name,
                "locked": False,
                "operation_mode": self._operation_mode
            }

    def set_manual_action(self, agent_name: str, action: List[float]) -> Dict[str, Any]:
        if agent_name not in self._agent_names:
            return {"success": False, "error": f"Unknown agent: {agent_name}"}
        if not self._locked_agents.get(agent_name, False):
            return {"success": False, "error": f"Agent {agent_name} is not locked. Lock it first."}
        with self._lock:
            action_arr = np.array(action, dtype=np.float32)
            action_arr = self._clip_action(agent_name, action_arr)
            self._manual_actions[agent_name] = action_arr
            return {
                "success": True,
                "agent": agent_name,
                "manual_action": self._manual_actions[agent_name].tolist()
            }

    def _clip_action(self, agent_name: str, action: np.ndarray) -> np.ndarray:
        if agent_name in ["pv", "diesel", "flex_load"]:
            return np.clip(action, 0.0, 1.0)
        elif agent_name == "bess":
            return np.clip(action, -1.0, 1.0)
        return action

    def _update_operation_mode(self):
        locked_count = sum(self._locked_agents.values())
        if locked_count == 0:
            self._operation_mode = "auto"
        elif locked_count == len(self._agent_names):
            self._operation_mode = "manual"
        else:
            self._operation_mode = "semi_auto"

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "operation_mode": self._operation_mode,
                "locked_agents": {
                    agent: {
                        "locked": locked,
                        "manual_action": self._manual_actions[agent].tolist() if locked else None,
                        "control_source": "manual" if locked else "ai"
                    }
                    for agent, locked in self._locked_agents.items()
                }
            }

    def get_hybrid_actions(self, observations: Dict[str, np.ndarray],
                          deterministic: bool = True) -> Dict[str, np.ndarray]:
        self._ensure_initialized()
        with self._lock:
            effective_obs = observations
            if self._external_obs_override is not None:
                effective_obs = self._external_obs_override
        ai_actions, _, _ = self.mappo.select_actions(effective_obs, deterministic=deterministic)
        hybrid_actions = {}
        with self._lock:
            for agent in self._agent_names:
                if self._locked_agents.get(agent, False):
                    hybrid_actions[agent] = self._manual_actions[agent].copy()
                else:
                    hybrid_actions[agent] = ai_actions[agent]
        return hybrid_actions

    def step_with_hybrid_control(self, observations: Dict[str, np.ndarray],
                                  deterministic: bool = True) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        self._ensure_initialized()
        actions = self.get_hybrid_actions(observations, deterministic=deterministic)
        next_obs, rewards, terminated, truncated, info = self.env.step(actions)
        return actions, next_obs, rewards, info

    def reset(self, seed: int = None) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        self._ensure_initialized()
        return self.env.reset(seed=seed)

    def set_external_telemetry(self, telemetry: Dict[str, Any]) -> Dict[str, Any]:
        self._ensure_initialized()
        timestamp = telemetry.get("timestamp", None)
        solar = telemetry.get("solar_irradiance", None)
        load = telemetry.get("total_load", None)
        price = telemetry.get("electricity_price", None)
        soc = telemetry.get("bess_soc", None)
        voltage = telemetry.get("voltage_pu", None)
        hour = telemetry.get("hour_of_day", None)
        step_val = telemetry.get("step_of_day", None)

        if any(v is not None for v in [solar, load, price, soc, voltage, hour, step_val]):
            solar_norm = np.clip(solar / 1000.0, 0.0, 1.0) if solar is not None else 0.0
            price_val = price if price is not None else 1.0
            load_val = load if load is not None else 150.0
            soc_val = np.clip(soc, 0.0, 1.0) if soc is not None else 0.5
            hour_norm = (hour / 24.0) if hour is not None else 0.5
            step_norm = (step_val / 24.0) if step_val is not None else 0.0

            obs_arr = np.array([
                solar_norm, price_val, load_val, soc_val,
                hour_norm, step_norm,
                self.env.pv_rated, self.env.bess_capacity,
                self.env.diesel_rated, self.env.flex_load_base
            ], dtype=np.float32)
            self._external_obs_override = {agent: obs_arr.copy() for agent in self._agent_names}

            if soc is not None:
                self.env.bess_soc = np.clip(soc, self.env.bess_soc_min, self.env.bess_soc_max)

        record = {
            "timestamp": timestamp,
            "solar_irradiance": solar,
            "total_load": load,
            "electricity_price": price,
            "bess_soc": soc,
            "voltage_pu": voltage,
            "received": True
        }
        self._telemetry_history.append(record)
        return record

    def get_telemetry_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        history = list(self._telemetry_history)
        return history[-limit:]

    def run_semi_auto_episode(self, max_steps: int = None) -> List[Dict[str, Any]]:
        self._ensure_initialized()
        max_steps = max_steps or settings.MAX_STEPS
        observations, info = self.reset()
        history = [{**info, "control_sources": self._get_control_sources()}]
        for step in range(max_steps):
            actions = self.get_hybrid_actions(observations, deterministic=True)
            observations, rewards, terminated, truncated, info = self.env.step(actions)
            info["rewards"] = rewards
            info["actions"] = {k: v.tolist() for k, v in actions.items()}
            info["control_sources"] = self._get_control_sources()
            history.append(info)
            if terminated or truncated:
                break
        return history

    def _get_control_sources(self) -> Dict[str, str]:
        return {
            agent: "manual" if self._locked_agents.get(agent, False) else "ai"
            for agent in self._agent_names
        }
