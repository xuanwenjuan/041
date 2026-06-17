import numpy as np
import threading
from typing import Dict, List, Optional, Any, Tuple, Callable
from collections import deque

from ..environment import MicrogridEnv
from ..algorithms import MAPPO
from ..config import settings


class BaselineStrategy:
    def __init__(self, strategy_type: str = "pid"):
        self.strategy_type = strategy_type
        self._integral = 0.0
        self._prev_error = 0.0
        self._kp = 0.5
        self._ki = 0.05
        self._kd = 0.1

    def reset(self):
        self._integral = 0.0
        self._prev_error = 0.0

    def _pid_control(self, setpoint: float, measurement: float, dt: float = 1.0) -> float:
        error = setpoint - measurement
        self._integral += error * dt
        derivative = (error - self._prev_error) / dt
        output = self._kp * error + self._ki * self._integral + self._kd * derivative
        self._prev_error = error
        return np.clip(output, 0.0, 1.0)

    def _equal_incremental_cost(self, obs: Dict[str, np.ndarray], agent_name: str) -> float:
        obs_arr = obs[agent_name]
        load = obs_arr[2]
        price = obs_arr[1]

        if agent_name == "pv":
            return np.clip(obs_arr[0], 0.0, 1.0)
        elif agent_name == "bess":
            soc = obs_arr[3]
            if price < 0.5 and soc < 0.8:
                return -np.clip((0.8 - soc), 0.0, 1.0)
            elif price > 0.7 and soc > 0.3:
                return np.clip((soc - 0.3), 0.0, 1.0)
            return 0.0
        elif agent_name == "diesel":
            solar = obs_arr[0]
            renewable_penetration = solar * 0.5
            load_deficit = max(0.0, load - renewable_penetration)
            return np.clip(load_deficit * 1.2, 0.0, 1.0)
        elif agent_name == "flex_load":
            hour_norm = obs_arr[4]
            is_peak = hour_norm > 0.6 and hour_norm < 0.8
            return 0.1 if is_peak else 0.8
        return 0.5

    def _rule_based(self, obs: Dict[str, np.ndarray], agent_name: str) -> float:
        obs_arr = obs[agent_name]
        solar = obs_arr[0]
        price = obs_arr[1]
        load = obs_arr[2]
        soc = obs_arr[3]

        if agent_name == "pv":
            return np.clip(solar, 0.0, 1.0)
        elif agent_name == "bess":
            if price < 0.4 and soc < 0.7:
                return -0.5
            elif price > 0.8 and soc > 0.3:
                return 0.5
            return 0.0
        elif agent_name == "diesel":
            solar_contribution = solar * 0.6
            deficit = max(0.0, load - solar_contribution)
            return np.clip(deficit * 1.5, 0.0, 1.0)
        elif agent_name == "flex_load":
            if price > 0.7:
                return 0.2
            return 0.7
        return 0.5

    def select_actions(self, observations: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        actions = {}
        agent_names = MicrogridEnv.AGENT_NAMES
        for agent in agent_names:
            if self.strategy_type == "pid":
                obs_arr = observations[agent]
                load = obs_arr[2]
                val = self._pid_control(setpoint=0.5, measurement=load)
                if agent == "bess":
                    val = (val - 0.5) * 2.0
                actions[agent] = np.array([val], dtype=np.float32)
            elif self.strategy_type == "equal_increment":
                val = self._equal_incremental_cost(observations, agent)
                actions[agent] = np.array([val], dtype=np.float32)
            else:
                val = self._rule_based(observations, agent)
                actions[agent] = np.array([val], dtype=np.float32)
        return actions


class StrategyComparisonEngine:
    def __init__(self, mappo: MAPPO = None):
        self.mappo = mappo
        self._agent_names = MicrogridEnv.AGENT_NAMES
        self._lock = threading.Lock()
        self._comparison_running = False
        self._comparison_thread: Optional[threading.Thread] = None
        self._current_comparison: Optional[Dict[str, Any]] = None
        self._realtime_callback: Optional[Callable] = None

    def _ensure_initialized(self):
        if not self.mappo:
            self.mappo = MAPPO(
                agent_names=self._agent_names,
                obs_dim=10,
                action_dim=1,
                device=settings.DEVICE
            )

    def set_realtime_callback(self, callback: Callable):
        self._realtime_callback = callback

    def run_comparison(self, max_steps: int = 48,
                       baseline_type: str = "equal_increment",
                       seed: int = 42,
                       realtime: bool = False) -> Dict[str, Any]:
        self._ensure_initialized()

        env_marl = MicrogridEnv(max_steps=max_steps, seed=seed)
        env_baseline = MicrogridEnv(max_steps=max_steps, seed=seed)
        baseline = BaselineStrategy(strategy_type=baseline_type)

        obs_marl, info_marl = env_marl.reset(seed=seed)
        obs_baseline, info_baseline = env_baseline.reset(seed=seed)
        baseline.reset()

        marl_history = [{**info_marl, "reward_cumulative": 0.0}]
        baseline_history = [{**info_baseline, "reward_cumulative": 0.0}]
        marl_cum_reward = 0.0
        baseline_cum_reward = 0.0

        for step in range(max_steps):
            with self._lock:
                actions_marl, _, _ = self.mappo.select_actions(obs_marl, deterministic=True)
                actions_baseline = baseline.select_actions(obs_baseline)

            obs_marl, rewards_marl, term_m, trunc_m, info_m = env_marl.step(actions_marl)
            obs_baseline, rewards_b, term_b, trunc_b, info_b = env_baseline.step(actions_baseline)

            marl_step_reward = rewards_marl.get("pv", 0.0)
            baseline_step_reward = rewards_b.get("pv", 0.0)
            marl_cum_reward += marl_step_reward
            baseline_cum_reward += baseline_step_reward

            info_m["rewards"] = rewards_marl
            info_m["actions"] = {k: v.tolist() for k, v in actions_marl.items()}
            info_m["reward_cumulative"] = marl_cum_reward
            info_m["step_reward"] = marl_step_reward
            marl_history.append(info_m)

            info_b["rewards"] = rewards_b
            info_b["actions"] = {k: v.tolist() for k, v in actions_baseline.items()}
            info_b["reward_cumulative"] = baseline_cum_reward
            info_b["step_reward"] = baseline_step_reward
            baseline_history.append(info_b)

            if realtime and self._realtime_callback:
                self._realtime_callback({
                    "step": step,
                    "marl": info_m,
                    "baseline": info_b,
                    "marl_cumulative": marl_cum_reward,
                    "baseline_cumulative": baseline_cum_reward
                })

            if term_m or trunc_m or term_b or trunc_b:
                break

        comparison_result = {
            "baseline_type": baseline_type,
            "max_steps": max_steps,
            "seed": seed,
            "marl": {
                "final_cumulative_reward": marl_cum_reward,
                "steps": marl_history
            },
            "baseline": {
                "final_cumulative_reward": baseline_cum_reward,
                "steps": baseline_history
            },
            "comparison": {
                "reward_difference": marl_cum_reward - baseline_cum_reward,
                "marl_outperforms": marl_cum_reward > baseline_cum_reward,
                "improvement_pct": ((marl_cum_reward - baseline_cum_reward) / abs(baseline_cum_reward)) * 100 if baseline_cum_reward != 0 else 0.0
            },
            "cumulative_rewards": {
                "marl": [h["reward_cumulative"] for h in marl_history],
                "baseline": [h["reward_cumulative"] for h in baseline_history]
            },
            "step_rewards": {
                "marl": [h.get("step_reward", 0.0) for h in marl_history],
                "baseline": [h.get("step_reward", 0.0) for h in baseline_history]
            }
        }

        with self._lock:
            self._current_comparison = comparison_result

        return comparison_result

    def start_comparison_async(self, max_steps: int = 48,
                               baseline_type: str = "equal_increment",
                               seed: int = 42) -> bool:
        if self._comparison_running:
            return False
        self._comparison_running = True

        def run():
            try:
                self.run_comparison(max_steps=max_steps, baseline_type=baseline_type,
                                    seed=seed, realtime=True)
            finally:
                self._comparison_running = False

        self._comparison_thread = threading.Thread(target=run, daemon=True)
        self._comparison_thread.start()
        return True

    def get_comparison_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "running": self._comparison_running,
                "has_result": self._current_comparison is not None,
                "last_result": self._current_comparison
            }

    def get_available_baselines(self) -> List[Dict[str, str]]:
        return [
            {"id": "equal_increment", "name": "等微增率准则", "description": "基于经典经济调度理论，按边际成本相等分配负荷"},
            {"id": "pid", "name": "PID控制器", "description": "传统闭环控制，基于偏差的比例-积分-微分调节"},
            {"id": "rule_based", "name": "规则调度", "description": "基于分时电价和SOC的启发式规则控制"}
        ]
