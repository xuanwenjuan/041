import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, Tuple, List, Any, Optional
from .microgrid_env import MicrogridEnv


class FaultInjectionEnv(MicrogridEnv):
    LINE_IDS = ["l1", "l2", "l3", "l4", "l5"]
    LINE_AGENT_MAP = {
        "l1": "pv",
        "l2": "bess",
        "l3": "diesel",
        "l4": "flex_load",
        "l5": "grid"
    }

    def __init__(self, max_steps: int = 24, seed: int = None):
        super().__init__(max_steps=max_steps, seed=seed)
        self.disconnected_lines: set = set()
        self.frequency: float = 50.0
        self.nominal_frequency: float = 50.0
        self.inertia_constant: float = 5.0
        self.damping_coefficient: float = 2.0
        self.droop_coefficient: float = 0.05
        self.frequency_deadband: float = 0.2
        self.frequency_tolerance: float = 0.5
        self.transient_history: List[Dict[str, Any]] = []

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.disconnected_lines = set()
        self.frequency = self.nominal_frequency
        self.transient_history = []
        info["frequency"] = self.frequency
        info["disconnected_lines"] = list(self.disconnected_lines)
        return obs, info

    def inject_fault(self, line_id: str) -> Dict[str, Any]:
        if line_id not in self.LINE_IDS:
            return {"status": "error", "message": f"Unknown line: {line_id}"}
        if line_id in self.disconnected_lines:
            return {"status": "already_disconnected", "line_id": line_id}
        self.disconnected_lines.add(line_id)
        self.transient_history = []
        power_imbalance = self._estimate_imbalance(line_id)
        transient_steps = self._simulate_transient(power_imbalance)
        return {
            "status": "fault_injected",
            "line_id": line_id,
            "affected_agent": self.LINE_AGENT_MAP.get(line_id, "unknown"),
            "initial_imbalance_kw": power_imbalance,
            "transient_steps": transient_steps,
            "frequency_nadir": min(s["frequency"] for s in transient_steps) if transient_steps else self.frequency,
            "frequency_peak": max(s["frequency"] for s in transient_steps) if transient_steps else self.frequency
        }

    def restore_fault(self, line_id: str) -> Dict[str, Any]:
        if line_id in self.disconnected_lines:
            self.disconnected_lines.discard(line_id)
            return {"status": "restored", "line_id": line_id}
        return {"status": "not_disconnected", "line_id": line_id}

    def _estimate_imbalance(self, line_id: str) -> float:
        if not self.power_flow_history:
            return 0.0
        last = self.power_flow_history[-1]
        agent = self.LINE_AGENT_MAP.get(line_id, "")
        if agent == "pv":
            return last.get("pv", 0.0)
        elif agent == "bess":
            return last.get("bess", 0.0)
        elif agent == "diesel":
            return last.get("diesel", 0.0)
        elif agent == "flex_load":
            return -last.get("flex_load", 0.0)
        elif agent == "grid":
            return last.get("grid", 0.0)
        return 0.0

    def _simulate_transient(self, initial_imbalance: float, n_steps: int = 50, dt: float = 0.02) -> List[Dict[str, Any]]:
        transient = []
        freq = self.frequency
        rocof = 0.0
        total_capacity = self.pv_rated + self.diesel_rated + self.bess_discharge_max + self.grid_import_max

        for t in range(n_steps):
            time_s = t * dt
            droop_response = 0.0
            for line_id in self.LINE_IDS:
                if line_id not in self.disconnected_lines:
                    agent = self.LINE_AGENT_MAP.get(line_id, "")
                    if agent in ["pv", "diesel", "bess"]:
                        droop_response -= self.droop_coefficient * (freq - self.nominal_frequency) * total_capacity / 4.0
            damping_force = -self.damping_coefficient * rocof
            net_power = -initial_imbalance + droop_response
            rocof_accel = (net_power / (2 * self.inertia_constant * total_capacity)) * self.nominal_frequency
            rocof += (rocof_accel + damping_force * 0.01) * dt
            freq += rocof * dt
            freq = max(49.0, min(51.0, freq))

            transient.append({
                "time_s": round(time_s, 3),
                "frequency": round(freq, 4),
                "rocof": round(rocof, 4),
                "droop_response": round(droop_response, 2),
                "net_imbalance": round(net_power, 2),
                "is_stable": abs(freq - self.nominal_frequency) < self.frequency_tolerance
            })

            if t > 5 and abs(freq - self.nominal_frequency) < self.frequency_deadband:
                break

        self.frequency = freq
        self.transient_history = transient
        return transient

    def step(self, actions: Dict[str, np.ndarray]):
        adjusted_actions = {}
        for agent, action in actions.items():
            agent_line = None
            for lid, ag in self.LINE_AGENT_MAP.items():
                if ag == agent:
                    agent_line = lid
                    break
            if agent_line and agent_line in self.disconnected_lines:
                adjusted_actions[agent] = np.array([0.0], dtype=np.float32)
            else:
                adjusted_actions[agent] = action

        observations, rewards, terminated, truncated, info = super().step(adjusted_actions)

        power_imbalance = 0.0
        if self.power_flow_history:
            last = self.power_flow_history[-1]
            total_gen = last.get("pv", 0) + last.get("diesel", 0) - last.get("bess", 0)
            total_load = last.get("load", 0)
            power_imbalance = total_gen - total_load

        rocof = (power_imbalance / (2 * self.inertia_constant * 500.0)) * self.nominal_frequency
        self.frequency += rocof * 0.1
        self.frequency = max(49.0, min(51.0, self.frequency))

        freq_penalty = 0.0
        freq_deviation = abs(self.frequency - self.nominal_frequency)
        if freq_deviation > self.frequency_tolerance:
            freq_penalty = 50.0 * freq_deviation
        elif freq_deviation > self.frequency_deadband:
            freq_penalty = 10.0 * freq_deviation

        for agent in self.AGENT_NAMES:
            rewards[agent] -= freq_penalty * 0.25

        info["frequency"] = round(self.frequency, 4)
        info["frequency_deviation"] = round(freq_deviation, 4)
        info["rocof"] = round(rocof, 4)
        info["disconnected_lines"] = list(self.disconnected_lines)
        info["freq_penalty"] = freq_penalty
        info["is_frequency_stable"] = freq_deviation < self.frequency_tolerance

        pf = info.get("power_flow", {})
        disconnected_nodes = set()
        for lid in self.disconnected_lines:
            agent = self.LINE_AGENT_MAP.get(lid, "")
            if agent:
                disconnected_nodes.add(agent)
        pf["disconnected_lines"] = list(self.disconnected_lines)
        pf["disconnected_nodes"] = list(disconnected_nodes)
        info["power_flow"] = pf

        return observations, rewards, terminated, truncated, info

    def get_fault_status(self) -> Dict[str, Any]:
        return {
            "disconnected_lines": list(self.disconnected_lines),
            "current_frequency": round(self.frequency, 4),
            "is_stable": abs(self.frequency - self.nominal_frequency) < self.frequency_tolerance,
            "transient_history": self.transient_history
        }
