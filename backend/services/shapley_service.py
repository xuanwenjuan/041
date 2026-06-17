import numpy as np
from typing import Dict, List, Any, Optional
from itertools import combinations
import math

from ..algorithms import MAPPO
from ..environment import MicrogridEnv


class ShapleyAnalyzer:
    def __init__(self, mappo: MAPPO = None, env: MicrogridEnv = None):
        self.mappo = mappo
        self.env = env
        self.agent_names = MicrogridEnv.AGENT_NAMES
        self._baseline_reward: Optional[float] = None
        self._marginal_cache: Dict[str, float] = {}

    def _ensure_initialized(self):
        if not self.mappo:
            self.mappo = MAPPO(
                agent_names=self.agent_names,
                obs_dim=10,
                action_dim=1
            )
        if not self.env:
            self.env = MicrogridEnv(max_steps=24)

    def compute_shapley_values(self, n_episodes: int = 5, seed_base: int = 200) -> Dict[str, Any]:
        self._ensure_initialized()
        n_agents = len(self.agent_names)
        shapley_values = {agent: 0.0 for agent in self.agent_names}

        for episode in range(n_episodes):
            coalitions = list(self._generate_coalitions())
            coalition_rewards = {}

            for coalition in coalitions:
                reward = self._evaluate_coalition(coalition, seed=seed_base + episode)
                coalition_rewards[self._coalition_key(coalition)] = reward

            for agent in self.agent_names:
                agent_shapley = 0.0
                for coalition in coalitions:
                    if agent in coalition:
                        continue
                    coalition_with = tuple(sorted(coalition + (agent,)))
                    coalition_without = coalition

                    reward_with = coalition_rewards[self._coalition_key(coalition_with)]
                    reward_without = coalition_rewards[self._coalition_key(coalition_without)]

                    marginal = reward_with - reward_without
                    s = len(coalition)
                    weight = math.factorial(s) * math.factorial(n_agents - s - 1) / math.factorial(n_agents)
                    agent_shapley += weight * marginal

                shapley_values[agent] += agent_shapley

        for agent in self.agent_names:
            shapley_values[agent] /= n_episodes

        abs_total = sum(abs(v) for v in shapley_values.values())
        percentages = {}
        if abs_total > 1e-8:
            for agent in self.agent_names:
                percentages[agent] = (abs(shapley_values[agent]) / abs_total) * 100.0
        else:
            for agent in self.agent_names:
                percentages[agent] = 25.0

        agent_labels = {
            "pv": "Photovoltaic",
            "bess": "Battery Storage",
            "diesel": "Diesel Generator",
            "flex_load": "Flexible Load"
        }

        return {
            "shapley_values": shapley_values,
            "shapley_percentages": percentages,
            "total_contribution": abs_total,
            "n_episodes": n_episodes,
            "agent_details": {
                agent: {
                    "shapley_value": shapley_values[agent],
                    "contribution_pct": percentages[agent],
                    "label": agent_labels.get(agent, agent)
                }
                for agent in self.agent_names
            },
            "interpretation": self._interpret_shapley(shapley_values, percentages)
        }

    def _generate_coalitions(self):
        agents = tuple(self.agent_names)
        for r in range(len(agents) + 1):
            for coalition in combinations(agents, r):
                yield coalition

    def _coalition_key(self, coalition) -> str:
        return ",".join(sorted(coalition))

    def _evaluate_coalition(self, coalition: tuple, seed: int = 42) -> float:
        active_agents = set(coalition)
        env = MicrogridEnv(max_steps=24)
        obs, _ = env.reset(seed=seed)
        total_reward = 0.0
        done = False

        while not done:
            actions = {}
            for agent in self.agent_names:
                if agent in active_agents:
                    action, _, _ = self.mappo.select_actions({agent: obs[agent]}, deterministic=True)
                    actions[agent] = action[agent]
                else:
                    obs_tensor = obs[agent]
                    mean_action = np.array([0.5 if agent in ["pv", "diesel", "flex_load"] else 0.0],
                                           dtype=np.float32)
                    actions[agent] = mean_action

            obs, rewards, terminated, truncated, info = env.step(actions)
            done = terminated or truncated
            total_reward += rewards.get("pv", 0.0)

        return total_reward

    def _interpret_shapley(self, shapley_values: Dict[str, float],
                           percentages: Dict[str, float]) -> str:
        sorted_agents = sorted(shapley_values.items(), key=lambda x: x[1], reverse=True)
        best = sorted_agents[0]
        worst = sorted_agents[-1]

        agent_labels = {
            "pv": "Photovoltaic",
            "bess": "Battery Storage",
            "diesel": "Diesel Generator",
            "flex_load": "Flexible Load"
        }

        parts = [
            f"The most impactful agent is {agent_labels[best[0]]} "
            f"({best[1]:.2f}, {percentages[best[0]]:.1f}% contribution). ",
            f"The least impactful agent is {agent_labels[worst[0]]} "
            f"({worst[1]:.2f}, {percentages[worst[0]]:.1f}% contribution). "
        ]

        if percentages[best[0]] > 50:
            parts.append(
                f"{agent_labels[best[0]]} dominates the global reward, "
                f"suggesting high dependency on this resource."
            )
        elif percentages[best[0]] - percentages[worst[0]] < 15:
            parts.append(
                "Contributions are relatively balanced across agents, "
                "indicating effective multi-agent coordination."
            )
        else:
            parts.append(
                "There is moderate variation in agent contributions."
            )

        return "".join(parts)

    def compute_step_shapley(self, observations: Dict[str, np.ndarray]) -> Dict[str, float]:
        self._ensure_initialized()
        full_reward = self._evaluate_single_step(observations, set(self.agent_names))
        step_shapley = {}
        for agent in self.agent_names:
            without_reward = self._evaluate_single_step(observations,
                                                         set(self.agent_names) - {agent})
            step_shapley[agent] = full_reward - without_reward
        return step_shapley

    def _evaluate_single_step(self, observations: Dict[str, np.ndarray],
                               active_agents: set) -> float:
        actions = {}
        for agent in self.agent_names:
            if agent in active_agents:
                action, _, _ = self.mappo.select_actions({agent: observations[agent]}, deterministic=True)
                actions[agent] = action[agent]
            else:
                actions[agent] = np.array([0.5 if agent in ["pv", "diesel", "flex_load"] else 0.0],
                                           dtype=np.float32)
        _, rewards, _, _, _ = self.env.step(actions)
        return rewards.get("pv", 0.0)
