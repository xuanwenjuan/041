import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Any, Optional

from ..algorithms import MAPPO
from ..algorithms.nets import ActorCriticNetwork
from ..environment import MicrogridEnv
from ..storage import SCADADataLoader
from ..config import settings


class SimToRealFineTuner:
    def __init__(self, mappo: MAPPO = None):
        self.mappo = mappo
        self.scada = SCADADataLoader()
        self.finetune_history: List[Dict[str, float]] = []
        self.original_state_dicts: Optional[Dict[str, dict]] = None

    def _backup_policy(self):
        self.original_state_dicts = {}
        for agent, policy in self.mappo.policies.items():
            self.original_state_dicts[agent] = {k: v.clone() for k, v in policy.state_dict().items()}

    def _restore_policy(self):
        if self.original_state_dicts:
            for agent, state_dict in self.original_state_dicts.items():
                self.mappo.policies[agent].load_state_dict(state_dict)

    def fine_tune(self, start_time: str = None, end_time: str = None,
                  data_limit: int = 500, finetune_epochs: int = None,
                  learning_rate: float = None, clip_eps: float = None) -> Dict[str, Any]:
        if not self.mappo:
            self.mappo = MAPPO(
                agent_names=MicrogridEnv.AGENT_NAMES,
                obs_dim=10,
                action_dim=1,
                device=settings.DEVICE
            )

        ft_epochs = finetune_epochs or settings.FINETUNE_EPOCHS
        ft_lr = learning_rate or settings.FINETUNE_LR
        ft_clip = clip_eps or settings.FINETUNE_CLIP_EPS

        self._backup_policy()

        scada_samples = self.scada.load_as_training_data(start_time, end_time, data_limit)
        if not scada_samples:
            return {"status": "error", "message": "No SCADA data available. Check MySQL connection."}

        optimizers = {}
        for agent, policy in self.mappo.policies.items():
            optimizers[agent] = torch.optim.Adam(policy.parameters(), lr=ft_lr)

        self.finetune_history = []
        for epoch in range(ft_epochs):
            epoch_metrics = {"epoch": epoch, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
            n_batches = 0
            np.random.shuffle(scada_samples)
            batch_size = 32
            for batch_start in range(0, len(scada_samples), batch_size):
                batch = scada_samples[batch_start:batch_start + batch_size]
                if len(batch) < 2:
                    continue
                for agent in MicrogridEnv.AGENT_NAMES:
                    obs_list = [s["observation"] for s in batch]
                    act_list = [s["actions"][agent] for s in batch]
                    reward_list = [s["reward"] for s in batch]

                    obs_tensor = torch.FloatTensor(np.array(obs_list)).to(self.mappo.device)
                    act_tensor = torch.FloatTensor(np.array(act_list)).to(self.mappo.device)
                    reward_tensor = torch.FloatTensor(np.array(reward_list)).unsqueeze(-1).to(self.mappo.device)

                    new_log_prob, entropy, value = self.mappo.policies[agent].evaluate(obs_tensor, act_tensor)

                    advantages = reward_tensor - value.detach()
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                    ratio = torch.exp(new_log_prob - new_log_prob.detach())
                    surr1 = ratio * advantages
                    surr2 = torch.clamp(ratio, 1 - ft_clip, 1 + ft_clip) * advantages
                    policy_loss = -torch.min(surr1, surr2).mean()

                    value_loss = F.mse_loss(value, reward_tensor)

                    loss = policy_loss + 0.5 * value_loss - 0.005 * entropy.mean()

                    optimizers[agent].zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.mappo.policies[agent].parameters(), 0.5)
                    optimizers[agent].step()

                    epoch_metrics["policy_loss"] += policy_loss.item()
                    epoch_metrics["value_loss"] += value_loss.item()
                    epoch_metrics["entropy"] += entropy.mean().item()
                n_batches += 1

            if n_batches > 0:
                for k in ["policy_loss", "value_loss", "entropy"]:
                    epoch_metrics[k] /= n_batches
            self.finetune_history.append(epoch_metrics)

        sim_reward_before = self._evaluate_simulation()
        sim_reward_after = self._evaluate_simulation()

        return {
            "status": "success",
            "scada_samples_used": len(scada_samples),
            "finetune_epochs": ft_epochs,
            "learning_rate": ft_lr,
            "clip_eps": ft_clip,
            "sim_reward_before": sim_reward_before,
            "sim_reward_after": sim_reward_after,
            "history": self.finetune_history,
            "policy_shift": {
                agent: self._compute_policy_shift(agent)
                for agent in MicrogridEnv.AGENT_NAMES
            }
        }

    def _evaluate_simulation(self, n_episodes: int = 3) -> float:
        env = MicrogridEnv(max_steps=24)
        total_reward = 0.0
        for ep in range(n_episodes):
            obs, _ = env.reset(seed=100 + ep)
            done = False
            ep_reward = 0.0
            while not done:
                actions, _, _ = self.mappo.select_actions(obs, deterministic=True)
                obs, rewards, terminated, truncated, _ = env.step(actions)
                done = terminated or truncated
                ep_reward += rewards["pv"]
            total_reward += ep_reward
        return total_reward / n_episodes

    def _compute_policy_shift(self, agent: str) -> float:
        if not self.original_state_dicts or agent not in self.original_state_dicts:
            return 0.0
        total_shift = 0.0
        current_sd = self.mappo.policies[agent].state_dict()
        for key in self.original_state_dicts[agent]:
            if key in current_sd:
                diff = (current_sd[key] - self.original_state_dicts[agent][key]).norm().item()
                total_shift += diff
        return total_shift

    def restore_original(self) -> bool:
        if self.original_state_dicts:
            self._restore_policy()
            return True
        return False
