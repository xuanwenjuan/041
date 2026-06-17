import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from collections import deque
import os
import io

from .nets import ActorCriticNetwork
from ..config import settings


class ReplayBuffer:
    def __init__(self):
        self.observations: Dict[str, List[np.ndarray]] = {}
        self.actions: Dict[str, List[np.ndarray]] = {}
        self.log_probs: Dict[str, List[np.ndarray]] = {}
        self.rewards: Dict[str, List[float]] = {}
        self.values: Dict[str, List[np.ndarray]] = {}
        self.dones: List[float] = []

    def add(self, obs, actions, log_probs, rewards, values, done):
        for agent in obs.keys():
            if agent not in self.observations:
                self.observations[agent] = []
                self.actions[agent] = []
                self.log_probs[agent] = []
                self.rewards[agent] = []
                self.values[agent] = []
            self.observations[agent].append(obs[agent])
            self.actions[agent].append(actions[agent])
            self.log_probs[agent].append(log_probs[agent])
            self.rewards[agent].append(rewards[agent])
            self.values[agent].append(values[agent])
        self.dones.append(float(done))

    def clear(self):
        self.observations.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()

    def __len__(self):
        return len(self.dones)


class MAPPO:
    def __init__(
        self,
        agent_names: List[str],
        obs_dim: int,
        action_dim: int,
        device: str = None,
        gamma: float = settings.GAMMA,
        gae_lambda: float = settings.GAE_LAMBDA,
        clip_eps: float = settings.CLIP_EPS,
        actor_lr: float = settings.ACTOR_LR,
        critic_lr: float = settings.CRITIC_LR,
        entropy_coef: float = settings.ENTROPY_COEF,
        value_loss_coef: float = settings.VALUE_LOSS_COEF,
        ppo_epochs: int = settings.PPO_EPOCHS,
        batch_size: int = settings.BATCH_SIZE,
    ):
        self.device = torch.device(device or settings.DEVICE)
        self.agent_names = agent_names
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_loss_coef = value_loss_coef
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size

        self.policies: Dict[str, ActorCriticNetwork] = {}
        self.optimizers: Dict[str, optim.Optimizer] = {}

        for agent in agent_names:
            policy = ActorCriticNetwork(obs_dim, action_dim).to(self.device)
            self.policies[agent] = policy
            self.optimizers[agent] = optim.Adam([
                {"params": policy.actor.parameters(), "lr": actor_lr},
                {"params": policy.actor_log_std, "lr": actor_lr},
                {"params": policy.critic.parameters(), "lr": critic_lr},
            ])

        self.buffer = ReplayBuffer()

    def select_actions(self, observations: Dict[str, np.ndarray], deterministic: bool = False):
        actions = {}
        log_probs = {}
        values = {}
        with torch.no_grad():
            for agent, obs in observations.items():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                if deterministic:
                    action_tensor, value_tensor = self.policies[agent].act(obs_tensor, deterministic=True)
                    log_prob_tensor = torch.zeros(1, 1)
                else:
                    action_tensor, value_tensor = self.policies[agent].act(obs_tensor, deterministic=False)
                    log_prob_tensor, _, _ = self.policies[agent].evaluate(obs_tensor, action_tensor)
                actions[agent] = action_tensor.squeeze(0).cpu().numpy()
                log_probs[agent] = log_prob_tensor.squeeze(0).cpu().numpy()
                values[agent] = value_tensor.squeeze(0).cpu().numpy()
        return actions, log_probs, values

    def compute_gae(self, rewards, values, dones, next_value=0.0):
        advantages = []
        gae = 0.0
        values = list(values) + [next_value]
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        returns = [adv + val for adv, val in zip(advantages, values[:-1])]
        return advantages, returns

    def update(self, next_values: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        if next_values is None:
            next_values = {agent: 0.0 for agent in self.agent_names}

        all_advantages = {}
        all_returns = {}
        for agent in self.agent_names:
            advantages, returns = self.compute_gae(
                self.buffer.rewards[agent],
                [float(v) for v in self.buffer.values[agent]],
                self.buffer.dones,
                next_values[agent]
            )
            all_advantages[agent] = advantages
            all_returns[agent] = returns

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0

        for agent in self.agent_names:
            obs_batch = np.array(self.buffer.observations[agent])
            action_batch = np.array(self.buffer.actions[agent])
            old_log_prob_batch = np.array(self.buffer.log_probs[agent])
            advantage_batch = np.array(all_advantages[agent])
            return_batch = np.array(all_returns[agent])

            advantage_batch = (advantage_batch - advantage_batch.mean()) / (advantage_batch.std() + 1e-8)

            obs_tensor = torch.FloatTensor(obs_batch).to(self.device)
            action_tensor = torch.FloatTensor(action_batch).to(self.device)
            old_log_prob_tensor = torch.FloatTensor(old_log_prob_batch).to(self.device)
            advantage_tensor = torch.FloatTensor(advantage_batch).unsqueeze(-1).to(self.device)
            return_tensor = torch.FloatTensor(return_batch).unsqueeze(-1).to(self.device)

            batch_size = self.batch_size
            n_samples = len(obs_batch)

            for _ in range(self.ppo_epochs):
                indices = np.random.permutation(n_samples)
                for start in range(0, n_samples, batch_size):
                    end = min(start + batch_size, n_samples)
                    batch_idx = indices[start:end]

                    obs_b = obs_tensor[batch_idx]
                    action_b = action_tensor[batch_idx]
                    old_log_prob_b = old_log_prob_tensor[batch_idx]
                    advantage_b = advantage_tensor[batch_idx]
                    return_b = return_tensor[batch_idx]

                    new_log_prob, entropy, value = self.policies[agent].evaluate(obs_b, action_b)

                    ratio = torch.exp(new_log_prob - old_log_prob_b)
                    surr1 = ratio * advantage_b
                    surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantage_b
                    policy_loss = -torch.min(surr1, surr2).mean()

                    value_loss = F.mse_loss(value, return_b)

                    loss = policy_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

                    self.optimizers[agent].zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.policies[agent].parameters(), 0.5)
                    self.optimizers[agent].step()

                    total_policy_loss += policy_loss.item()
                    total_value_loss += value_loss.item()
                    total_entropy += entropy.mean().item()

        n_updates = len(self.agent_names) * self.ppo_epochs * max(1, n_samples // self.batch_size)
        metrics = {
            "policy_loss": total_policy_loss / n_updates,
            "value_loss": total_value_loss / n_updates,
            "entropy": total_entropy / n_updates,
        }

        self.buffer.clear()
        return metrics

    def save_models(self, model_dir: str, episode: int = 0):
        os.makedirs(model_dir, exist_ok=True)
        model_paths = {}
        for agent, policy in self.policies.items():
            path = os.path.join(model_dir, f"{agent}_ep{episode}.pth")
            torch.save(policy.state_dict(), path)
            model_paths[agent] = path
        return model_paths

    def load_models(self, model_paths: Dict[str, str]):
        for agent, path in model_paths.items():
            if os.path.exists(path):
                self.policies[agent].load_state_dict(torch.load(path, map_location=self.device))
                self.policies[agent].to(self.device)

    def get_model_bytes(self, episode: int = 0) -> Dict[str, bytes]:
        model_bytes = {}
        for agent, policy in self.policies.items():
            buffer = io.BytesIO()
            torch.save(policy.state_dict(), buffer)
            buffer.seek(0)
            model_bytes[f"{agent}_ep{episode}.pth"] = buffer.read()
        return model_bytes
