import numpy as np
import threading
import time
from typing import Dict, List, Optional, Callable, Any
from collections import deque

from ..environment import MicrogridEnv
from ..algorithms import MAPPO
from ..storage import InfluxDBStorage, MinIOStorage
from ..config import settings


class TrainingService:
    def __init__(self):
        self.env: Optional[MicrogridEnv] = None
        self.mappo: Optional[MAPPO] = None
        self.influxdb: Optional[InfluxDBStorage] = None
        self.minio: Optional[MinIOStorage] = None
        self.is_training = False
        self.is_paused = False
        self.training_thread: Optional[threading.Thread] = None
        self.current_episode = 0
        self.current_step = 0
        self.training_history: List[Dict[str, Any]] = []
        self._on_episode_end: Optional[Callable] = None
        self._on_step: Optional[Callable] = None
        self._lock = threading.Lock()
        self.run_id: Optional[str] = None

    def set_callbacks(self, on_episode_end: Callable = None, on_step: Callable = None):
        self._on_episode_end = on_episode_end
        self._on_step = on_step

    def initialize(self, use_storage: bool = True) -> bool:
        try:
            self.env = MicrogridEnv(max_steps=settings.MAX_STEPS, seed=settings.SEED)
            self.mappo = MAPPO(
                agent_names=MicrogridEnv.AGENT_NAMES,
                obs_dim=10,
                action_dim=1,
                device=settings.DEVICE
            )
            if use_storage:
                self.influxdb = InfluxDBStorage()
                self.influxdb.connect()
                self.minio = MinIOStorage()
                self.minio.connect()
            return True
        except Exception as e:
            print(f"Training service initialization failed: {e}")
            return False

    def _training_loop(self, total_episodes: int, save_interval: int = 100):
        self.run_id = f"run_{int(time.time())}"
        steps_since_update = 0
        update_idx = 0

        for episode in range(self.current_episode, total_episodes):
            if not self.is_training:
                break
            while self.is_paused:
                time.sleep(0.1)
                if not self.is_training:
                    return

            observations, info = self.env.reset(seed=settings.SEED + episode)
            episode_reward = 0.0
            episode_rewards = {agent: 0.0 for agent in MicrogridEnv.AGENT_NAMES}
            episode_steps = 0
            done = False

            while not done and self.is_training:
                while self.is_paused:
                    time.sleep(0.1)
                    if not self.is_training:
                        return

                actions, log_probs, values = self.mappo.select_actions(observations)

                next_observations, rewards, terminated, truncated, info = self.env.step(actions)
                done = terminated or truncated

                self.mappo.buffer.add(observations, actions, log_probs, rewards, values, done)

                for agent in MicrogridEnv.AGENT_NAMES:
                    episode_rewards[agent] += rewards[agent]
                episode_reward += rewards["pv"]
                episode_steps += 1
                steps_since_update += 1

                with self._lock:
                    self.current_step = episode_steps
                    self.current_episode = episode

                if self.influxdb:
                    self.influxdb.write_step_metrics(episode, episode_steps, info)

                if self._on_step:
                    self._on_step(episode, episode_steps, info, rewards)

                observations = next_observations

                if steps_since_update >= settings.UPDATE_INTERVAL or done:
                    _, _, next_values = self.mappo.select_actions(next_observations, deterministic=True)
                    next_values_dict = {agent: float(next_values[agent][0]) for agent in MicrogridEnv.AGENT_NAMES}
                    update_metrics = self.mappo.update(next_values_dict)
                    steps_since_update = 0
                    update_idx += 1

                    if self.influxdb:
                        self.influxdb.write_update_metrics(episode, update_idx, update_metrics)

            episode_data = {
                "episode": episode,
                "total_reward": episode_reward,
                "agent_rewards": episode_rewards,
                "steps": episode_steps,
                "timestamp": time.time()
            }
            self.training_history.append(episode_data)

            if self.influxdb:
                self.influxdb.write_training_metrics(episode, {
                    "total_reward": episode_reward,
                    **{f"{agent}_reward": r for agent, r in episode_rewards.items()},
                    "avg_reward_per_step": episode_reward / max(1, episode_steps)
                })

            if self._on_episode_end:
                self._on_episode_end(episode, episode_data)

            if episode % save_interval == 0 and episode > 0:
                self._save_models(episode)

            if len(self.training_history) > 1000:
                self.training_history = self.training_history[-500:]

        self._save_models(total_episodes)
        self.is_training = False

    def _save_models(self, episode: int):
        try:
            model_bytes = self.mappo.get_model_bytes(episode)
            if self.minio:
                self.minio.upload_all_models(model_bytes, run_id=self.run_id)
        except Exception as e:
            print(f"Save models failed: {e}")

    def start_training(self, total_episodes: int = None, save_interval: int = 100) -> bool:
        if self.is_training:
            return False
        if not self.env or not self.mappo:
            if not self.initialize():
                return False
        self.is_training = True
        self.is_paused = False
        episodes = total_episodes or settings.TOTAL_EPISODES
        self.training_thread = threading.Thread(
            target=self._training_loop,
            args=(episodes, save_interval),
            daemon=True
        )
        self.training_thread.start()
        return True

    def pause_training(self):
        self.is_paused = True

    def resume_training(self):
        self.is_paused = False

    def stop_training(self):
        self.is_training = False
        if self.training_thread and self.training_thread.is_alive():
            self.training_thread.join(timeout=5.0)

    def get_status(self) -> Dict[str, Any]:
        return {
            "is_training": self.is_training,
            "is_paused": self.is_paused,
            "current_episode": self.current_episode,
            "current_step": self.current_step,
            "run_id": self.run_id,
            "history_length": len(self.training_history),
            "recent_rewards": [h["total_reward"] for h in self.training_history[-10:]] if self.training_history else []
        }

    def run_inference(self, observations: Dict[str, np.ndarray] = None, deterministic: bool = True):
        if not self.env:
            self.initialize(use_storage=False)
        if observations is None:
            observations, _ = self.env.reset()
        actions, log_probs, values = self.mappo.select_actions(observations, deterministic=deterministic)
        return {
            "actions": {k: v.tolist() for k, v in actions.items()},
            "values": {k: v.tolist() for k, v in values.items()}
        }

    def simulate_episode(self, max_steps: int = None) -> List[Dict[str, Any]]:
        if not self.env:
            self.initialize(use_storage=False)
        max_steps = max_steps or settings.MAX_STEPS
        observations, info = self.env.reset()
        history = [info]
        for step in range(max_steps):
            actions, _, _ = self.mappo.select_actions(observations, deterministic=True)
            observations, rewards, terminated, truncated, info = self.env.step(actions)
            info["rewards"] = rewards
            history.append(info)
            if terminated or truncated:
                break
        return history

    def load_models_from_minio(self, run_id: str, episode: int) -> bool:
        if not self.minio or not self.minio._connected:
            self.minio = MinIOStorage()
            if not self.minio.connect():
                return False
        if not self.mappo:
            self.initialize(use_storage=False)
        import tempfile
        import os
        success = True
        for agent in MicrogridEnv.AGENT_NAMES:
            object_name = f"{run_id}/{agent}_ep{episode}.pth"
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pth") as f:
                temp_path = f.name
            if self.minio.download_model_file(object_name, temp_path):
                self.mappo.load_models({agent: temp_path})
            else:
                success = False
            try:
                os.unlink(temp_path)
            except:
                pass
        return success
