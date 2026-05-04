"""
RL 训练器：封装环境交互与模型训练循环。
"""

import time
import numpy as np
from typing import List, Dict, Any, Optional

from rag_index.rl_tuner.env import IndexSelectionEnv
from rag_index.rl_tuner.agent import SimpleDQNAgent


class RLTrainer:
    """
    训练管理器。
    """

    def __init__(
        self,
        env: IndexSelectionEnv,
        agent: Optional[SimpleDQNAgent] = None,
    ) -> None:
        self.env = env
        self.agent = agent or SimpleDQNAgent(
            state_dim=env.state_dim,
            n_actions=env.n_actions,
        )
        self.history: List[Dict[str, Any]] = []

    def train(
        self,
        episodes: int = 200,
        batch_size: int = 16,
        log_interval: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        训练指定轮数。

        Returns
        -------
        list[dict]
            每轮的训练记录。
        """
        self.history = []
        for ep in range(1, episodes + 1):
            state = self.env.reset()
            action = self.agent.select_action(state)
            next_state, reward, done, info = self.env.step(action)

            self.agent.replay_buffer.push(state, action, reward, next_state, done)
            loss = self.agent.train_step(batch_size=batch_size)

            record = {
                "episode": ep,
                "action": action,
                "reward": reward,
                "loss": loss,
                "epsilon": self.agent.epsilon,
                **info,
            }
            self.history.append(record)

            if ep % log_interval == 0:
                recent_rewards = [r["reward"] for r in self.history[-log_interval:]]
                avg_reward = np.mean(recent_rewards)
                print(f"[Episode {ep}/{episodes}] Avg Reward: {avg_reward:.2f}, Epsilon: {self.agent.epsilon:.3f}, Loss: {loss}")

        return self.history

    def evaluate(self, n_trials: int = 10) -> Dict[str, Any]:
        """
        用贪婪策略评估训练好的 agent。
        """
        rewards = []
        recalls = []
        latencies = []
        sizes = []
        actions = []

        for _ in range(n_trials):
            state = self.env.reset()
            action = self.agent.select_action(state, greedy=True)
            _, reward, _, info = self.env.step(action)
            rewards.append(reward)
            recalls.append(info.get("recall", 0.0))
            latencies.append(info.get("latency_ms", 0.0))
            sizes.append(info.get("size_mb", 0.0))
            actions.append(action)

        best_idx = int(np.argmax(rewards))
        return {
            "avg_reward": float(np.mean(rewards)),
            "best_reward": float(np.max(rewards)),
            "best_action": int(actions[best_idx]),
            "best_config": self.env.ACTION_SPACE[actions[best_idx]],
            "avg_recall": float(np.mean(recalls)),
            "avg_latency_ms": float(np.mean(latencies)),
            "avg_size_mb": float(np.mean(sizes)),
        }

    def save(self, path: str):
        self.agent.save(path)

    def load(self, path: str):
        self.agent.load(path)
