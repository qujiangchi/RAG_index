"""
简化 DQN Agent（纯 NumPy 实现）。
适用于小规模离散动作空间。
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from collections import deque


class SimpleQNetwork:
    """两层全连接网络。"""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.W1 = self.rng.standard_normal((input_dim, hidden_dim)).astype(np.float32) * 0.1
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = self.rng.standard_normal((hidden_dim, output_dim)).astype(np.float32) * 0.1
        self.b2 = np.zeros(output_dim, dtype=np.float32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """前向传播，返回 Q 值。"""
        h = np.maximum(0, x @ self.W1 + self.b1)  # ReLU
        q = h @ self.W2 + self.b2
        return q

    def backward(self, x: np.ndarray, target_q: np.ndarray, lr: float = 1e-3) -> float:
        """简单的 MSE 损失反向传播。"""
        # 前向缓存
        z1 = x @ self.W1 + self.b1
        h1 = np.maximum(0, z1)
        q = h1 @ self.W2 + self.b2

        loss = float(np.mean((q - target_q) ** 2))

        # 反向传播
        dq = 2 * (q - target_q) / q.shape[0]
        dW2 = h1.T @ dq
        db2 = np.sum(dq, axis=0)
        dh1 = dq @ self.W2.T
        dz1 = dh1 * (z1 > 0).astype(np.float32)
        dW1 = x.T @ dz1
        db1 = np.sum(dz1, axis=0)

        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        return loss


class ReplayBuffer:
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        indices = np.random.choice(len(self.buffer), size=batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]
        states = np.vstack([b[0] for b in batch])
        actions = np.array([b[1] for b in batch], dtype=int)
        rewards = np.array([b[2] for b in batch], dtype=np.float32)
        next_states = np.vstack([b[3] for b in batch])
        dones = np.array([b[4] for b in batch], dtype=np.float32)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


class SimpleDQNAgent:
    """
    简化 DQN Agent。
    """

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        hidden_dim: int = 64,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        buffer_capacity: int = 5000,
        seed: int = 42,
    ):
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.gamma = gamma
        self.lr = lr
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        self.q_net = SimpleQNetwork(state_dim, hidden_dim, n_actions, seed=seed)
        self.target_net = SimpleQNetwork(state_dim, hidden_dim, n_actions, seed=seed + 1)
        self._sync_target()

        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)
        self.update_counter = 0
        self.target_update_freq = 50

    def _sync_target(self):
        self.target_net.W1 = self.q_net.W1.copy()
        self.target_net.b1 = self.q_net.b1.copy()
        self.target_net.W2 = self.q_net.W2.copy()
        self.target_net.b2 = self.q_net.b2.copy()

    def select_action(self, state: np.ndarray, greedy: bool = False) -> int:
        if not greedy and np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        q_values = self.q_net.forward(state.reshape(1, -1))[0]
        return int(np.argmax(q_values))

    def train_step(self, batch_size: int = 32) -> Optional[float]:
        if len(self.replay_buffer) < batch_size:
            return None
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)

        # 当前 Q
        current_q = self.q_net.forward(states)
        # 目标 Q
        next_q = self.target_net.forward(next_states)
        max_next_q = np.max(next_q, axis=1)
        target = rewards + self.gamma * max_next_q * (1.0 - dones)

        # 只更新选中动作的 Q 值
        target_q = current_q.copy()
        target_q[np.arange(batch_size), actions] = target

        loss = self.q_net.backward(states, target_q, lr=self.lr)

        self.update_counter += 1
        if self.update_counter % self.target_update_freq == 0:
            self._sync_target()

        # epsilon 衰减
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        return loss

    def save(self, path: str):
        np.savez(path, W1=self.q_net.W1, b1=self.q_net.b1, W2=self.q_net.W2, b2=self.q_net.b2, epsilon=self.epsilon)

    def load(self, path: str):
        data = np.load(path)
        self.q_net.W1 = data["W1"]
        self.q_net.b1 = data["b1"]
        self.q_net.W2 = data["W2"]
        self.q_net.b2 = data["b2"]
        self.epsilon = float(data["epsilon"])
        self._sync_target()
