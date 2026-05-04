"""
RL 调优模块测试。
"""

import numpy as np
import pytest

from rag_index.rl_tuner import IndexSelectionEnv, SimpleDQNAgent, RLTrainer
from rag_index.benchmark import generate_synthetic_dataset
from rag_index.advisor import workload_from_predicates


@pytest.fixture
def rl_dataset():
    return generate_synthetic_dataset(
        name="rl_test",
        n_train=2000,
        n_test=100,
        dim=32,
        metric="l2",
        n_labels=5,
        num_attr_range=(0.0, 1000.0),
        seed=42,
    )


class TestIndexSelectionEnv:
    def test_env_hnsw(self, rl_dataset):
        ds = rl_dataset
        profile = workload_from_predicates([], predicate_type="none", n_elements=ds.train.shape[0])
        env = IndexSelectionEnv(ds, profile, budget_mb=50.0, sample_n=500, sample_q=20)
        state = env.reset()
        assert state.shape == (env.state_dim,)
        s, r, done, info = env.step(0)  # HNSW M=8
        assert done
        assert "recall" in info
        assert info["recall"] > 0.7

    def test_env_sieve(self, rl_dataset):
        ds = rl_dataset
        profile = workload_from_predicates([2] * 20, predicate_type="label", n_elements=ds.train.shape[0])
        env = IndexSelectionEnv(ds, profile, budget_mb=50.0, sample_n=500, sample_q=20)
        s, r, done, info = env.step(4)  # SIEVE M=8
        assert done
        assert info["recall"] > 0.1  # 小样本下 SIEVE 可能召回较低

    def test_env_wst(self, rl_dataset):
        ds = rl_dataset
        profile = workload_from_predicates([], predicate_type="range", n_elements=ds.train.shape[0])
        env = IndexSelectionEnv(ds, profile, budget_mb=50.0, sample_n=500, sample_q=20)
        s, r, done, info = env.step(6)  # WST M=8
        assert done
        assert info["recall"] > 0.5


class TestAgent:
    def test_dqn_train(self, rl_dataset):
        ds = rl_dataset
        profile = workload_from_predicates([], predicate_type="none")
        env = IndexSelectionEnv(ds, profile, budget_mb=50.0, sample_n=500, sample_q=20)
        agent = SimpleDQNAgent(state_dim=env.state_dim, n_actions=env.n_actions, hidden_dim=32)
        # 收集一些经验
        for _ in range(50):
            s = env.reset()
            a = agent.select_action(s)
            s2, r, done, info = env.step(a)
            agent.replay_buffer.push(s, a, r, s2, done)
        # 训练几步
        for _ in range(20):
            loss = agent.train_step(batch_size=8)
        assert loss is not None

    def test_save_load(self, rl_dataset, tmp_path):
        ds = rl_dataset
        profile = workload_from_predicates([], predicate_type="none")
        env = IndexSelectionEnv(ds, profile, budget_mb=50.0, sample_n=500, sample_q=20)
        agent = SimpleDQNAgent(state_dim=env.state_dim, n_actions=env.n_actions, hidden_dim=32)
        path = str(tmp_path / "agent.npz")
        agent.save(path)
        agent2 = SimpleDQNAgent(state_dim=env.state_dim, n_actions=env.n_actions, hidden_dim=32)
        agent2.load(path)
        assert np.allclose(agent.q_net.W1, agent2.q_net.W1)


class TestTrainer:
    def test_train_and_evaluate(self, rl_dataset):
        ds = rl_dataset
        profile = workload_from_predicates([2] * 20, predicate_type="label")
        env = IndexSelectionEnv(ds, profile, budget_mb=50.0, sample_n=500, sample_q=20)
        trainer = RLTrainer(env)
        history = trainer.train(episodes=30, batch_size=8, log_interval=10)
        assert len(history) == 30

        eval_result = trainer.evaluate(n_trials=5)
        assert "best_action" in eval_result
        assert "best_config" in eval_result


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
