"""
顾问系统测试。
"""

import numpy as np
import pytest

from rag_index.advisor import (
    parse_workload,
    workload_from_predicates,
    HeuristicSelector,
    format_recommendation,
)
from rag_index.benchmark import generate_synthetic_dataset


@pytest.fixture
def advisor_dataset():
    ds = generate_synthetic_dataset(
        name="advisor_test",
        n_train=5000,
        n_test=200,
        dim=32,
        metric="l2",
        n_labels=8,
        num_attr_range=(0.0, 1000.0),
        seed=42,
    )
    return ds


class TestWorkloadParser:
    def test_parse_label_workload(self, advisor_dataset):
        ds = advisor_dataset
        n = ds.train.shape[0]
        # 构造标签过滤工作负载：标签 3 和 5 高频
        fns = []
        for _ in range(50):
            fns.append(lambda i, v=3, labels=ds.train_labels: int(labels[i]) == v)
        for _ in range(30):
            fns.append(lambda i, v=5, labels=ds.train_labels: int(labels[i]) == v)

        profile = parse_workload(fns, labels=ds.train_labels, n_elements=n)
        assert profile.total_queries == 80
        assert profile.filter_types.get("label_eq", 0) > 0
        assert 3 in profile.predicate_freq
        assert 5 in profile.predicate_freq

    def test_workload_from_predicates(self):
        profile = workload_from_predicates([1, 1, 1, 2, 2, 3], predicate_type="label", n_elements=1000)
        assert profile.total_queries == 6
        assert profile.predicate_freq[1] == 3
        assert profile.predicate_freq[2] == 2


class TestHeuristicSelector:
    def test_recommend_hnsw(self, advisor_dataset):
        ds = advisor_dataset
        selector = HeuristicSelector(target_recall=0.95, budget_mb=100)
        # 无过滤工作负载
        profile = workload_from_predicates([], predicate_type="none")
        rec = selector.recommend(ds, profile)
        assert rec.recommended_index == "HNSW"
        assert "ef_search" in rec.params

    def test_recommend_sieve(self, advisor_dataset):
        ds = advisor_dataset
        selector = HeuristicSelector(target_recall=0.95, budget_mb=100)
        profile = workload_from_predicates([2] * 80 + [5] * 20, predicate_type="label", n_elements=ds.train.shape[0])
        rec = selector.recommend(ds, profile)
        assert rec.recommended_index == "SIEVE"
        assert "workload_predicates" in rec.params

    def test_recommend_wst(self, advisor_dataset):
        ds = advisor_dataset
        selector = HeuristicSelector(target_recall=0.95, budget_mb=100)
        profile = workload_from_predicates([], predicate_type="range")
        profile.filter_types = {"range": 80, "none": 20}
        profile.total_queries = 100
        rec = selector.recommend(ds, profile)
        assert rec.recommended_index == "WST"
        assert "beta" in rec.params

    def test_profile_and_recommend(self, advisor_dataset):
        ds = advisor_dataset
        selector = HeuristicSelector(target_recall=0.90, budget_mb=50)
        profile = workload_from_predicates([2] * 50, predicate_type="label", n_elements=ds.train.shape[0])
        rec = selector.profile_and_recommend(ds, profile, sample_n=1000, sample_q=50)
        assert rec.recommended_index == "SIEVE"
        assert rec.estimated_recall > 0.0
        text = format_recommendation(rec)
        assert "SIEVE" in text


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
