"""
评测框架测试：验证数据集生成、ground truth 计算、评测器指标计算。
"""

import numpy as np
import pytest

from rag_index.benchmark import (
    generate_synthetic_dataset,
    generate_filtered_queries,
    compute_ground_truth,
    Evaluator,
    run_sweep,
)
from rag_index.core import BruteForceIndex, HNSWIndex


@pytest.fixture
def small_dataset():
    ds = generate_synthetic_dataset(
        name="test_small",
        n_train=2000,
        n_test=100,
        dim=32,
        metric="l2",
        n_labels=5,
        seed=123,
    )
    ds = compute_ground_truth(ds, k=10)
    return ds


class TestDatasets:
    def test_generate_synthetic(self):
        ds = generate_synthetic_dataset(n_train=1000, n_test=50, dim=16, seed=1)
        assert ds.train.shape == (1000, 16)
        assert ds.test.shape == (50, 16)
        assert ds.train_labels is not None
        assert ds.train_num_attrs is not None

    def test_generate_filtered_queries_label(self, small_dataset):
        queries, fns = generate_filtered_queries(small_dataset, filter_type="label", selectivity=0.2, seed=1)
        assert len(queries) == len(fns)
        # 验证选择度
        valid = sum(1 for i in range(small_dataset.train.shape[0]) if fns[0](i))
        sel = valid / small_dataset.train.shape[0]
        assert 0.1 <= sel <= 0.3  # 允许一定偏差

    def test_generate_filtered_queries_range(self, small_dataset):
        queries, fns = generate_filtered_queries(small_dataset, filter_type="range", selectivity=0.1, seed=2)
        valid = sum(1 for i in range(small_dataset.train.shape[0]) if fns[0](i))
        sel = valid / small_dataset.train.shape[0]
        assert 0.05 <= sel <= 0.15

    def test_compute_ground_truth(self, small_dataset):
        assert small_dataset.ground_truth is not None
        assert small_dataset.ground_truth.shape == (small_dataset.test.shape[0], 10)


class TestEvaluator:
    def test_evaluate_bruteforce(self, small_dataset):
        bf = BruteForceIndex(dim=small_dataset.dim, metric=small_dataset.metric)
        bf.build(small_dataset.train)
        ev = Evaluator(small_dataset, k=10)
        result = ev.evaluate(bf, min_query_time_sec=0.1)
        assert result.algorithm == "bruteforce"
        assert result.recall >= 0.999  # 暴力检索召回率应几乎为 1
        assert result.qps > 0
        assert result.build_time_sec >= 0

    def test_evaluate_hnsw(self, small_dataset):
        hnsw = HNSWIndex(dim=small_dataset.dim, metric=small_dataset.metric, M=8, ef_construction=50, ef_search=20)
        hnsw.build(small_dataset.train)
        ev = Evaluator(small_dataset, k=10)
        result = ev.evaluate(hnsw, min_query_time_sec=0.1)
        assert result.recall >= 0.75  # 低参数下也应有合理召回（随机数据可能波动）
        assert result.qps > result.query_time_sec  # qps = n_queries / total_time

    def test_evaluate_with_filter(self, small_dataset):
        queries, fns = generate_filtered_queries(small_dataset, filter_type="label", selectivity=0.2, seed=1)
        # 计算过滤 ground truth
        ds_filtered = compute_ground_truth(small_dataset, k=10, filter_type="label", selectivity=0.2, seed=1)
        # 只评测前 20 条查询以加速
        fns_subset = fns[:20]
        ds_filtered.test = queries[:20]
        ds_filtered.ground_truth = ds_filtered.ground_truth[:20]

        hnsw = HNSWIndex(dim=small_dataset.dim, metric=small_dataset.metric, M=8, ef_construction=50, ef_search=30)
        hnsw.build(small_dataset.train, labels=small_dataset.train_labels)
        ev = Evaluator(ds_filtered, k=10)
        result = ev.evaluate(hnsw, filter_fns=fns_subset, min_query_time_sec=0.1)
        assert result.recall >= 0.6  # 过滤召回可能略低

    def test_run_sweep(self, small_dataset):
        param_grid = [
            {"M": 8, "ef_construction": 50, "ef_search": 10},
            {"M": 8, "ef_construction": 50, "ef_search": 50},
        ]
        results = run_sweep(
            HNSWIndex,
            small_dataset,
            param_grid,
            k=10,
            min_query_time_sec=0.1,
        )
        assert len(results) == len(param_grid)
        # ef_search 越大，recall 应越高（通常）
        assert results[1].recall >= results[0].recall - 0.05  # 允许噪声


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
