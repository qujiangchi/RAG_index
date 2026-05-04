"""
SIEVE 简化版测试。
"""

import numpy as np
import pytest

from rag_index.core import SieveCollection, BruteForceIndex
from rag_index.benchmark import generate_synthetic_dataset, compute_ground_truth, generate_filtered_queries, Evaluator


@pytest.fixture
def sieve_dataset():
    ds = generate_synthetic_dataset(
        name="sieve_test",
        n_train=5000,
        n_test=200,
        dim=32,
        metric="l2",
        n_labels=8,
        seed=42,
    )
    ds = compute_ground_truth(ds, k=10)
    return ds


class TestSieveCollection:
    def test_build_and_basic_query(self, sieve_dataset):
        ds = sieve_dataset
        # 模拟工作负载：标签 2 和 5 高频出现
        workload = [2] * 100 + [5] * 80 + [1] * 20
        sieve = SieveCollection(dim=ds.dim, metric=ds.metric, M=8, ef_construction=50, ef_search=20)
        sieve.build(
            ds.train,
            labels=ds.train_labels,
            workload_predicates=workload,
            budget_mb=50.0,
            target_recall=0.90,
            min_predicate_freq=10,
        )
        assert sieve.is_built
        stats = sieve.get_stats()
        assert stats["num_sub_indexes"] >= 1

        # 查询标签 2
        q = ds.test[0]
        inds, dists = sieve.query(q, k=10, filter_label=2)
        assert len(inds) == 10
        # 验证返回的都是标签 2
        for idx in inds:
            if idx != -1:
                assert ds.train_labels[idx] == 2

    def test_sieve_recall_vs_bruteforce(self, sieve_dataset):
        ds = sieve_dataset
        workload = [2] * 100 + [5] * 80
        sieve = SieveCollection(dim=ds.dim, metric=ds.metric, M=8, ef_construction=50, ef_search=30)
        sieve.build(
            ds.train,
            labels=ds.train_labels,
            workload_predicates=workload,
            budget_mb=100.0,
            target_recall=0.90,
            min_predicate_freq=10,
        )

        bf = BruteForceIndex(dim=ds.dim, metric=ds.metric)
        bf.build(ds.train, labels=ds.train_labels)

        # 对标签 2 的查询做召回对比
        queries = ds.test[:30]
        k = 10
        bf_inds, _ = bf.query(queries, k=k, filter_fn=lambda i: ds.train_labels[i] == 2)
        sieve_inds, _ = sieve.query(queries, k=k, filter_label=2, target_recall=0.90)

        recalls = []
        for bfi, si in zip(bf_inds, sieve_inds):
            gt_set = set(bfi) - {-1}
            if len(gt_set) == 0:
                continue
            pred_set = set(si) - {-1}
            recalls.append(len(gt_set & pred_set) / len(gt_set))
        mean_recall = np.mean(recalls) if recalls else 0.0
        print(f"SIEVE Recall@10 for label=2: {mean_recall:.3f}")
        assert mean_recall >= 0.80

    def test_sieve_fallback(self, sieve_dataset):
        """测试未建子索引的 predicate 回退到基础 HNSW。"""
        ds = sieve_dataset
        # 只高频构建标签 2
        workload = [2] * 100
        sieve = SieveCollection(dim=ds.dim, metric=ds.metric, M=8, ef_construction=50, ef_search=20)
        sieve.build(
            ds.train,
            labels=ds.train_labels,
            workload_predicates=workload,
            budget_mb=50.0,
            target_recall=0.90,
            min_predicate_freq=10,
        )

        # 查询标签 7（未建子索引），应回退成功
        q = ds.test[0]
        inds, dists = sieve.query(q, k=10, filter_label=7)
        assert len(inds) == 10
        for idx in inds:
            if idx != -1:
                assert ds.train_labels[idx] == 7

    def test_sieve_evaluator(self, sieve_dataset):
        ds = sieve_dataset
        workload = [2] * 100 + [5] * 80
        sieve = SieveCollection(dim=ds.dim, metric=ds.metric, M=8, ef_construction=50, ef_search=30)
        sieve.build(
            ds.train,
            labels=ds.train_labels,
            workload_predicates=workload,
            budget_mb=100.0,
            target_recall=0.90,
            min_predicate_freq=10,
        )

        # 生成过滤查询并计算 ground truth
        queries, fns = generate_filtered_queries(ds, filter_type="label", selectivity=0.15, seed=1)
        # 只评测前 20 条
        n_eval = 20
        ds_eval = ds
        ds_eval.test = queries[:n_eval]
        # 计算过滤 ground truth（暴力）
        bf = BruteForceIndex(dim=ds.dim, metric=ds.metric)
        bf.build(ds.train, labels=ds.train_labels)
        gt = np.full((n_eval, 10), -1, dtype=int)
        for i in range(n_eval):
            inds, _ = bf.query(queries[i], k=10, filter_fn=fns[i])
            gt[i, : len(inds)] = inds
        ds_eval.ground_truth = gt

        ev = Evaluator(ds_eval, k=10)
        # 为 evaluator 提供 filter_label hint
        result = ev.evaluate(sieve, filter_fns=fns[:n_eval], min_query_time_sec=0.1)
        print(f"SIEVE evaluator result: recall={result.recall:.3f}, qps={result.qps:.1f}")
        assert result.recall >= 0.70


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
