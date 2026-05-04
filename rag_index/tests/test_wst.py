"""
β-WST 测试。
"""

import numpy as np
import pytest

from rag_index.core import WSTIndex, BruteForceIndex
from rag_index.benchmark import generate_synthetic_dataset, compute_ground_truth, Evaluator


@pytest.fixture
def wst_dataset():
    ds = generate_synthetic_dataset(
        name="wst_test",
        n_train=5000,
        n_test=200,
        dim=32,
        metric="l2",
        n_labels=5,
        num_attr_range=(0.0, 1000.0),
        seed=42,
    )
    ds = compute_ground_truth(ds, k=10)
    return ds


class TestWSTIndex:
    def test_build_and_tree_search(self, wst_dataset):
        ds = wst_dataset
        wst = WSTIndex(dim=ds.dim, metric=ds.metric, M=8, ef_construction=50, ef_search=30)
        wst.build(ds.train, num_attrs=ds.train_num_attrs, beta=2, min_leaf_size=200)
        assert wst.is_built
        stats = wst.get_stats()
        assert stats["num_nodes"] > 0

        # 范围查询
        q = ds.test[0]
        low, high = 300.0, 700.0
        inds, dists = wst.query(q, k=10, range_filter=(low, high), strategy="tree_search")
        assert len(inds) == 10
        for idx in inds:
            if idx != -1:
                assert low <= ds.train_num_attrs[idx] <= high

    def test_optimized_postfiltering(self, wst_dataset):
        ds = wst_dataset
        wst = WSTIndex(dim=ds.dim, metric=ds.metric, M=8, ef_construction=50, ef_search=30)
        wst.build(ds.train, num_attrs=ds.train_num_attrs, beta=2, min_leaf_size=200, strategy="optimized_postfiltering")

        q = ds.test[0]
        low, high = 200.0, 800.0
        inds, dists = wst.query(q, k=10, range_filter=(low, high), strategy="optimized_postfiltering")
        assert len(inds) == 10
        for idx in inds:
            if idx != -1:
                assert low <= ds.train_num_attrs[idx] <= high

    def test_wst_recall_vs_bruteforce(self, wst_dataset):
        ds = wst_dataset
        wst = WSTIndex(dim=ds.dim, metric=ds.metric, M=8, ef_construction=50, ef_search=30)
        wst.build(ds.train, num_attrs=ds.train_num_attrs, beta=2, min_leaf_size=200)

        bf = BruteForceIndex(dim=ds.dim, metric=ds.metric)
        bf.build(ds.train, num_attrs=ds.train_num_attrs)

        queries = ds.test[:30]
        k = 10
        low, high = 300.0, 700.0
        bf_inds, _ = bf.query(queries, k=k, filter_fn=lambda i: low <= ds.train_num_attrs[i] <= high)
        wst_inds, _ = wst.query(queries, k=k, range_filter=(low, high), strategy="tree_search")

        recalls = []
        for bfi, wi in zip(bf_inds, wst_inds):
            gt_set = set(bfi) - {-1}
            if len(gt_set) == 0:
                continue
            pred_set = set(wi) - {-1}
            recalls.append(len(gt_set & pred_set) / len(gt_set))
        mean_recall = np.mean(recalls) if recalls else 0.0
        print(f"WST Recall@10 for range [{low},{high}]: {mean_recall:.3f}")
        assert mean_recall >= 0.75

    def test_wst_evaluator(self, wst_dataset):
        ds = wst_dataset
        wst = WSTIndex(dim=ds.dim, metric=ds.metric, M=8, ef_construction=50, ef_search=30)
        wst.build(ds.train, num_attrs=ds.train_num_attrs, beta=2, min_leaf_size=200)

        # 为特定范围计算 ground truth
        low, high = 300.0, 700.0
        bf = BruteForceIndex(dim=ds.dim, metric=ds.metric)
        bf.build(ds.train, num_attrs=ds.train_num_attrs)
        n_eval = 20
        queries = ds.test[:n_eval]
        gt = np.full((n_eval, 10), -1, dtype=int)
        for i in range(n_eval):
            inds, _ = bf.query(queries[i], k=10, filter_fn=lambda idx: low <= ds.train_num_attrs[idx] <= high)
            gt[i, :len(inds)] = inds

        ds_eval = ds
        ds_eval.test = queries
        ds_eval.ground_truth = gt

        ev = Evaluator(ds_eval, k=10)
        # evaluator 需要 filter_fns，但 WST 使用 range_filter
        # 这里传 filter_fns 仅用于保证 evaluator 的 query 循环，实际 WST 内部用 range_filter
        fns = [lambda idx, l=low, h=high, attrs=ds.train_num_attrs: l <= attrs[idx] <= h for _ in range(n_eval)]
        result = ev.evaluate(wst, filter_fns=fns, min_query_time_sec=0.1, query_kwargs={"range_filter": (low, high)})
        print(f"WST evaluator result: recall={result.recall:.3f}, qps={result.qps:.1f}")
        assert result.recall >= 0.70


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
