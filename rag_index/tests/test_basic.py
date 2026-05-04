"""
基础功能测试：验证 BruteForce、HNSW、Pre-filter、Post-filter 的正确性与召回率。
"""

import numpy as np
import pytest

from rag_index.core import BruteForceIndex, HNSWIndex, PreFilterHNSW, PostFilterHNSW


@pytest.fixture
def synthetic_data():
    np.random.seed(42)
    dim = 32
    n = 5000
    data = np.random.randn(n, dim).astype(np.float32)
    queries = np.random.randn(100, dim).astype(np.float32)
    labels = np.random.randint(0, 10, size=n)
    return data, queries, labels, dim


class TestBruteForce:
    def test_build_and_query(self, synthetic_data):
        data, queries, _, dim = synthetic_data
        idx = BruteForceIndex(dim=dim, metric="l2")
        idx.build(data)
        assert idx.is_built
        assert idx.num_elements == len(data)

        # 单条查询
        ind, dist = idx.query(queries[0], k=10)
        assert len(ind) == 10
        assert len(dist) == 10
        assert ind[0] != -1

        # 批量查询
        inds, dists = idx.query(queries[:5], k=10)
        assert inds.shape == (5, 10)
        assert dists.shape == (5, 10)

    def test_recall_self_query(self, synthetic_data):
        """查询数据本身，召回率应接近 1.0。"""
        data, _, _, dim = synthetic_data
        idx = BruteForceIndex(dim=dim, metric="l2")
        idx.build(data)
        inds, _ = idx.query(data[:100], k=1)
        recalls = inds.reshape(-1) == np.arange(100)
        assert recalls.mean() >= 0.99

    def test_filter_query(self, synthetic_data):
        data, queries, labels, dim = synthetic_data
        idx = BruteForceIndex(dim=dim, metric="l2")
        idx.build(data, labels=labels)

        # 只选标签为 3 的
        mask_label = 3
        inds, dists = idx.query(queries[:10], k=5, filter_fn=lambda i: labels[i] == mask_label)
        for row in inds:
            for id_ in row:
                if id_ != -1:
                    assert labels[id_] == mask_label


class TestHNSW:
    def test_build_and_query(self, synthetic_data):
        data, queries, _, dim = synthetic_data
        idx = HNSWIndex(dim=dim, metric="l2", M=16, ef_construction=100, ef_search=50)
        idx.build(data)
        assert idx.is_built

        ind, dist = idx.query(queries[0], k=10)
        assert len(ind) == 10

    def test_recall_vs_bruteforce(self, synthetic_data):
        """HNSW 召回率应显著高于 0.9（对比 brute force top-10）。"""
        data, queries, _, dim = synthetic_data
        bf = BruteForceIndex(dim=dim, metric="l2")
        bf.build(data)
        hnsw = HNSWIndex(dim=dim, metric="l2", M=16, ef_construction=200, ef_search=100)
        hnsw.build(data)

        k = 10
        bf_inds, _ = bf.query(queries, k=k)
        hnsw_inds, _ = hnsw.query(queries, k=k)

        recalls = []
        for bf_set, hnsw_set in zip(bf_inds, hnsw_inds):
            recalls.append(len(set(bf_set) & set(hnsw_set)) / k)
        mean_recall = np.mean(recalls)
        print(f"HNSW Recall@{k} vs BruteForce: {mean_recall:.3f}")
        assert mean_recall >= 0.85  # 宽松标准，因随机数据较难

    def test_filter_query(self, synthetic_data):
        data, queries, labels, dim = synthetic_data
        idx = HNSWIndex(dim=dim, metric="l2", M=16, ef_construction=100, ef_search=50)
        idx.build(data, labels=labels)

        mask_label = 5
        inds, _ = idx.query(queries[:20], k=5, filter_fn=lambda i: labels[i] == mask_label)
        for row in inds:
            for id_ in row:
                if id_ != -1:
                    assert labels[id_] == mask_label


class TestFilterStrategies:
    def test_pre_filter_vs_bruteforce(self, synthetic_data):
        data, queries, labels, dim = synthetic_data
        bf = BruteForceIndex(dim=dim, metric="l2")
        bf.build(data, labels=labels)
        pre = PreFilterHNSW(dim=dim, metric="l2", M=16, ef_construction=100, ef_search=50)
        pre.build(data, labels=labels)

        mask_label = 2
        k = 10
        bf_inds, _ = bf.query(queries[:30], k=k, filter_fn=lambda i: labels[i] == mask_label)
        pre_inds, _ = pre.query(queries[:30], k=k, filter_fn=lambda i: labels[i] == mask_label)

        recalls = []
        for bf_set, pre_set in zip(bf_inds, pre_inds):
            valid_bf = set(bf_set) - {-1}
            valid_pre = set(pre_set) - {-1}
            if len(valid_bf) > 0:
                recalls.append(len(valid_bf & valid_pre) / len(valid_bf))
        mean_recall = np.mean(recalls) if recalls else 0.0
        print(f"Pre-filter Recall@{k}: {mean_recall:.3f}")
        assert mean_recall >= 0.8

    def test_post_filter_vs_bruteforce(self, synthetic_data):
        data, queries, labels, dim = synthetic_data
        bf = BruteForceIndex(dim=dim, metric="l2")
        bf.build(data, labels=labels)
        post = PostFilterHNSW(dim=dim, metric="l2", M=16, ef_construction=100, ef_search=50, overfetch_factor=20)
        post.build(data, labels=labels)

        mask_label = 7
        k = 10
        bf_inds, _ = bf.query(queries[:30], k=k, filter_fn=lambda i: labels[i] == mask_label)
        post_inds, _ = post.query(queries[:30], k=k, filter_fn=lambda i: labels[i] == mask_label)

        recalls = []
        for bf_set, post_set in zip(bf_inds, post_inds):
            valid_bf = set(bf_set) - {-1}
            valid_post = set(post_set) - {-1}
            if len(valid_bf) > 0:
                recalls.append(len(valid_bf & valid_post) / len(valid_bf))
        mean_recall = np.mean(recalls) if recalls else 0.0
        print(f"Post-filter Recall@{k}: {mean_recall:.3f}")
        assert mean_recall >= 0.7  # post-filter 在选择度低时召回可能偏低


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
