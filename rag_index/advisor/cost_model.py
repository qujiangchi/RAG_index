"""
简化代价模型。
通过小规模离线采样，快速估计索引配置的性能（recall, latency, size）。
"""

import time
import numpy as np
from typing import Type, Dict, Any, Tuple, Optional, List

from rag_index.core.base_index import BaseIndex
from rag_index.benchmark.datasets import VectorDataset


class CostModel:
    """
    针对向量索引的简化三维代价模型。

    通过构建微型索引并查询少量样本，拟合：
        recall = f(ef_search)
        latency = g(ef_search)
        size  = h(M, n_elements)
    """

    def __init__(self, sample_data: np.ndarray, sample_queries: np.ndarray, sample_gt: np.ndarray, metric: str = "l2"):
        self.sample_data = sample_data
        self.sample_queries = sample_queries
        self.sample_gt = sample_gt
        self.metric = metric

    def estimate(
        self,
        index_cls: Type[BaseIndex],
        build_kwargs: Dict[str, Any],
        query_kwargs_list: List[Dict[str, Any]],
        k: int = 10,
        build_extra_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        对一组查询参数进行 profiling，返回性能曲线。

        Returns
        -------
        dict
            {"build_time_sec": ..., "size_mb": ..., "profiles": [{"ef_search": ..., "recall": ..., "latency_ms": ...}, ...]}
        """
        idx = index_cls(dim=self.sample_data.shape[1], metric=self.metric, **build_kwargs)
        t0 = time.perf_counter()
        be = build_extra_kwargs or {}
        idx.build(self.sample_data, **be)
        build_time = time.perf_counter() - t0
        stats = idx.get_stats()
        size_mb = stats.get("index_size_mb", 0.0)

        profiles = []
        nq = self.sample_queries.shape[0]
        for qk in query_kwargs_list:
            t0 = time.perf_counter()
            pred, _ = idx.query(self.sample_queries, k=k, **qk)
            latency_ms = (time.perf_counter() - t0) / nq * 1000.0

            recalls = []
            for i in range(nq):
                gt_set = set(self.sample_gt[i]) - {-1}
                if len(gt_set) == 0:
                    continue
                pred_set = set(pred[i]) - {-1}
                recalls.append(len(gt_set & pred_set) / len(gt_set))
            recall = float(np.mean(recalls)) if recalls else 0.0
            profiles.append({**qk, "recall": recall, "latency_ms": latency_ms})

        return {
            "build_time_sec": build_time,
            "size_mb": size_mb,
            "profiles": profiles,
        }

    @staticmethod
    def recommend_ef_for_target(
        profiles: List[Dict[str, Any]], target_recall: float
    ) -> Tuple[int, float, float]:
        """
        从 profiling 曲线中找到满足 target_recall 的最小 ef_search。
        返回 (ef_search, latency_ms, recall)。
        """
        candidates = [(p.get("ef_search", 50), p["latency_ms"], p["recall"]) for p in profiles if p["recall"] >= target_recall]
        if not candidates:
            # 无法满足，返回最大 ef
            best = max(profiles, key=lambda x: x["recall"])
            return (best.get("ef_search", 50), best["latency_ms"], best["recall"])
        ef, lat, rec = min(candidates, key=lambda x: x[1])
        return ef, lat, rec
