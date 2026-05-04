"""
启发式索引选型器。
根据工作负载特征，推荐最适合的索引算法与参数配置。
"""

import time
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass

from rag_index.core import HNSWIndex, SieveCollection, WSTIndex
from rag_index.advisor.workload_parser import WorkloadProfile
from rag_index.advisor.cost_model import CostModel
from rag_index.benchmark.datasets import VectorDataset


@dataclass
class IndexRecommendation:
    """索引推荐结果。"""
    recommended_index: str  # "HNSW", "SIEVE", "WST"
    reason: str
    params: Dict[str, Any]
    estimated_recall: float
    estimated_qps: float
    estimated_size_mb: float
    estimated_build_time_sec: float


class HeuristicSelector:
    """
    基于规则的启发式索引选型器。

    决策逻辑：
    1. 无过滤 / 极少过滤 -> 基础 HNSW。
    2. 主要是离散标签等值过滤 -> SIEVE（带工作负载感知子索引）。
    3. 主要是数值范围过滤 -> WST。
    4. 混合过滤 -> 根据主导类型选择，或推荐 SIEVE（更通用）。
    """

    def __init__(
        self,
        target_recall: float = 0.95,
        budget_mb: float = 500.0,
    ) -> None:
        self.target_recall = target_recall
        self.budget_mb = budget_mb

    def recommend(
        self,
        dataset: VectorDataset,
        workload: WorkloadProfile,
    ) -> IndexRecommendation:
        """
        根据数据集和工作负载特征，输出索引推荐。
        """
        # 分析过滤类型占比
        total = workload.total_queries
        if total == 0:
            return self._recommend_hnsw(dataset, reason="工作负载为空，默认基础 HNSW")

        type_ratios = {k: v / total for k, v in workload.filter_types.items()}

        # 判断主导类型
        if type_ratios.get("range", 0) > 0.5:
            return self._recommend_wst(dataset, workload, reason="工作负载以数值范围过滤为主")
        elif type_ratios.get("label_eq", 0) > 0.3 or type_ratios.get("label_multi", 0) > 0.3 or type_ratios.get("label", 0) > 0.3:
            return self._recommend_sieve(dataset, workload, reason="工作负载以标签过滤为主")
        else:
            return self._recommend_hnsw(dataset, reason="工作负载过滤特征不明显，推荐通用 HNSW")

    def _recommend_hnsw(self, dataset: VectorDataset, reason: str) -> IndexRecommendation:
        # 默认参数
        params = {"M": 16, "ef_construction": 200, "ef_search": 50}
        # 若维度高，适当增大 M
        if dataset.dim > 256:
            params["M"] = 32
        return IndexRecommendation(
            recommended_index="HNSW",
            reason=reason,
            params=params,
            estimated_recall=0.95,
            estimated_qps=10000.0,
            estimated_size_mb=dataset.train.shape[0] * dataset.dim * 4 / (1024 * 1024) * 1.5,
            estimated_build_time_sec=0.0,
        )

    def _recommend_sieve(self, dataset: VectorDataset, workload: WorkloadProfile, reason: str) -> IndexRecommendation:
        # 从 predicate_freq 提取高频标签作为 workload_predicates
        pred_freq = workload.predicate_freq
        # 如果频次信息不够，用训练集标签分布补充
        if not pred_freq and dataset.train_labels is not None:
            pred_freq = {int(l): 1 for l in np.unique(dataset.train_labels)}

        workload_predicates = []
        for pv, cnt in pred_freq.items():
            workload_predicates.extend([pv] * cnt)

        params = {
            "M": 16,
            "ef_construction": 200,
            "ef_search": 50,
            "budget_mb": self.budget_mb,
            "workload_predicates": workload_predicates,
            "target_recall": self.target_recall,
            "min_predicate_freq": 2,
        }
        return IndexRecommendation(
            recommended_index="SIEVE",
            reason=reason,
            params=params,
            estimated_recall=self.target_recall,
            estimated_qps=5000.0,
            estimated_size_mb=self.budget_mb * 2,
            estimated_build_time_sec=0.0,
        )

    def _recommend_wst(self, dataset: VectorDataset, workload: WorkloadProfile, reason: str) -> IndexRecommendation:
        params = {
            "M": 16,
            "ef_construction": 200,
            "ef_search": 50,
            "beta": 2,
            "min_leaf_size": max(100, dataset.train.shape[0] // 100),
            "strategy": "tree_search",
        }
        # 若数据量大，增大 min_leaf_size 减少节点数
        if dataset.train.shape[0] > 100000:
            params["min_leaf_size"] = max(500, dataset.train.shape[0] // 200)
        return IndexRecommendation(
            recommended_index="WST",
            reason=reason,
            params=params,
            estimated_recall=self.target_recall,
            estimated_qps=3000.0,
            estimated_size_mb=dataset.train.shape[0] * dataset.dim * 4 / (1024 * 1024) * 2.5,
            estimated_build_time_sec=0.0,
        )

    def profile_and_recommend(
        self,
        dataset: VectorDataset,
        workload: WorkloadProfile,
        sample_n: int = 2000,
        sample_q: int = 100,
    ) -> IndexRecommendation:
        """
        带离线 profiling 的推荐：实际构建候选索引并采样测试，选出最优配置。
        时间开销较大，适合对精度要求高的场景。
        """
        rec = self.recommend(dataset, workload)
        # 对推荐索引做快速 profiling
        n = min(sample_n, dataset.train.shape[0])
        indices = np.random.choice(dataset.train.shape[0], size=n, replace=False)
        sample_data = dataset.train[indices]
        sample_labels = dataset.train_labels[indices] if dataset.train_labels is not None else None
        sample_attrs = dataset.train_num_attrs[indices] if dataset.train_num_attrs is not None else None

        # 用 brute force 计算 sample 上的 ground truth
        from rag_index.core import BruteForceIndex
        bf = BruteForceIndex(dim=dataset.dim, metric=dataset.metric)
        bf.build(sample_data)
        sample_queries = dataset.test[:sample_q]
        gt, _ = bf.query(sample_queries, k=10)

        cost_model = CostModel(sample_data, sample_queries, gt, metric=dataset.metric)
        query_profiles = [{"ef_search": e} for e in [10, 20, 30, 50, 80]]

        if rec.recommended_index == "HNSW":
            result = cost_model.estimate(HNSWIndex, rec.params, query_profiles)
        elif rec.recommended_index == "SIEVE":
            result = cost_model.estimate(
                SieveCollection,
                {k: v for k, v in rec.params.items() if k in ("M", "ef_construction")},
                query_profiles,
                build_extra_kwargs={"labels": sample_labels},
            )
        elif rec.recommended_index == "WST":
            result = cost_model.estimate(
                WSTIndex,
                {k: v for k, v in rec.params.items() if k in ("M", "ef_construction", "beta", "min_leaf_size")},
                query_profiles,
                build_extra_kwargs={"num_attrs": sample_attrs},
            )
        else:
            return rec

        ef, lat, rec_recall = CostModel.recommend_ef_for_target(result["profiles"], self.target_recall)
        rec.params["ef_search"] = ef
        rec.estimated_recall = rec_recall
        rec.estimated_qps = 1000.0 / lat if lat > 0 else 0.0
        rec.estimated_size_mb = result["size_mb"]
        rec.estimated_build_time_sec = result["build_time_sec"]
        rec.reason += f" | profiling: recall={rec_recall:.3f} at ef={ef}, latency={lat:.3f}ms"
        return rec
