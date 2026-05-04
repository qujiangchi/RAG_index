"""
SIEVE 简化实现。

核心思想（基于 Li et al., PVLDB 2025）：
1. 从历史工作负载中提取高频 predicate（此处简化为离散标签等值）。
2. 为每个高频 predicate 构建一个子索引（基于 hnswlib）。
3. 通过离线 profiling 建立代价模型（size vs recall vs latency）。
4. 在内存预算约束下，贪心选择最有价值的子索引加入集合。
5. 查询时根据 predicate 和 target_recall 路由到最优子索引，或回退到基础 HNSW。

本实现为教学/毕设简化版，predicate 仅支持单标签等值过滤。
"""

import time
import numpy as np
from typing import Optional, Callable, Tuple, Dict, List, Any
from collections import Counter

from .base_index import BaseIndex
from .hnsw_engine import HNSWIndex


class SubIndex:
    """
    SIEVE 中的一个子索引，对应一个特定 predicate。
    """
    def __init__(self, predicate_value: Any, data_indices: np.ndarray, index: HNSWIndex):
        self.predicate_value = predicate_value
        self.data_indices = data_indices  # 该子索引在原始数据中的索引映射
        self.index = index
        self.size_mb = index.get_stats().get("index_size_mb", 0.0)
        self.build_time_sec = index.get_stats().get("build_time_sec", 0.0)
        # 代价模型参数：recall -> 所需 ef_search 的映射
        self.ef_recall_profile: List[Tuple[int, float]] = []


class CostModel:
    """
    简化三维代价模型。
    通过小规模离线采样，拟合每个子索引的 recall-latency 关系。
    """
    def __init__(self, sample_queries: np.ndarray, sample_gt: Dict[Any, np.ndarray], k: int = 10):
        """
        Parameters
        ----------
        sample_queries : np.ndarray
            用于 profiling 的查询向量。
        sample_gt : dict[predicate_value -> np.ndarray]
            各 predicate 下的 ground truth 索引。
        k : int
        """
        self.sample_queries = sample_queries
        self.sample_gt = sample_gt
        self.k = k

    def profile(self, sub: SubIndex, ef_search_values: List[int]) -> List[Tuple[int, float, float]]:
        """
        对子索引进行 profiling，返回 [(ef_search, recall, avg_latency_ms), ...]。
        """
        pv = sub.predicate_value
        gt = self.sample_gt.get(pv)
        if gt is None or len(gt) == 0:
            return []

        results = []
        nq = min(len(self.sample_queries), gt.shape[0])
        queries = self.sample_queries[:nq]
        gt = gt[:nq]

        for ef in ef_search_values:
            t0 = time.perf_counter()
            pred, _ = sub.index.query(queries, k=self.k, ef_search=ef)
            latency = (time.perf_counter() - t0) / nq * 1000.0  # ms per query

            recalls = []
            for i in range(nq):
                gt_set = set(gt[i]) - {-1}
                if len(gt_set) == 0:
                    continue
                pred_set = set(pred[i]) - {-1}
                recalls.append(len(gt_set & pred_set) / len(gt_set))
            recall = float(np.mean(recalls)) if recalls else 0.0
            results.append((ef, recall, latency))
        return results

    def estimate_latency(self, sub: SubIndex, target_recall: float) -> Tuple[float, int]:
        """
        估算达到 target_recall 所需的 latency 和 ef_search。
        返回 (latency_ms, ef_search)。
        """
        profile = sub.ef_recall_profile
        if not profile:
            return (float("inf"), 50)
        # 找到满足 recall >= target_recall 的最小 ef
        candidates = [(lat, ef, rec) for ef, rec, lat in profile if rec >= target_recall]
        if not candidates:
            # 无法满足，取最大 ef
            ef, rec, lat = profile[-1]
            return (lat, ef)
        lat, ef, _ = min(candidates, key=lambda x: x[0])
        return (lat, ef)


class SieveCollection(BaseIndex):
    """
    SIEVE 简化版索引集合。

    额外参数（通过 build kwargs 传入）：
        budget_mb : float
            子索引集合的内存预算（MB），不包含基础索引。
        workload_predicates : list
            历史查询中出现过的 predicate 值列表（标签值）。
        min_predicate_freq : int, default 2
            只考虑出现次数 >= 此阈值的 predicate。
        target_recall : float, default 0.95
            构建时代价模型使用的目标召回率。
        profiling_k : int, default 10
            离线 profiling 的 k 值。
    """

    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        name: str = "sieve",
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        num_threads: int = -1,
    ) -> None:
        super().__init__(dim, metric, name)
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.num_threads = num_threads

        self.base_index: Optional[HNSWIndex] = None
        self.sub_indexes: Dict[Any, SubIndex] = {}
        self.cost_model: Optional[CostModel] = None
        self.labels: Optional[np.ndarray] = None
        self._build_time_sec = 0.0
        self._budget_mb = 0.0

    def build(
        self,
        data: np.ndarray,
        labels: Optional[np.ndarray] = None,
        num_attrs: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> None:
        """
        构建 SIEVE 索引集合。
        """
        if labels is None:
            raise ValueError("SieveCollection requires labels for filtered search.")

        t0_total = time.perf_counter()
        data = np.asarray(data, dtype=np.float32)
        labels = np.asarray(labels)
        self.labels = labels
        self.num_elements = data.shape[0]

        budget_mb = kwargs.get("budget_mb", 100.0)
        workload_predicates = kwargs.get("workload_predicates", None)
        min_predicate_freq = kwargs.get("min_predicate_freq", 2)
        target_recall = kwargs.get("target_recall", 0.95)
        profiling_k = kwargs.get("profiling_k", 10)
        profiling_queries = kwargs.get("profiling_queries", None)
        self._budget_mb = budget_mb

        # ---------- 1. 构建基础索引 ----------
        base = HNSWIndex(
            dim=self.dim,
            metric=self.metric,
            name="hnsw_base",
            M=self.M,
            ef_construction=self.ef_construction,
            ef_search=self.ef_search,
            num_threads=self.num_threads,
        )
        base.build(data)
        self.base_index = base

        # ---------- 2. 分析工作负载，提取高频 predicate ----------
        if workload_predicates is not None and len(workload_predicates) > 0:
            freq = Counter(workload_predicates)
        else:
            # 如果没有提供工作负载，用训练集标签分布代替（简化）
            freq = Counter(labels.tolist())

        candidate_predicates = [pv for pv, cnt in freq.items() if cnt >= min_predicate_freq]
        # 按频率降序，优先构建高频 predicate 的子索引
        candidate_predicates.sort(key=lambda pv: freq[pv], reverse=True)

        # ---------- 3. 构建候选子索引并 profiling ----------
        # 用于 profiling 的查询：从训练数据中采样（self-query）
        n_prof = min(200, self.num_elements)
        prof_indices = np.random.choice(self.num_elements, size=n_prof, replace=False)
        prof_queries = data[prof_indices]

        # 预计算各 predicate 的 ground truth（用 brute force 在子集上）
        sample_gt: Dict[Any, np.ndarray] = {}
        candidate_subs: List[SubIndex] = []

        for pv in candidate_predicates:
            mask = labels == pv
            sub_data_indices = np.where(mask)[0]
            if len(sub_data_indices) < 10:
                continue  # 数据太少，不值得建子索引
            sub_data = data[mask]

            sub_hnsw = HNSWIndex(
                dim=self.dim,
                metric=self.metric,
                name=f"hnsw_sub_{pv}",
                M=max(4, self.M // 2),  # 子索引可以更小
                ef_construction=self.ef_construction,
                ef_search=self.ef_search,
                num_threads=1,
            )
            sub_hnsw.build(sub_data)
            sub = SubIndex(predicate_value=pv, data_indices=sub_data_indices, index=sub_hnsw)

            # 计算该 predicate 下的 ground truth（暴力法）
            gt = np.full((n_prof, profiling_k), -1, dtype=int)
            for i, q in enumerate(prof_queries):
                # 在子集内暴力找最近邻
                if self.metric == "l2":
                    dists = np.linalg.norm(sub_data - q, axis=1)
                elif self.metric == "ip":
                    dists = -np.dot(sub_data, q)
                elif self.metric == "cosine":
                    q_norm = q / (np.linalg.norm(q) + 1e-10)
                    sd_norm = sub_data / (np.linalg.norm(sub_data, axis=1, keepdims=True) + 1e-10)
                    dists = 1.0 - np.dot(sd_norm, q_norm)
                else:
                    dists = np.linalg.norm(sub_data - q, axis=1)
                topk = np.argsort(dists)[:profiling_k]
                gt[i, : len(topk)] = sub_data_indices[topk]
            sample_gt[pv] = gt
            candidate_subs.append(sub)

        # ---------- 4. 代价模型与贪心选择 ----------
        if len(candidate_subs) > 0:
            cost_model = CostModel(sample_queries=prof_queries, sample_gt=sample_gt, k=profiling_k)
            ef_values = [10, 20, 30, 50, 80, 100]
            for sub in candidate_subs:
                sub.ef_recall_profile = cost_model.profile(sub, ef_values)

            # 贪心选择：按 benefit/cost 排序，benefit = latency_reduction * freq
            base_lat, _ = cost_model.estimate_latency(
                SubIndex(predicate_value=-1, data_indices=np.arange(self.num_elements), index=base),
                target_recall,
            )

            selected = []
            used_mb = 0.0
            # 计算每个候选的边际收益
            scored = []
            for sub in candidate_subs:
                sub_lat, _ = cost_model.estimate_latency(sub, target_recall)
                pv = sub.predicate_value
                freq_val = freq.get(pv, 1)
                benefit = max(0.0, base_lat - sub_lat) * freq_val
                cost = sub.size_mb + 1e-6
                scored.append((benefit / cost, benefit, cost, sub))

            scored.sort(key=lambda x: x[0], reverse=True)
            for score, benefit, cost, sub in scored:
                if used_mb + cost <= budget_mb:
                    selected.append(sub)
                    used_mb += cost
                else:
                    break

            self.sub_indexes = {sub.predicate_value: sub for sub in selected}
            self.cost_model = cost_model

        self._build_time_sec = time.perf_counter() - t0_total
        self.is_built = True

    def query(
        self,
        q: np.ndarray,
        k: int = 10,
        filter_fn: Optional[Callable[[int], bool]] = None,
        **kwargs: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not self.is_built or self.base_index is None:
            raise RuntimeError("SieveCollection not built yet.")

        # 尝试识别 predicate 值
        filter_label = kwargs.get("filter_label", None)
        target_recall = kwargs.get("target_recall", 0.95)

        if filter_label is None and filter_fn is not None and self.labels is not None:
            # 采样识别：测试前 20 个元素，找出唯一匹配的标签值
            matched_vals = set()
            for i in range(min(20, self.num_elements)):
                if filter_fn(i):
                    matched_vals.add(int(self.labels[i]))
            if len(matched_vals) == 1:
                filter_label = matched_vals.pop()

        if filter_label is not None and filter_label in self.sub_indexes:
            sub = self.sub_indexes[filter_label]
            # 用代价模型选择 ef_search
            if self.cost_model is not None:
                _, ef_search = self.cost_model.estimate_latency(sub, target_recall)
            else:
                ef_search = self.ef_search
            pred_local, dists = sub.index.query(q, k=k, ef_search=ef_search)
            # 将局部索引映射回全局索引
            if pred_local.ndim == 1:
                pred_global = np.where(pred_local >= 0, sub.data_indices[pred_local], -1)
                return pred_global, dists
            else:
                pred_global = np.where(pred_local >= 0, sub.data_indices[pred_local], -1)
                return pred_global, dists
        else:
            # 无匹配子索引，回退到基础 HNSW + filter
            # 如果已知 filter_label，构造对应的 filter_fn
            if filter_fn is None and filter_label is not None and self.labels is not None:
                filter_fn = lambda i, lbl=filter_label, lbls=self.labels: int(lbls[i]) == lbl
            return self.base_index.query(q, k=k, filter_fn=filter_fn, ef_search=self.ef_search)

    def save(self, path: str) -> None:
        raise NotImplementedError("SieveCollection save/load not yet implemented.")

    def load(self, path: str) -> None:
        raise NotImplementedError("SieveCollection save/load not yet implemented.")

    def get_stats(self) -> Dict[str, Any]:
        stats = super().get_stats()
        stats["M"] = self.M
        stats["ef_construction"] = self.ef_construction
        stats["ef_search"] = self.ef_search
        stats["build_time_sec"] = self._build_time_sec
        stats["num_sub_indexes"] = len(self.sub_indexes)
        stats["budget_mb"] = self._budget_mb
        total_sub_size = sum(sub.size_mb for sub in self.sub_indexes.values())
        stats["sub_indexes_size_mb"] = total_sub_size
        base_size = self.base_index.get_stats().get("index_size_mb", 0.0) if self.base_index else 0.0
        stats["total_size_mb"] = base_size + total_sub_size
        return stats
