"""
过滤检索的基线策略：Pre-filter 与 Post-filter。
均基于 HNSWIndex 封装，用于与 SIEVE / β-WST 做对比。
"""

import time
import numpy as np
from typing import Optional, Callable, Tuple, Dict, Any

from .hnsw_engine import HNSWIndex


class PreFilterHNSW(HNSWIndex):
    """
    Pre-filter 策略：
    在 build 阶段不区分过滤条件；
    在 query 阶段，先根据 filter_fn 确定候选子集，
    然后对该子集重新建立临时 HNSW 索引并查询。

    注意：此策略 query 时延迟高（需实时建子索引），
    仅适合选择度较高（候选集大）或离线预分区的场景。
    在本实现中，为简化起见，query 时对候选子集做暴力扫描
    或建小索引（若候选集足够大）。
    """

    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        name: str = "hnsw_prefilter",
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        num_threads: int = -1,
        brute_force_threshold: int = 500,
    ) -> None:
        super().__init__(dim, metric, name, M, ef_construction, ef_search, num_threads)
        self.brute_force_threshold = brute_force_threshold

    def build(
        self,
        data: np.ndarray,
        labels: Optional[np.ndarray] = None,
        num_attrs: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> None:
        """Pre-filter 在 build 阶段与标准 HNSW 无异。"""
        super().build(data, labels=labels, num_attrs=num_attrs, **kwargs)

    def query(
        self,
        q: np.ndarray,
        k: int = 10,
        filter_fn: Optional[Callable[[int], bool]] = None,
        **kwargs: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if filter_fn is None:
            return super().query(q, k=k, filter_fn=None, **kwargs)

        q = np.asarray(q, dtype=np.float32)
        single_query = q.ndim == 1
        if single_query:
            q = q.reshape(1, -1)
        m = q.shape[0]

        # 获取满足条件的候选索引
        candidates = np.array([i for i in range(self.num_elements) if filter_fn(i)], dtype=int)

        if len(candidates) == 0:
            # 无候选，返回 -1 和 inf
            empty_idx = np.full((m, k), -1, dtype=int)
            empty_dist = np.full((m, k), np.inf, dtype=np.float32)
            return (empty_idx[0], empty_dist[0]) if single_query else (empty_idx, empty_dist)

        if len(candidates) <= self.brute_force_threshold:
            # 候选集小，暴力扫描
            candidate_data = self._data[candidates]
            # 计算距离
            if self.metric == "l2":
                dists = np.linalg.norm(candidate_data[None, :, :] - q[:, None, :], axis=2)
            elif self.metric == "ip":
                dists = -np.dot(q, candidate_data.T)
            elif self.metric == "cosine":
                q_norm = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-10)
                c_norm = candidate_data / (np.linalg.norm(candidate_data, axis=1, keepdims=True) + 1e-10)
                dists = 1.0 - np.dot(q_norm, c_norm.T)
            else:
                raise ValueError(f"Unsupported metric: {self.metric}")

            # 取 top-k
            all_indices = []
            all_distances = []
            for i in range(m):
                row_dists = dists[i]
                if k >= len(candidates):
                    part_idx = np.arange(len(candidates))
                    part_dist = row_dists
                else:
                    part_idx = np.argpartition(row_dists, kth=min(k - 1, len(candidates) - 1))[:k]
                    part_dist = row_dists[part_idx]
                    order = np.argsort(part_dist)
                    part_idx = part_idx[order]
                    part_dist = part_dist[order]
                # 映射回原始索引
                part_idx = candidates[part_idx]
                # pad
                if len(part_idx) < k:
                    pad_len = k - len(part_idx)
                    part_idx = np.concatenate([part_idx, np.full(pad_len, -1, dtype=int)])
                    part_dist = np.concatenate([part_dist, np.full(pad_len, np.inf, dtype=np.float32)])
                all_indices.append(part_idx[:k])
                all_distances.append(part_dist[:k])
            indices = np.vstack(all_indices)
            distances = np.vstack(all_distances)
        else:
            # 候选集大，建临时小索引
            temp_index = HNSWIndex(
                dim=self.dim,
                metric=self.metric,
                name="temp_prefilter",
                M=min(self.M, 16),
                ef_construction=self.ef_construction,
                ef_search=self.ef_search,
                num_threads=1,
            )
            temp_index.build(self._data[candidates])
            labels, distances = temp_index.query(q, k=k)
            # 将临时索引内的局部 id 映射回全局 id
            # hnswlib 返回的是添加顺序的 0-based 索引
            indices = np.where(labels >= 0, candidates[labels], -1)

        if single_query:
            return indices[0], distances[0]
        return indices, distances


class PostFilterHNSW(HNSWIndex):
    """
    Post-filter 策略：
    先使用标准 HNSW 无过滤查询一个较大的候选池（overfetch），
    然后对结果应用 filter_fn，保留满足条件的前 k 个。

    参数 overfetch_factor 控制超取倍数：
        实际查询数量 = k * overfetch_factor
    """

    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        name: str = "hnsw_postfilter",
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        num_threads: int = -1,
        overfetch_factor: int = 10,
    ) -> None:
        super().__init__(dim, metric, name, M, ef_construction, ef_search, num_threads)
        self.overfetch_factor = overfetch_factor

    def query(
        self,
        q: np.ndarray,
        k: int = 10,
        filter_fn: Optional[Callable[[int], bool]] = None,
        **kwargs: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if filter_fn is None:
            return super().query(q, k=k, filter_fn=None, **kwargs)

        q = np.asarray(q, dtype=np.float32)
        single_query = q.ndim == 1
        if single_query:
            q = q.reshape(1, -1)
        m = q.shape[0]

        fetch_k = min(k * self.overfetch_factor, self.num_elements)
        # 无过滤超取
        labels, distances = super().query(q, k=fetch_k, filter_fn=None, **kwargs)

        all_indices = []
        all_distances = []
        for i in range(m):
            row_labels = labels[i]
            row_distances = distances[i]
            # 应用过滤
            valid = np.array([filter_fn(idx) for idx in row_labels], dtype=bool)
            filtered_labels = row_labels[valid][:k]
            filtered_distances = row_distances[valid][:k]
            # pad
            if len(filtered_labels) < k:
                pad_len = k - len(filtered_labels)
                filtered_labels = np.concatenate([filtered_labels, np.full(pad_len, -1, dtype=int)])
                filtered_distances = np.concatenate([filtered_distances, np.full(pad_len, np.inf, dtype=np.float32)])
            all_indices.append(filtered_labels)
            all_distances.append(filtered_distances)

        indices = np.vstack(all_indices)
        distances = np.vstack(all_distances)

        if single_query:
            return indices[0], distances[0]
        return indices, distances
