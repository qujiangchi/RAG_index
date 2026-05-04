"""
暴力检索（精确最近邻）基线实现。
用于验证召回率和作为性能下限对比。
"""

import time
import numpy as np
from typing import Optional, Callable, Tuple, Dict, Any
from .base_index import BaseIndex


class BruteForceIndex(BaseIndex):
    """
    暴力精确检索。
    支持可选的 filter_fn 在计算距离后过滤。
    """

    def __init__(self, dim: int, metric: str = "l2", name: str = "bruteforce") -> None:
        super().__init__(dim, metric, name)
        self.data: Optional[np.ndarray] = None
        self.labels: Optional[np.ndarray] = None
        self.num_attrs: Optional[np.ndarray] = None
        self._build_time_sec = 0.0

    def build(
        self,
        data: np.ndarray,
        labels: Optional[np.ndarray] = None,
        num_attrs: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> None:
        t0 = time.perf_counter()
        if data.ndim != 2 or data.shape[1] != self.dim:
            raise ValueError(f"data shape mismatch: expected (_, {self.dim}), got {data.shape}")
        self.data = np.asarray(data, dtype=np.float32)
        self.num_elements = self.data.shape[0]
        if labels is not None:
            self.labels = np.asarray(labels)
        if num_attrs is not None:
            self.num_attrs = np.asarray(num_attrs)
        self._build_time_sec = time.perf_counter() - t0
        self.is_built = True

    def _distance(self, q: np.ndarray, x: np.ndarray) -> np.ndarray:
        """计算 q 与 x 中所有向量的距离。"""
        if self.metric == "l2":
            return np.linalg.norm(x - q, axis=1)
        elif self.metric == "ip":
            return -np.dot(x, q)  # 内积越大越相似，取负转为距离
        elif self.metric == "cosine":
            q_norm = q / (np.linalg.norm(q) + 1e-10)
            x_norm = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-10)
            return 1.0 - np.dot(x_norm, q_norm)
        else:
            raise ValueError(f"Unsupported metric: {self.metric}")

    def query(
        self,
        q: np.ndarray,
        k: int = 10,
        filter_fn: Optional[Callable[[int], bool]] = None,
        **kwargs: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not self.is_built or self.data is None:
            raise RuntimeError("Index not built yet. Call build() first.")

        single_query = q.ndim == 1
        if single_query:
            q = q.reshape(1, -1)

        m = q.shape[0]
        all_indices = []
        all_distances = []

        for i in range(m):
            qi = q[i]
            dists = self._distance(qi, self.data)

            if filter_fn is not None:
                valid_mask = np.array([filter_fn(idx) for idx in range(self.num_elements)], dtype=bool)
                # 无效条目设为无穷大（或极大值），确保不会被选中
                dists = np.where(valid_mask, dists, np.inf)

            # 取 top-k 最小距离
            if k >= self.num_elements:
                part_indices = np.arange(self.num_elements)
                part_distances = dists
            else:
                part_indices = np.argpartition(dists, kth=min(k - 1, self.num_elements - 1))[:k]
                part_distances = dists[part_indices]
                # 排序使结果更稳定
                order = np.argsort(part_distances)
                part_indices = part_indices[order]
                part_distances = part_distances[order]

            # pad 到 k（如果有效结果不足 k 个）
            if len(part_indices) < k:
                pad_len = k - len(part_indices)
                part_indices = np.concatenate([part_indices, np.full(pad_len, -1, dtype=int)])
                part_distances = np.concatenate([part_distances, np.full(pad_len, np.inf, dtype=np.float32)])

            all_indices.append(part_indices[:k])
            all_distances.append(part_distances[:k])

        indices = np.vstack(all_indices)
        distances = np.vstack(all_distances)

        if single_query:
            return indices[0], distances[0]
        return indices, distances

    def save(self, path: str) -> None:
        np.savez(
            path,
            data=self.data,
            labels=self.labels,
            num_attrs=self.num_attrs,
            dim=self.dim,
            metric=self.metric,
            name=self.name,
        )

    def load(self, path: str) -> None:
        loaded = np.load(path, allow_pickle=True)
        self.data = loaded["data"]
        self.dim = int(loaded["dim"])
        self.metric = str(loaded["metric"])
        self.name = str(loaded["name"])
        self.num_elements = self.data.shape[0]
        if "labels" in loaded:
            self.labels = loaded["labels"]
        if "num_attrs" in loaded:
            self.num_attrs = loaded["num_attrs"]
        self.is_built = True

    def get_stats(self) -> Dict[str, Any]:
        stats = super().get_stats()
        stats["build_time_sec"] = self._build_time_sec
        if self.data is not None:
            stats["index_size_mb"] = self.data.nbytes / (1024 * 1024)
        return stats
