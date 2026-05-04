"""
HNSW 基础索引封装。
基于 hnswlib 的 Python 绑定，提供统一的 BaseIndex 接口。
"""

import time
import os
import numpy as np
from typing import Optional, Callable, Tuple, Dict, Any

try:
    import hnswlib
except ImportError as e:
    raise ImportError("hnswlib is required. Install via: pip install hnswlib") from e

from .base_index import BaseIndex


class HNSWIndex(BaseIndex):
    """
    HNSW 索引封装。

    支持参数:
        M : int, default 16
            每个节点的最大邻居数，影响内存和精度。
        ef_construction : int, default 200
            构建时的搜索范围，越大精度越高但构建越慢。
        ef_search : int, default 50
            查询时的搜索范围，越大精度越高但查询越慢。
        num_threads : int, default -1 (all cores)
            构建时使用的线程数。带 filter 查询时自动降为 1。
    """

    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        name: str = "hnsw",
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        num_threads: int = -1,
    ) -> None:
        super().__init__(dim, metric, name)
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.num_threads = num_threads if num_threads > 0 else os.cpu_count() or 4

        self._index: Optional[hnswlib.Index] = None
        self._data: Optional[np.ndarray] = None
        self._labels: Optional[np.ndarray] = None
        self._num_attrs: Optional[np.ndarray] = None
        self._build_time_sec = 0.0

    def build(
        self,
        data: np.ndarray,
        labels: Optional[np.ndarray] = None,
        num_attrs: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> None:
        """
        构建 HNSW 索引。
        kwargs 中可覆盖 M, ef_construction, num_threads。
        """
        M = kwargs.get("M", self.M)
        ef_construction = kwargs.get("ef_construction", self.ef_construction)
        num_threads = kwargs.get("num_threads", self.num_threads)

        data = np.asarray(data, dtype=np.float32)
        if data.ndim != 2 or data.shape[1] != self.dim:
            raise ValueError(f"data shape mismatch: expected (_, {self.dim}), got {data.shape}")

        n = data.shape[0]
        self.num_elements = n
        self._data = data
        self._labels = np.asarray(labels) if labels is not None else None
        self._num_attrs = np.asarray(num_attrs) if num_attrs is not None else None

        # hnswlib 的 metric 映射: l2, ip, cosine
        space = self.metric
        if space not in ("l2", "ip", "cosine"):
            raise ValueError(f"Unsupported metric for hnswlib: {space}")

        index = hnswlib.Index(space=space, dim=self.dim)
        index.init_index(max_elements=n, ef_construction=ef_construction, M=M)
        index.set_ef(self.ef_search)
        index.set_num_threads(num_threads)

        t0 = time.perf_counter()
        index.add_items(data)
        self._build_time_sec = time.perf_counter() - t0

        self._index = index
        self.is_built = True

    def query(
        self,
        q: np.ndarray,
        k: int = 10,
        filter_fn: Optional[Callable[[int], bool]] = None,
        **kwargs: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        查询最近邻。

        kwargs 中可覆盖 ef_search（本次查询的搜索范围）。
        带 filter_fn 时，hnswlib 的 Python 绑定在多线程下较慢，
        因此自动设置 num_threads=1。
        """
        if not self.is_built or self._index is None:
            raise RuntimeError("Index not built yet. Call build() first.")

        ef_search = kwargs.get("ef_search", self.ef_search)
        self._index.set_ef(ef_search)

        q = np.asarray(q, dtype=np.float32)
        single_query = q.ndim == 1
        if single_query:
            q = q.reshape(1, -1)

        if filter_fn is not None:
            # hnswlib 的 filter 参数接受 callable(id) -> bool
            # Python 层 filter 查询在多线程下性能差，强制单线程
            labels, distances = self._index.knn_query(q, k=k, filter=filter_fn, num_threads=1)
        else:
            labels, distances = self._index.knn_query(q, k=k)

        # 确保输出为 numpy 数组
        labels = np.asarray(labels, dtype=int)
        distances = np.asarray(distances, dtype=np.float32)

        if single_query:
            return labels[0], distances[0]
        return labels, distances

    def save(self, path: str) -> None:
        if self._index is None:
            raise RuntimeError("Index not built yet.")
        # hnswlib 自带序列化
        self._index.save_index(path)
        # 额外保存元数据（labels / num_attrs / 参数）
        meta_path = path + ".meta.npz"
        np.savez(
            meta_path,
            dim=self.dim,
            metric=self.metric,
            name=self.name,
            M=self.M,
            ef_construction=self.ef_construction,
            ef_search=self.ef_search,
            num_threads=self.num_threads,
            labels=self._labels,
            num_attrs=self._num_attrs,
        )

    def load(self, path: str) -> None:
        meta_path = path + ".meta.npz"
        meta = np.load(meta_path, allow_pickle=True)
        self.dim = int(meta["dim"])
        self.metric = str(meta["metric"])
        self.name = str(meta["name"])
        self.M = int(meta["M"])
        self.ef_construction = int(meta["ef_construction"])
        self.ef_search = int(meta["ef_search"])
        self.num_threads = int(meta["num_threads"])
        if "labels" in meta and meta["labels"] is not None:
            self._labels = meta["labels"]
        if "num_attrs" in meta and meta["num_attrs"] is not None:
            self._num_attrs = meta["num_attrs"]

        index = hnswlib.Index(space=self.metric, dim=self.dim)
        index.load_index(path)
        self._index = index
        self.num_elements = index.get_current_count()
        self.is_built = True

    def get_stats(self) -> Dict[str, Any]:
        stats = super().get_stats()
        stats["M"] = self.M
        stats["ef_construction"] = self.ef_construction
        stats["ef_search"] = self.ef_search
        stats["build_time_sec"] = self._build_time_sec
        stats["num_threads"] = self.num_threads
        # hnswlib 没有直接暴露索引大小，可通过元素数估算
        # 每个元素约 M*4*2 bytes（双向边）+ 向量 dim*4 bytes
        if self.num_elements > 0:
            est_graph_bytes = self.num_elements * self.M * 4 * 2
            est_data_bytes = self.num_elements * self.dim * 4
            stats["index_size_mb"] = (est_graph_bytes + est_data_bytes) / (1024 * 1024)
        return stats
