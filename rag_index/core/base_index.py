"""
统一向量索引抽象接口。
所有索引算法（HNSW、SIEVE、β-WST、BruteForce 等）均实现此接口，
以便 benchmark 层和 app 层以统一方式调用。
"""

from abc import ABC, abstractmethod
from typing import Optional, Callable, List, Tuple, Dict, Any
import numpy as np


class BaseIndex(ABC):
    """向量索引基类。"""

    def __init__(self, dim: int, metric: str = "l2", name: str = "base") -> None:
        """
        Parameters
        ----------
        dim : int
            向量维度。
        metric : str
            距离度量，"l2" 或 "ip"（内积）或 "cosine"。
        name : str
            索引名称，用于实验标识。
        """
        self.dim = dim
        self.metric = metric
        self.name = name
        self.is_built = False
        self.num_elements = 0

    @abstractmethod
    def build(
        self,
        data: np.ndarray,
        labels: Optional[np.ndarray] = None,
        num_attrs: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> None:
        """
        构建索引。

        Parameters
        ----------
        data : np.ndarray, shape (n, dim)
            向量数据。
        labels : np.ndarray, shape (n,), optional
            离散标签（用于标签过滤检索）。
        num_attrs : np.ndarray, shape (n,), optional
            数值属性（用于范围过滤检索，如时间戳、价格）。
        kwargs :
            算法特定参数（如 M, ef_construction 等）。
        """
        ...

    @abstractmethod
    def query(
        self,
        q: np.ndarray,
        k: int = 10,
        filter_fn: Optional[Callable[[int], bool]] = None,
        **kwargs: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        查询最近邻。

        Parameters
        ----------
        q : np.ndarray, shape (dim,) or (m, dim)
            查询向量。支持单条或批量查询。
        k : int
            返回最近邻数量。
        filter_fn : callable, optional
            过滤函数 `filter_fn(idx) -> bool`，仅返回满足条件的邻居。
        kwargs :
            算法特定查询参数（如 ef_search）。

        Returns
        -------
        indices : np.ndarray, shape (m, k)
            邻居在原始数据中的索引。
        distances : np.ndarray, shape (m, k)
            对应的距离。
        """
        ...

    @abstractmethod
    def save(self, path: str) -> None:
        """保存索引到文件。"""
        ...

    @abstractmethod
    def load(self, path: str) -> None:
        """从文件加载索引。"""
        ...

    def get_stats(self) -> Dict[str, Any]:
        """
        返回索引统计信息。

        Returns
        -------
        dict
            至少包含 "name", "dim", "metric", "num_elements", "is_built"。
            子类可扩展更多字段（如 index_size_mb, build_time_sec 等）。
        """
        return {
            "name": self.name,
            "dim": self.dim,
            "metric": self.metric,
            "num_elements": self.num_elements,
            "is_built": self.is_built,
        }
