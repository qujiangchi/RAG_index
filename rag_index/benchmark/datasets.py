"""
数据集管理模块。
支持合成数据生成（带标签与数值属性），以及 ann-benchmarks 风格的数据集适配。
"""

import os
import json
import numpy as np
from typing import Optional, Tuple, Dict, List, Callable
from dataclasses import dataclass


@dataclass
class VectorDataset:
    """
    统一数据集结构。

    Attributes
    ----------
    name : str
        数据集名称。
    train : np.ndarray, shape (n_train, dim)
        训练/索引向量。
    test : np.ndarray, shape (n_test, dim)
        测试/查询向量。
    dim : int
        向量维度。
    metric : str
        距离度量（"l2", "ip", "cosine"）。
    train_labels : np.ndarray, optional
        训练数据的离散标签。
    test_labels : np.ndarray, optional
        测试数据的离散标签（通常不用，过滤查询自行构造）。
    train_num_attrs : np.ndarray, optional
        训练数据的数值属性（如时间戳、价格）。
    test_num_attrs : np.ndarray, optional
        测试数据的数值属性。
    ground_truth : np.ndarray, optional
        预计算的 ground truth（ brute force top-k 索引）。
    """
    name: str
    train: np.ndarray
    test: np.ndarray
    dim: int
    metric: str
    train_labels: Optional[np.ndarray] = None
    test_labels: Optional[np.ndarray] = None
    train_num_attrs: Optional[np.ndarray] = None
    test_num_attrs: Optional[np.ndarray] = None
    ground_truth: Optional[np.ndarray] = None

    def save(self, directory: str) -> None:
        """保存数据集到目录。"""
        os.makedirs(directory, exist_ok=True)
        np.save(os.path.join(directory, "train.npy"), self.train)
        np.save(os.path.join(directory, "test.npy"), self.test)
        meta = {
            "name": self.name,
            "dim": self.dim,
            "metric": self.metric,
            "n_train": self.train.shape[0],
            "n_test": self.test.shape[0],
        }
        if self.train_labels is not None:
            np.save(os.path.join(directory, "train_labels.npy"), self.train_labels)
            meta["has_train_labels"] = True
        if self.test_labels is not None:
            np.save(os.path.join(directory, "test_labels.npy"), self.test_labels)
            meta["has_test_labels"] = True
        if self.train_num_attrs is not None:
            np.save(os.path.join(directory, "train_num_attrs.npy"), self.train_num_attrs)
            meta["has_train_num_attrs"] = True
        if self.test_num_attrs is not None:
            np.save(os.path.join(directory, "test_num_attrs.npy"), self.test_num_attrs)
            meta["has_test_num_attrs"] = True
        if self.ground_truth is not None:
            np.save(os.path.join(directory, "ground_truth.npy"), self.ground_truth)
            meta["has_ground_truth"] = True
        with open(os.path.join(directory, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, directory: str) -> "VectorDataset":
        """从目录加载数据集。"""
        with open(os.path.join(directory, "meta.json"), "r") as f:
            meta = json.load(f)
        train = np.load(os.path.join(directory, "train.npy"))
        test = np.load(os.path.join(directory, "test.npy"))
        train_labels = np.load(os.path.join(directory, "train_labels.npy")) if meta.get("has_train_labels") else None
        test_labels = np.load(os.path.join(directory, "test_labels.npy")) if meta.get("has_test_labels") else None
        train_num_attrs = np.load(os.path.join(directory, "train_num_attrs.npy")) if meta.get("has_train_num_attrs") else None
        test_num_attrs = np.load(os.path.join(directory, "test_num_attrs.npy")) if meta.get("has_test_num_attrs") else None
        ground_truth = np.load(os.path.join(directory, "ground_truth.npy")) if meta.get("has_ground_truth") else None
        return cls(
            name=meta["name"],
            train=train,
            test=test,
            dim=meta["dim"],
            metric=meta["metric"],
            train_labels=train_labels,
            test_labels=test_labels,
            train_num_attrs=train_num_attrs,
            test_num_attrs=test_num_attrs,
            ground_truth=ground_truth,
        )


def generate_synthetic_dataset(
    name: str = "synthetic",
    n_train: int = 10000,
    n_test: int = 1000,
    dim: int = 64,
    metric: str = "l2",
    n_labels: int = 10,
    num_attr_range: Tuple[float, float] = (0.0, 100.0),
    seed: int = 42,
) -> VectorDataset:
    """
    生成带标签和数值属性的合成向量数据集。

    向量从标准正态分布采样，可选归一化（cosine/ip 时自动 L2 归一化）。
    标签均匀分布在 [0, n_labels)。
    数值属性均匀分布在 num_attr_range 区间。
    """
    rng = np.random.default_rng(seed)
    train = rng.standard_normal(size=(n_train, dim), dtype=np.float32)
    test = rng.standard_normal(size=(n_test, dim), dtype=np.float32)

    if metric in ("cosine", "ip"):
        # L2 归一化：cosine 用归一化后向量，ip 也常用归一化
        train = train / (np.linalg.norm(train, axis=1, keepdims=True) + 1e-10)
        test = test / (np.linalg.norm(test, axis=1, keepdims=True) + 1e-10)

    train_labels = rng.integers(0, n_labels, size=n_train)
    train_num_attrs = rng.uniform(num_attr_range[0], num_attr_range[1], size=n_train).astype(np.float32)
    test_num_attrs = rng.uniform(num_attr_range[0], num_attr_range[1], size=n_test).astype(np.float32)

    return VectorDataset(
        name=name,
        train=train,
        test=test,
        dim=dim,
        metric=metric,
        train_labels=train_labels,
        test_labels=None,
        train_num_attrs=train_num_attrs,
        test_num_attrs=test_num_attrs,
    )


def generate_filtered_queries(
    dataset: VectorDataset,
    filter_type: str = "label",  # "label" or "range"
    selectivity: float = 0.1,
    n_queries: Optional[int] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, List[Callable[[int], bool]]]:
    """
    为给定数据集生成过滤查询。

    Parameters
    ----------
    dataset : VectorDataset
    filter_type : str
        "label" -> 离散标签等值过滤；"range" -> 数值属性范围过滤。
    selectivity : float
        目标选择度（满足条件的训练数据比例）。
    n_queries : int, optional
        查询数量，默认使用 dataset.test 的全部。
    seed : int

    Returns
    -------
    queries : np.ndarray
        查询向量子集。
    filter_fns : list[callable]
        每个查询对应的过滤函数列表。
    """
    rng = np.random.default_rng(seed)
    n_queries = n_queries or dataset.test.shape[0]
    queries = dataset.test[:n_queries]

    filter_fns = []
    if filter_type == "label":
        if dataset.train_labels is None:
            raise ValueError("Dataset has no train_labels for label filter generation.")
        # 选择能使选择度接近目标的标签
        label_counts = np.bincount(dataset.train_labels, minlength=dataset.train_labels.max() + 1)
        total = len(dataset.train_labels)
        # 找到最接近目标选择度的标签
        best_label = None
        best_diff = float("inf")
        for lbl, cnt in enumerate(label_counts):
            diff = abs(cnt / total - selectivity)
            if diff < best_diff:
                best_diff = diff
                best_label = lbl
        # 如果找不到，用随机标签组合（简化：单标签）
        for _ in range(n_queries):
            filter_fns.append(lambda i, lbl=best_label, labels=dataset.train_labels: labels[i] == lbl)
    elif filter_type == "range":
        if dataset.train_num_attrs is None:
            raise ValueError("Dataset has no train_num_attrs for range filter generation.")
        attrs = dataset.train_num_attrs
        sorted_attrs = np.sort(attrs)
        # 目标范围长度
        target_len = max(1, int(selectivity * len(attrs)))
        for _ in range(n_queries):
            # 随机选一个起点，使范围内约 target_len 个元素
            start_idx = rng.integers(0, len(attrs) - target_len)
            low = float(sorted_attrs[start_idx])
            high = float(sorted_attrs[min(start_idx + target_len, len(attrs) - 1)])
            # 保证 low <= high
            if low > high:
                low, high = high, low
            filter_fns.append(lambda i, lo=low, hi=high, a=attrs: lo <= a[i] <= hi)
    else:
        raise ValueError(f"Unknown filter_type: {filter_type}")

    return queries, filter_fns


def compute_ground_truth(
    dataset: VectorDataset,
    k: int = 100,
    filter_type: Optional[str] = None,
    selectivity: Optional[float] = None,
    seed: int = 42,
    num_threads: int = 1,
) -> VectorDataset:
    """
    使用 BruteForceIndex 计算 ground truth，并写入 dataset.ground_truth。
    如果指定 filter_type 和 selectivity，则对每条查询使用对应过滤函数计算过滤后的 top-k。
    """
    from rag_index.core import BruteForceIndex

    bf = BruteForceIndex(dim=dataset.dim, metric=dataset.metric)
    bf.build(dataset.train, labels=dataset.train_labels, num_attrs=dataset.train_num_attrs)

    if filter_type is not None and selectivity is not None:
        queries, filter_fns = generate_filtered_queries(
            dataset, filter_type=filter_type, selectivity=selectivity, seed=seed
        )
        gt = np.full((queries.shape[0], k), -1, dtype=int)
        for i, (q, fn) in enumerate(zip(queries, filter_fns)):
            inds, _ = bf.query(q, k=k, filter_fn=fn)
            gt[i, : len(inds)] = inds
    else:
        queries = dataset.test
        gt = np.full((queries.shape[0], k), -1, dtype=int)
        inds, _ = bf.query(queries, k=k)
        gt = inds

    dataset.ground_truth = gt
    return dataset
