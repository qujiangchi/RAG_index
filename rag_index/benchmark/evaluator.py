"""
统一评测器。
提供 Recall@k、QPS、BuildTime、Peak Memory 等标准化指标计算。
"""

import time
import tracemalloc
import numpy as np
from typing import Optional, Dict, List, Any, Callable, Tuple
from dataclasses import dataclass, field, asdict

from rag_index.core.base_index import BaseIndex
from rag_index.benchmark.datasets import VectorDataset


@dataclass
class EvaluationResult:
    """单次评测结果。"""
    algorithm: str
    dataset: str
    k: int
    build_time_sec: float = 0.0
    index_size_mb: float = 0.0
    peak_memory_mb: float = 0.0
    query_time_sec: float = 0.0
    qps: float = 0.0
    recall: float = 0.0
    selectivity: Optional[float] = None
    filter_type: Optional[str] = None
    extra_params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class Evaluator:
    """
    评测器。

    使用流程:
        evaluator = Evaluator(dataset, k=10)
        result = evaluator.evaluate(index, filter_fns=...)
    """

    def __init__(
        self,
        dataset: VectorDataset,
        k: int = 10,
        ground_truth_k: Optional[int] = None,
    ) -> None:
        """
        Parameters
        ----------
        dataset : VectorDataset
            包含 train/test/ground_truth 的数据集。
        k : int
            评测的 top-k。
        ground_truth_k : int, optional
            ground truth 的截断位置，默认等于 k。
        """
        self.dataset = dataset
        self.k = k
        self.ground_truth_k = ground_truth_k or k
        if dataset.ground_truth is None:
            raise ValueError("Dataset has no ground_truth. Run compute_ground_truth() first.")
        if dataset.ground_truth.shape[1] < self.ground_truth_k:
            raise ValueError(
                f"Ground truth has only {dataset.ground_truth.shape[1]} neighbors, "
                f"but ground_truth_k={self.ground_truth_k} requested."
            )
        self._gt = dataset.ground_truth[:, : self.ground_truth_k]

    def evaluate(
        self,
        index: BaseIndex,
        filter_fns: Optional[List[Callable[[int], bool]]] = None,
        warmup: int = 3,
        min_query_time_sec: float = 1.0,
        extra_params: Optional[Dict[str, Any]] = None,
        query_kwargs: Optional[Dict[str, Any]] = None,
    ) -> EvaluationResult:
        """
        对给定索引进行全面评测。

        Parameters
        ----------
        index : BaseIndex
            已构建好的索引。
        filter_fns : list[callable], optional
            每条查询的过滤函数。若为 None，则做无过滤评测。
        warmup : int
            正式计时前的预热查询次数。
        min_query_time_sec : float
            最小总查询时间，如果时间不足会循环多次取平均。
        extra_params : dict
            额外记录的参数（如 ef_search, M 等）。

        Returns
        -------
        EvaluationResult
        """
        if not index.is_built:
            raise RuntimeError("Index must be built before evaluation.")

        queries = self.dataset.test
        nq = queries.shape[0]
        stats = index.get_stats()
        build_time_sec = stats.get("build_time_sec", 0.0)
        index_size_mb = stats.get("index_size_mb", 0.0)

        qk = query_kwargs or {}
        # ---------- 预热 ----------
        for _ in range(warmup):
            if filter_fns is not None:
                index.query(queries[: min(10, nq)], k=self.k, filter_fn=filter_fns[0], **qk)
            else:
                index.query(queries[: min(10, nq)], k=self.k, **qk)

        # ---------- 查询计时 + 结果收集 ----------
        tracemalloc.start()
        start_mem = tracemalloc.get_traced_memory()[1]

        all_indices = []
        total_time = 0.0
        runs = 0
        # 至少查询一次，且总时间 >= min_query_time_sec
        while True:
            t0 = time.perf_counter()
            if filter_fns is not None:
                # 批量查询不支持逐条不同 filter_fn，因此逐条查询
                for i in range(nq):
                    inds, _ = index.query(queries[i], k=self.k, filter_fn=filter_fns[i], **qk)
                    all_indices.append(inds)
            else:
                inds, _ = index.query(queries, k=self.k, **qk)
                all_indices.append(inds)
            t1 = time.perf_counter()
            total_time += (t1 - t0)
            runs += 1
            if total_time >= min_query_time_sec:
                break

        end_mem = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        peak_memory_mb = (end_mem - start_mem) / (1024 * 1024)

        # 合并结果
        if filter_fns is not None:
            pred = np.vstack(all_indices[-nq:])  # 只取最后一次完整运行的结果
        else:
            pred = all_indices[-1]

        # ---------- 计算 Recall ----------
        recall = self._compute_recall(pred)

        # 实际执行的查询次数
        actual_queries = nq * runs if filter_fns is not None else nq * runs
        qps = actual_queries / total_time
        query_time_sec = total_time / runs  # 单次完整查询集的时间

        # 估算总体内存 = 索引大小 + 查询峰值（粗略）
        peak_memory_mb = max(peak_memory_mb, index_size_mb)

        result = EvaluationResult(
            algorithm=index.name,
            dataset=self.dataset.name,
            k=self.k,
            build_time_sec=build_time_sec,
            index_size_mb=index_size_mb,
            peak_memory_mb=peak_memory_mb,
            query_time_sec=query_time_sec,
            qps=qps,
            recall=recall,
            extra_params=extra_params or {},
        )
        return result

    def _compute_recall(self, pred: np.ndarray) -> float:
        """计算平均 Recall@k。"""
        nq = pred.shape[0]
        recalls = []
        for i in range(nq):
            gt_set = set(self._gt[i]) - {-1}
            if len(gt_set) == 0:
                continue
            pred_set = set(pred[i]) - {-1}
            recalls.append(len(gt_set & pred_set) / len(gt_set))
        return float(np.mean(recalls)) if recalls else 0.0


def run_sweep(
    index_cls,
    dataset: VectorDataset,
    param_grid: List[Dict[str, Any]],
    k: int = 10,
    filter_fns: Optional[List[Callable[[int], bool]]] = None,
    query_kwargs: Optional[Dict[str, Any]] = None,
    **eval_kwargs: Any,
) -> List[EvaluationResult]:
    """
    对同一索引类进行参数扫描评测。

    Parameters
    ----------
    index_cls : type
        BaseIndex 子类。
    dataset : VectorDataset
    param_grid : list[dict]
        每次实验的参数组合，例如:
        [{"M": 8, "ef_search": 10}, {"M": 8, "ef_search": 50}, ...]
    k : int
    filter_fns : list[callable], optional
    eval_kwargs :
        传给 Evaluator.evaluate 的额外参数。

    Returns
    -------
    list[EvaluationResult]
    """
    evaluator = Evaluator(dataset, k=k)
    results = []
    for params in param_grid:
        print(f"[run_sweep] Building {index_cls.__name__} with params: {params}")
        idx = index_cls(dim=dataset.dim, metric=dataset.metric, **{k: v for k, v in params.items() if k not in ("ef_search",)})
        build_kwargs = {k: v for k, v in params.items() if k in ("M", "ef_construction")}
        idx.build(dataset.train, labels=dataset.train_labels, num_attrs=dataset.train_num_attrs, **build_kwargs)

        result = evaluator.evaluate(idx, filter_fns=filter_fns, extra_params=params, query_kwargs=query_kwargs, **eval_kwargs)
        results.append(result)
    return results
