"""
向量索引选型的 MDP 环境（简化版）。
不依赖 gymnasium，使用自定义 Env 接口。
"""

import time
import numpy as np
from typing import Tuple, Dict, Any, Optional

from rag_index.core import HNSWIndex, SieveCollection, WSTIndex
from rag_index.benchmark.datasets import VectorDataset
from rag_index.advisor.workload_parser import WorkloadProfile


class IndexSelectionEnv:
    """
    索引选型环境。

    状态 (dim=6):
        [0] log10(data_size)
        [1] dim_norm (dim / 1024)
        [2] avg_selectivity
        [3] budget_ratio
        [4] filter_is_label (0 or 1)
        [5] filter_is_range (0 or 1)

    动作 (离散 0~7):
        0: HNSW M=8  ef=50
        1: HNSW M=16 ef=50
        2: HNSW M=16 ef=100
        3: HNSW M=32 ef=100
        4: SIEVE M=8  ef=50
        5: SIEVE M=16 ef=50
        6: WST  M=8  ef=50
        7: WST  M=16 ef=50
    """

    ACTION_SPACE = [
        {"index": "HNSW", "M": 8, "ef_search": 50},
        {"index": "HNSW", "M": 16, "ef_search": 50},
        {"index": "HNSW", "M": 16, "ef_search": 100},
        {"index": "HNSW", "M": 32, "ef_search": 100},
        {"index": "SIEVE", "M": 8, "ef_search": 50},
        {"index": "SIEVE", "M": 16, "ef_search": 50},
        {"index": "WST", "M": 8, "ef_search": 50},
        {"index": "WST", "M": 16, "ef_search": 50},
    ]

    def __init__(
        self,
        dataset: VectorDataset,
        workload: WorkloadProfile,
        budget_mb: float = 100.0,
        sample_n: int = 1000,
        sample_q: int = 50,
        k: int = 10,
    ) -> None:
        self.dataset = dataset
        self.workload = workload
        self.budget_mb = budget_mb
        self.sample_n = sample_n
        self.sample_q = sample_q
        self.k = k
        self.rng = np.random.default_rng(42)

        # 预采样数据用于快速评测
        n = min(sample_n, dataset.train.shape[0])
        self.indices = np.arange(n)
        self.sample_data = dataset.train[:n]
        self.sample_labels = dataset.train_labels[:n] if dataset.train_labels is not None else None
        self.sample_attrs = dataset.train_num_attrs[:n] if dataset.train_num_attrs is not None else None
        self.sample_queries = dataset.test[:sample_q]

        # 预计算 brute force ground truth
        from rag_index.core import BruteForceIndex
        bf = BruteForceIndex(dim=dataset.dim, metric=dataset.metric)
        bf.build(self.sample_data)
        self.gt, _ = bf.query(self.sample_queries, k=k)

        self.state_dim = 6
        self.n_actions = len(self.ACTION_SPACE)
        self.current_state = self._get_state()
        self.last_metrics: Optional[Dict[str, float]] = None

    def _get_state(self) -> np.ndarray:
        n = self.sample_data.shape[0]
        dim = self.dataset.dim
        sel = self.workload.avg_selectivity
        data_size_mb = n * dim * 4 / (1024 * 1024)
        budget_ratio = self.budget_mb / max(data_size_mb, 1.0)

        is_label = 1.0 if self.workload.filter_types.get("label_eq", 0) > 0 or self.workload.filter_types.get("label", 0) > 0 else 0.0
        is_range = 1.0 if self.workload.filter_types.get("range", 0) > 0 else 0.0

        state = np.array([
            np.log10(max(n, 10)),
            dim / 1024.0,
            sel,
            min(budget_ratio, 10.0),
            is_label,
            is_range,
        ], dtype=np.float32)
        return state

    def reset(self) -> np.ndarray:
        self.current_state = self._get_state()
        return self.current_state.copy()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        执行动作，构建对应索引并评测，返回 (next_state, reward, done, info)。
        """
        if action < 0 or action >= self.n_actions:
            raise ValueError(f"Invalid action: {action}")

        cfg = self.ACTION_SPACE[action]
        t0 = time.perf_counter()
        recall, latency_ms, size_mb = self._evaluate_config(cfg)
        eval_time = time.perf_counter() - t0

        # 奖励设计
        reward = recall * 10.0 - latency_ms / 50.0 - size_mb / self.budget_mb
        # 如果超出预算，惩罚
        if size_mb > self.budget_mb:
            reward -= 5.0

        self.last_metrics = {
            "recall": recall,
            "latency_ms": latency_ms,
            "size_mb": size_mb,
            "eval_time_sec": eval_time,
            "config": cfg,
        }

        # 单步 episode（简化）
        done = True
        return self.current_state.copy(), reward, done, self.last_metrics

    def _evaluate_config(self, cfg: Dict[str, Any]) -> Tuple[float, float, float]:
        index_type = cfg["index"]
        M = cfg["M"]
        ef = cfg["ef_search"]
        metric = self.dataset.metric
        dim = self.dataset.dim

        try:
            if index_type == "HNSW":
                idx = HNSWIndex(dim=dim, metric=metric, M=M, ef_construction=max(50, M * 5), ef_search=ef, num_threads=1)
                idx.build(self.sample_data)
                t0 = time.perf_counter()
                pred, _ = idx.query(self.sample_queries, k=self.k)
                latency_ms = (time.perf_counter() - t0) / self.sample_q * 1000.0
            elif index_type == "SIEVE":
                if self.sample_labels is None:
                    return 0.0, 9999.0, 9999.0
                # 构造简单 workload_predicates
                unique_labels = np.unique(self.sample_labels)[:5]
                wp = [int(l) for l in unique_labels for _ in range(10)]
                idx = SieveCollection(dim=dim, metric=metric, M=M, ef_construction=max(50, M * 5), ef_search=ef, num_threads=1)
                idx.build(self.sample_data, labels=self.sample_labels, workload_predicates=wp, budget_mb=self.budget_mb, target_recall=0.90, min_predicate_freq=2)
                t0 = time.perf_counter()
                pred, _ = idx.query(self.sample_queries, k=self.k, filter_label=int(unique_labels[0]))
                latency_ms = (time.perf_counter() - t0) / self.sample_q * 1000.0
            elif index_type == "WST":
                if self.sample_attrs is None:
                    return 0.0, 9999.0, 9999.0
                idx = WSTIndex(dim=dim, metric=metric, M=M, ef_construction=max(50, M * 5), ef_search=ef, num_threads=1)
                idx.build(self.sample_data, num_attrs=self.sample_attrs, beta=2, min_leaf_size=max(50, self.sample_n // 20))
                # 使用中位数范围查询
                low, high = float(np.percentile(self.sample_attrs, 25)), float(np.percentile(self.sample_attrs, 75))
                t0 = time.perf_counter()
                pred, _ = idx.query(self.sample_queries, k=self.k, range_filter=(low, high))
                latency_ms = (time.perf_counter() - t0) / self.sample_q * 1000.0
            else:
                return 0.0, 9999.0, 9999.0
        except Exception as e:
            print(f"[_evaluate_config] Error with {cfg}: {e}")
            return 0.0, 9999.0, 9999.0

        # 计算 recall
        recalls = []
        for i in range(self.sample_q):
            gt_set = set(self.gt[i]) - {-1}
            if len(gt_set) == 0:
                continue
            pred_set = set(pred[i]) - {-1}
            recalls.append(len(gt_set & pred_set) / len(gt_set))
        recall = float(np.mean(recalls)) if recalls else 0.0
        size_mb = idx.get_stats().get("index_size_mb", 0.0)
        return recall, latency_ms, size_mb
