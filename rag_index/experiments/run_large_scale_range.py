"""
大规模 Range 过滤实验快速脚本。
只运行 HNSW 和 WST，跳过 BruteForce 和 Post-filter 以节省时间。
"""

import os
import sys
import json
import time
import numpy as np
from typing import List

from rag_index.core import HNSWIndex, WSTIndex
from rag_index.benchmark import generate_synthetic_dataset, compute_ground_truth, generate_filtered_queries, Evaluator, EvaluationResult


def run_range_experiment(selectivity: float) -> List[EvaluationResult]:
    print(f"\n[Range Experiment] selectivity={selectivity}", flush=True)
    n_train = 100000
    n_test = 100
    dim = 64
    metric = "l2"
    k = 10

    ds = generate_synthetic_dataset(
        name=f"large_range_sel{selectivity}",
        n_train=n_train,
        n_test=n_test,
        dim=dim,
        metric=metric,
        n_labels=20,
        num_attr_range=(0.0, 10000.0),
        seed=42,
    )
    ds = compute_ground_truth(ds, k=k, filter_type="range", selectivity=selectivity, seed=42)
    queries, filter_fns = generate_filtered_queries(ds, filter_type="range", selectivity=selectivity, seed=42)
    ds.test = queries[:n_test]
    ds.ground_truth = ds.ground_truth[:n_test]
    filter_fns = filter_fns[:n_test]

    results = []
    ev = Evaluator(ds, k=k)

    # HNSW
    print("[Run] HNSW", flush=True)
    for ef in [20, 50, 100]:
        idx = HNSWIndex(dim=dim, metric=metric, M=16, ef_construction=200, ef_search=ef)
        idx.build(ds.train, num_attrs=ds.train_num_attrs)
        results.append(ev.evaluate(idx, filter_fns=filter_fns, min_query_time_sec=1.0, extra_params={"ef_search": ef}))

    # WST
    print("[Run] WST", flush=True)
    idx = WSTIndex(dim=dim, metric=metric, M=16, ef_construction=200, ef_search=50)
    idx.build(ds.train, num_attrs=ds.train_num_attrs, beta=2, min_leaf_size=max(200, n_train // 100))
    matched = [float(ds.train_num_attrs[i]) for i in range(min(200, n_train)) if filter_fns[0](i)]
    low, high = float(min(matched)), float(max(matched)) if matched else (0.0, 10000.0)
    qk = {"range_filter": (low, high), "strategy": "tree_search"}
    results.append(ev.evaluate(idx, filter_fns=filter_fns, min_query_time_sec=1.0, query_kwargs=qk))

    return results


def main():
    output_base = "results/large_scale"
    os.makedirs(output_base, exist_ok=True)

    for sel in [0.05, 0.20, 0.50]:
        results = run_range_experiment(sel)
        path = os.path.join(output_base, f"range_sel{sel}.json")
        with open(path, "w") as f:
            json.dump([r.to_dict() for r in results], f, indent=2, ensure_ascii=False)
        print(f"[Saved] {path}", flush=True)

    print("\nAll range experiments completed!", flush=True)


if __name__ == "__main__":
    main()
