"""
命令行实验脚本：批量运行对比实验并保存结果。

用法示例:
    python -m rag_index.experiments.run_sweep --dataset synthetic --n_train 10000 --n_test 500 --dim 64 --metric l2 --k 10 --output results/synthetic.json
"""

import argparse
import json
import os
import time
from typing import List, Dict, Any

import numpy as np

from rag_index.core import HNSWIndex, BruteForceIndex, PreFilterHNSW, PostFilterHNSW, SieveCollection, WSTIndex
from rag_index.benchmark import generate_synthetic_dataset, compute_ground_truth, generate_filtered_queries, Evaluator, EvaluationResult


def run_experiment(
    dataset_name: str,
    n_train: int,
    n_test: int,
    dim: int,
    metric: str,
    k: int,
    filter_type: str,
    selectivity: float,
    algorithms: List[str],
    output_path: str,
) -> List[Dict[str, Any]]:
    print(f"[Experiment] Dataset: {dataset_name}, n_train={n_train}, dim={dim}, metric={metric}")
    print(f"[Experiment] Filter: {filter_type}, selectivity={selectivity}, k={k}")

    # 生成数据集
    ds = generate_synthetic_dataset(
        name=dataset_name,
        n_train=n_train,
        n_test=n_test,
        dim=dim,
        metric=metric,
        n_labels=10,
        num_attr_range=(0.0, 1000.0),
        seed=42,
    )

    # 计算 ground truth（带过滤）
    ds = compute_ground_truth(ds, k=k, filter_type=filter_type, selectivity=selectivity, seed=42)

    # 生成过滤查询
    queries, filter_fns = generate_filtered_queries(ds, filter_type=filter_type, selectivity=selectivity, seed=42)
    ds.test = queries

    results: List[EvaluationResult] = []

    if "bruteforce" in algorithms:
        print("[Run] BruteForce")
        bf = BruteForceIndex(dim=dim, metric=metric)
        bf.build(ds.train, labels=ds.train_labels, num_attrs=ds.train_num_attrs)
        ev = Evaluator(ds, k=k)
        results.append(ev.evaluate(bf, filter_fns=filter_fns, min_query_time_sec=1.0))

    if "hnsw" in algorithms:
        print("[Run] HNSW")
        for ef in [10, 30, 50, 80]:
            hnsw = HNSWIndex(dim=dim, metric=metric, M=16, ef_construction=100, ef_search=ef)
            hnsw.build(ds.train, labels=ds.train_labels, num_attrs=ds.train_num_attrs)
            ev = Evaluator(ds, k=k)
            results.append(ev.evaluate(hnsw, filter_fns=filter_fns, min_query_time_sec=1.0, extra_params={"ef_search": ef}))

    if "prefilter" in algorithms:
        print("[Run] Pre-filter HNSW")
        pre = PreFilterHNSW(dim=dim, metric=metric, M=16, ef_construction=100, ef_search=50)
        pre.build(ds.train, labels=ds.train_labels, num_attrs=ds.train_num_attrs)
        ev = Evaluator(ds, k=k)
        results.append(ev.evaluate(pre, filter_fns=filter_fns, min_query_time_sec=1.0))

    if "postfilter" in algorithms:
        print("[Run] Post-filter HNSW")
        for factor in [5, 10, 20]:
            post = PostFilterHNSW(dim=dim, metric=metric, M=16, ef_construction=100, ef_search=50, overfetch_factor=factor)
            post.build(ds.train, labels=ds.train_labels, num_attrs=ds.train_num_attrs)
            ev = Evaluator(ds, k=k)
            results.append(ev.evaluate(post, filter_fns=filter_fns, min_query_time_sec=1.0, extra_params={"overfetch_factor": factor}))

    if "sieve" in algorithms:
        print("[Run] SIEVE")
        # 构造 workload_predicates
        if filter_type == "label":
            freq = {}
            for fn in filter_fns[:100]:
                for v in range(10):
                    if fn(0) and ds.train_labels[0] == v:
                        freq[v] = freq.get(v, 0) + 1
                        break
            wp = []
            for v, c in freq.items():
                wp.extend([v] * c)
            if not wp:
                wp = [int(ds.train_labels[0])] * 10
        else:
            wp = [int(np.median(ds.train_labels))] * 10

        for budget in [50, 100]:
            sieve = SieveCollection(dim=dim, metric=metric, M=16, ef_construction=100, ef_search=50)
            sieve.build(ds.train, labels=ds.train_labels, workload_predicates=wp, budget_mb=budget, target_recall=0.90, min_predicate_freq=2)
            ev = Evaluator(ds, k=k)
            results.append(ev.evaluate(sieve, filter_fns=filter_fns, min_query_time_sec=1.0, extra_params={"budget_mb": budget}))

    if "wst" in algorithms:
        print("[Run] WST")
        wst = WSTIndex(dim=dim, metric=metric, M=16, ef_construction=100, ef_search=50)
        wst.build(ds.train, num_attrs=ds.train_num_attrs, beta=2, min_leaf_size=max(100, n_train // 50))
        ev = Evaluator(ds, k=k)
        # WST 需要 range_filter
        if filter_type == "range":
            low, high = None, None
            for fn in filter_fns:
                vals = [ds.train_num_attrs[i] for i in range(min(50, n_train)) if fn(i)]
                if vals:
                    low, high = float(min(vals)), float(max(vals))
                    break
            if low is not None:
                qk = {"range_filter": (low, high), "strategy": "tree_search"}
                results.append(ev.evaluate(wst, filter_fns=filter_fns, min_query_time_sec=1.0, query_kwargs=qk))

    # 保存结果
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump([r.to_dict() for r in results], f, indent=2, ensure_ascii=False)

    print(f"[Done] Results saved to {output_path}")
    return [r.to_dict() for r in results]


def main():
    parser = argparse.ArgumentParser(description="Run vector index benchmark experiments")
    parser.add_argument("--dataset", type=str, default="synthetic")
    parser.add_argument("--n_train", type=int, default=10000)
    parser.add_argument("--n_test", type=int, default=500)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--metric", type=str, default="l2")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--filter_type", type=str, default="label", choices=["label", "range"])
    parser.add_argument("--selectivity", type=float, default=0.2)
    parser.add_argument("--algorithms", type=str, default="bruteforce,hnsw,prefilter,postfilter,sieve,wst")
    parser.add_argument("--output", type=str, default="results/experiment.json")
    args = parser.parse_args()

    run_experiment(
        dataset_name=args.dataset,
        n_train=args.n_train,
        n_test=args.n_test,
        dim=args.dim,
        metric=args.metric,
        k=args.k,
        filter_type=args.filter_type,
        selectivity=args.selectivity,
        algorithms=args.algorithms.split(","),
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
