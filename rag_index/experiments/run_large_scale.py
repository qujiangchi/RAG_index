"""
大规模对比实验脚本（10万级数据）。
生成论文可用的完整实验数据与图表。

用法:
    python -m rag_index.experiments.run_large_scale
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from typing import List, Dict, Any

from rag_index.core import HNSWIndex, BruteForceIndex, PreFilterHNSW, PostFilterHNSW, SieveCollection, WSTIndex
from rag_index.benchmark import generate_synthetic_dataset, compute_ground_truth, generate_filtered_queries, Evaluator, EvaluationResult
from rag_index.benchmark.plotter import plot_qps_recall, plot_metrics_bar, plot_selectivity_sweep, results_to_dataframe


def run_single_experiment(
    n_train: int,
    n_test: int,
    dim: int,
    metric: str,
    k: int,
    filter_type: str,
    selectivity: float,
    algorithms: List[str],
    seed: int = 42,
) -> List[EvaluationResult]:
    """运行单组实验配置。"""
    print(f"\n{'='*60}", flush=True)
    print(f"[Config] n_train={n_train}, dim={dim}, filter={filter_type}, selectivity={selectivity}", flush=True)
    print(f"{'='*60}", flush=True)

    ds = generate_synthetic_dataset(
        name=f"large_{filter_type}_sel{selectivity}",
        n_train=n_train,
        n_test=n_test,
        dim=dim,
        metric=metric,
        n_labels=20,
        num_attr_range=(0.0, 10000.0),
        seed=seed,
    )

    # 计算带过滤的 ground truth（限制查询数以加速）
    gt_n_test = min(n_test, 200)
    ds_gt = ds
    ds_gt.test = ds.test[:gt_n_test]
    ds_gt = compute_ground_truth(ds_gt, k=k, filter_type=filter_type, selectivity=selectivity, seed=seed)
    queries, filter_fns = generate_filtered_queries(ds, filter_type=filter_type, selectivity=selectivity, seed=seed)
    ds.test = queries[:gt_n_test]
    ds.ground_truth = ds_gt.ground_truth
    filter_fns = filter_fns[:gt_n_test]

    results = []
    ev = Evaluator(ds, k=k)

    # BruteForce: 仅用于召回基准，只做少量查询
    if "bruteforce" in algorithms:
        print("[Run] BruteForce (ground truth baseline)", flush=True)
        bf = BruteForceIndex(dim=dim, metric=metric)
        bf.build(ds.train, labels=ds.train_labels, num_attrs=ds.train_num_attrs)
        results.append(ev.evaluate(bf, filter_fns=filter_fns, min_query_time_sec=0.5))

    # HNSW 参数扫描（精简参数）
    if "hnsw" in algorithms:
        print("[Run] HNSW parameter sweep", flush=True)
        for ef in [20, 50, 100]:
            idx = HNSWIndex(dim=dim, metric=metric, M=16, ef_construction=200, ef_search=ef)
            idx.build(ds.train, labels=ds.train_labels, num_attrs=ds.train_num_attrs)
            results.append(ev.evaluate(idx, filter_fns=filter_fns, min_query_time_sec=1.0, extra_params={"ef_search": ef}))

    # Pre-filter (skipped in large-scale due to per-query rebuild overhead)
    # if "prefilter" in algorithms:
    #     print("[Run] Pre-filter HNSW", flush=True)
    #     idx = PreFilterHNSW(dim=dim, metric=metric, M=16, ef_construction=200, ef_search=50, brute_force_threshold=1000)
    #     idx.build(ds.train, labels=ds.train_labels, num_attrs=ds.train_num_attrs)
    #     results.append(ev.evaluate(idx, filter_fns=filter_fns, min_query_time_sec=1.0))

    # Post-filter
    if "postfilter" in algorithms:
        print("[Run] Post-filter HNSW", flush=True)
        for factor in [10, 20]:
            idx = PostFilterHNSW(dim=dim, metric=metric, M=16, ef_construction=200, ef_search=50, overfetch_factor=factor)
            idx.build(ds.train, labels=ds.train_labels, num_attrs=ds.train_num_attrs)
            results.append(ev.evaluate(idx, filter_fns=filter_fns, min_query_time_sec=1.0, extra_params={"overfetch_factor": factor}))

    # SIEVE
    if "sieve" in algorithms:
        print("[Run] SIEVE", flush=True)
        actual_preds = []
        for fn in filter_fns[:100]:
            matched = [int(ds.train_labels[i]) for i in range(min(100, n_train)) if fn(i)]
            if matched:
                actual_preds.append(matched[0])
        if not actual_preds:
            actual_preds = [int(np.median(ds.train_labels))] * 50

        for budget in [100, 200]:
            idx = SieveCollection(dim=dim, metric=metric, M=16, ef_construction=200, ef_search=50)
            idx.build(ds.train, labels=ds.train_labels, workload_predicates=actual_preds, budget_mb=budget, target_recall=0.90, min_predicate_freq=2)
            results.append(ev.evaluate(idx, filter_fns=filter_fns, min_query_time_sec=1.0, extra_params={"budget_mb": budget}))

    # WST
    if "wst" in algorithms:
        print("[Run] WST", flush=True)
        idx = WSTIndex(dim=dim, metric=metric, M=16, ef_construction=200, ef_search=50)
        idx.build(ds.train, num_attrs=ds.train_num_attrs, beta=2, min_leaf_size=max(200, n_train // 100))
        low, high = None, None
        for fn in filter_fns[:5]:
            matched = [float(ds.train_num_attrs[i]) for i in range(min(200, n_train)) if fn(i)]
            if matched:
                low, high = float(min(matched)), float(max(matched))
                break
        qk = {}
        if low is not None:
            qk = {"range_filter": (low, high), "strategy": "tree_search"}
        results.append(ev.evaluate(idx, filter_fns=filter_fns, min_query_time_sec=1.0, query_kwargs=qk))

    return results


def generate_paper_figures(all_results: List[EvaluationResult], output_dir: str):
    """生成论文级别图表。"""
    os.makedirs(output_dir, exist_ok=True)
    df = results_to_dataframe(all_results)

    fig = plot_qps_recall(all_results, title="QPS vs Recall (100K Dataset)")
    fig.write_image(os.path.join(output_dir, "fig_qps_recall.png"), scale=2)
    fig.write_html(os.path.join(output_dir, "fig_qps_recall.html"))
    print(f"[Figure] Saved QPS-Recall curve", flush=True)

    fig2 = plot_metrics_bar(all_results, metric="qps", title="Average QPS by Algorithm")
    fig2.write_image(os.path.join(output_dir, "fig_qps_bar.png"), scale=2)
    print(f"[Figure] Saved QPS bar chart", flush=True)

    fig3 = plot_metrics_bar(all_results, metric="recall", title="Average Recall by Algorithm")
    fig3.write_image(os.path.join(output_dir, "fig_recall_bar.png"), scale=2)
    print(f"[Figure] Saved Recall bar chart", flush=True)

    fig4 = plot_metrics_bar(all_results, metric="build_time_sec", title="Index Build Time")
    fig4.write_image(os.path.join(output_dir, "fig_build_time.png"), scale=2)
    print(f"[Figure] Saved Build Time chart", flush=True)

    fig5 = plot_metrics_bar(all_results, metric="index_size_mb", title="Index Memory Size (MB)")
    fig5.write_image(os.path.join(output_dir, "fig_index_size.png"), scale=2)
    print(f"[Figure] Saved Index Size chart", flush=True)

    df.to_csv(os.path.join(output_dir, "experiment_results.csv"), index=False)
    with open(os.path.join(output_dir, "experiment_results.json"), "w") as f:
        json.dump([r.to_dict() for r in all_results], f, indent=2, ensure_ascii=False)


def main():
    output_base = "results/large_scale"
    os.makedirs(output_base, exist_ok=True)

    configs = [
        ("label", 0.05, ["bruteforce", "hnsw", "postfilter", "sieve"]),
        ("label", 0.20, ["bruteforce", "hnsw", "postfilter", "sieve"]),
        ("label", 0.50, ["bruteforce", "hnsw", "postfilter", "sieve"]),
        ("range", 0.05, ["bruteforce", "hnsw", "postfilter", "wst"]),
        ("range", 0.20, ["bruteforce", "hnsw", "postfilter", "wst"]),
        ("range", 0.50, ["bruteforce", "hnsw", "postfilter", "wst"]),
    ]

    all_results = []
    for filter_type, selectivity, algorithms in configs:
        results = run_single_experiment(
            n_train=100000,
            n_test=200,
            dim=64,
            metric="l2",
            k=10,
            filter_type=filter_type,
            selectivity=selectivity,
            algorithms=algorithms,
        )
        all_results.extend(results)

        group_name = f"{filter_type}_sel{selectivity}"
        group_path = os.path.join(output_base, f"{group_name}.json")
        with open(group_path, "w") as f:
            json.dump([r.to_dict() for r in results], f, indent=2, ensure_ascii=False)
        print(f"[Saved] {group_path}", flush=True)

    print("\n[Generating paper figures...]", flush=True)
    generate_paper_figures(all_results, os.path.join(output_base, "figures"))

    print(f"\n{'='*60}", flush=True)
    print(f"All experiments completed! Results in: {output_base}", flush=True)
    print(f"{'='*60}", flush=True)


if __name__ == "__main__":
    main()
