"""
评测实验页面 — 标准化评测与参数扫描。
"""

import time
import json
import os

import numpy as np
import pandas as pd
import streamlit as st

from rag_index.core import (
    HNSWIndex, BruteForceIndex, PreFilterHNSW,
    PostFilterHNSW, SieveCollection, WSTIndex,
)
from rag_index.benchmark import (
    generate_synthetic_dataset, compute_ground_truth,
    generate_filtered_queries, Evaluator,
)
from rag_index.benchmark.plotter import plot_qps_recall
from rag_index.app.components import (
    append_experiment, plot_heatmap, experiment_summary_cards,
    render_global_sidebar,
)

render_global_sidebar("评测实验")

st.title("标准化评测实验")

# ── 参数面板（固定在主区顶部） ──
st.subheader("实验配置")
col_a, col_b, col_c = st.columns(3)
with col_a:
    n_train = st.slider("训练数据量", 1000, 20000, 5000, step=1000, key="bench_n_train")
    n_test = st.slider("测试查询数", 50, 1000, 200, step=50, key="bench_n_test")
with col_b:
    dim = st.slider("向量维度", 8, 256, 32, step=8, key="bench_dim")
    metric = st.selectbox("距离度量", ["l2", "ip", "cosine"], key="bench_metric")
with col_c:
    k = st.slider("Top-K", 1, 50, 10, key="bench_k")
    filter_type = st.selectbox("过滤类型", ["无过滤", "标签等值", "数值范围"], key="bench_filter")

selectivity = st.slider("选择度", 0.01, 1.0, 0.2, step=0.01, key="bench_sel")

# ── 实验模式 ──
st.subheader("实验模式")
mode = st.radio("模式", ["快速对比", "参数扫描"], horizontal=True)

if mode == "快速对比":
    algorithms = st.multiselect(
        "对比算法",
        ["BruteForce", "HNSW", "PreFilter", "PostFilter", "SIEVE", "WST"],
        default=["BruteForce", "HNSW", "SIEVE"],
    )
else:
    scan_algo = st.selectbox("扫描算法", ["HNSW", "PostFilter", "SIEVE"])
    if scan_algo == "HNSW":
        scan_param = "ef_search"
        scan_values = st.text_input("ef_search 列表（逗号分隔）", "10,20,30,50,80,100")
    elif scan_algo == "PostFilter":
        scan_param = "overfetch_factor"
        scan_values = st.text_input("Over-fetch 因子列表（逗号分隔）", "5,10,20,50")
    else:
        scan_param = "budget_mb"
        scan_values = st.text_input("预算列表（逗号分隔）", "20,50,100,200")
    scan_values_list = [int(x.strip()) for x in scan_values.split(",") if x.strip().isdigit()]

run_btn = st.button("运行实验", type="primary")

# ── 实验日志区域（固定占位） ──
log_area = st.empty()

if run_btn:
    logs = []
    def log(msg: str):
        logs.append(f"[{time.strftime('%H:%M:%S')}] {msg}")

    try:
        with st.spinner("正在生成数据集..."):
            ds = generate_synthetic_dataset(
                name="bench_ds", n_train=n_train, n_test=n_test, dim=dim, metric=metric,
                n_labels=10, num_attr_range=(0.0, 1000.0), seed=42,
            )
            actual_filter = None
            if filter_type == "标签等值":
                actual_filter = "label"
            elif filter_type == "数值范围":
                actual_filter = "range"

            filter_fns = None
            if actual_filter:
                ds = compute_ground_truth(ds, k=k, filter_type=actual_filter, selectivity=selectivity, seed=42)
                queries, filter_fns = generate_filtered_queries(ds, filter_type=actual_filter, selectivity=selectivity, seed=42)
                ds.test = queries
            else:
                ds = compute_ground_truth(ds, k=k)
            log(f"数据集就绪：{n_train} 训练，{n_test} 测试，维度 {dim}")
            if actual_filter:
                log(f"过滤类型：{actual_filter}，选择度 {selectivity}")

        results = []
        progress = st.progress(0)
        status = st.empty()

        if mode == "快速对比":
            total_algos = len(algorithms)
            for algo_idx, algo in enumerate(algorithms):
                status.text(f"正在评测：{algo}（{algo_idx+1}/{total_algos}）")
                log(f"开始评测 {algo} ...")
                ev = Evaluator(ds, k=k)

                if algo == "BruteForce":
                    idx = BruteForceIndex(dim=dim, metric=metric)
                    idx.build(ds.train, labels=ds.train_labels, num_attrs=ds.train_num_attrs)
                    res = ev.evaluate(idx, filter_fns=filter_fns, min_query_time_sec=0.5)
                    results.append(res)
                elif algo == "HNSW":
                    for ef in [10, 20, 30, 50, 80]:
                        idx = HNSWIndex(dim=dim, metric=metric, M=16, ef_construction=100, ef_search=ef)
                        idx.build(ds.train, labels=ds.train_labels, num_attrs=ds.train_num_attrs)
                        res = ev.evaluate(idx, filter_fns=filter_fns, min_query_time_sec=0.5, extra_params={"ef_search": ef})
                        results.append(res)
                    log(f"  HNSW：5 组 ef_search 配置完成")
                elif algo == "PreFilter":
                    idx = PreFilterHNSW(dim=dim, metric=metric, M=16, ef_construction=100, ef_search=50)
                    idx.build(ds.train, labels=ds.train_labels, num_attrs=ds.train_num_attrs)
                    res = ev.evaluate(idx, filter_fns=filter_fns, min_query_time_sec=0.5)
                    results.append(res)
                elif algo == "PostFilter":
                    for factor in [5, 10, 20]:
                        idx = PostFilterHNSW(dim=dim, metric=metric, M=16, ef_construction=100, ef_search=50, overfetch_factor=factor)
                        idx.build(ds.train, labels=ds.train_labels, num_attrs=ds.train_num_attrs)
                        res = ev.evaluate(idx, filter_fns=filter_fns, min_query_time_sec=0.5, extra_params={"factor": factor})
                        results.append(res)
                    log(f"  PostFilter：3 组 over-fetch 配置完成")
                elif algo == "SIEVE":
                    wp = [int(v) for v in np.unique(ds.train_labels)[:5] for _ in range(20)]
                    for budget in [50, 100]:
                        idx = SieveCollection(dim=dim, metric=metric, M=16, ef_construction=100, ef_search=50)
                        idx.build(ds.train, labels=ds.train_labels, workload_predicates=wp, budget_mb=budget, target_recall=0.90)
                        res = ev.evaluate(idx, filter_fns=filter_fns, min_query_time_sec=0.5, extra_params={"budget": budget})
                        results.append(res)
                    log(f"  SIEVE：2 组预算配置完成")
                elif algo == "WST":
                    idx = WSTIndex(dim=dim, metric=metric, M=16, ef_construction=100, ef_search=50)
                    idx.build(ds.train, num_attrs=ds.train_num_attrs, beta=2, min_leaf_size=max(100, n_train // 50))
                    qk = {}
                    if actual_filter == "range" and filter_fns:
                        fn = filter_fns[0] if len(filter_fns) > 0 else None
                        if fn:
                            vals = [ds.train_num_attrs[i] for i in range(min(50, n_train)) if fn(i)]
                            if vals:
                                qk = {"range_filter": (float(min(vals)), float(max(vals))), "strategy": "tree_search"}
                    res = ev.evaluate(idx, filter_fns=filter_fns, min_query_time_sec=0.5, query_kwargs=qk)
                    results.append(res)
                else:
                    log(f"  未知算法：{algo}")
                    continue

                if results and results[-1].algorithm == algo:
                    last = results[-1]
                    log(f"  {algo} 完成 | 召回率={last.recall:.3f} | QPS={last.qps:.0f} | 构建时间={last.build_time:.2f}s")
                progress.progress((algo_idx + 1) / total_algos)

        else:  # 参数扫描
            status.text(f"参数扫描：{scan_algo} — {scan_param}")
            ev = Evaluator(ds, k=k)
            for val_idx, val in enumerate(scan_values_list):
                log(f"扫描 {scan_param}={val} ...")
                if scan_algo == "HNSW":
                    idx = HNSWIndex(dim=dim, metric=metric, M=16, ef_construction=100, ef_search=val)
                    idx.build(ds.train, labels=ds.train_labels, num_attrs=ds.train_num_attrs)
                    res = ev.evaluate(idx, filter_fns=filter_fns, min_query_time_sec=0.5, extra_params={scan_param: val})
                elif scan_algo == "PostFilter":
                    idx = PostFilterHNSW(dim=dim, metric=metric, M=16, ef_construction=100, ef_search=50, overfetch_factor=val)
                    idx.build(ds.train, labels=ds.train_labels, num_attrs=ds.train_num_attrs)
                    res = ev.evaluate(idx, filter_fns=filter_fns, min_query_time_sec=0.5, extra_params={scan_param: val})
                elif scan_algo == "SIEVE":
                    wp = [int(v) for v in np.unique(ds.train_labels)[:5] for _ in range(20)]
                    idx = SieveCollection(dim=dim, metric=metric, M=16, ef_construction=100, ef_search=50)
                    idx.build(ds.train, labels=ds.train_labels, workload_predicates=wp, budget_mb=val, target_recall=0.90)
                    res = ev.evaluate(idx, filter_fns=filter_fns, min_query_time_sec=0.5, extra_params={scan_param: val})
                else:
                    continue
                results.append(res)
                log(f"  {scan_param}={val} | 召回率={res.recall:.3f} | QPS={res.qps:.0f}")
                progress.progress((val_idx + 1) / len(scan_values_list))

        status.empty()
        progress.empty()
        st.success("实验完成")

        # 展示日志
        log_area.text_area("实验日志", value="\n".join(logs), height=200)

        # 结果表格
        df = pd.DataFrame([r.to_dict() for r in results])

        st.subheader("实验结果")
        experiment_summary_cards(df)

        display_cols = ["algorithm", "recall", "qps", "build_time_sec", "index_size_mb", "extra_params"]
        available_cols = [c for c in display_cols if c in df.columns]
        display_df = df[available_cols].copy()

        best_recall = display_df["recall"].max() if "recall" in display_df.columns else None
        best_qps = display_df["qps"].max() if "qps" in display_df.columns else None

        st.dataframe(display_df, use_container_width=True, hide_index=True)
        if best_recall is not None:
            st.caption(f"最佳召回率：{best_recall:.3f}  |  最佳 QPS：{best_qps:.0f}")

        # 图表
        if mode == "快速对比":
            fig = plot_qps_recall(results, title=f"QPS-Recall 性能曲线（{filter_type}，选择度={selectivity}）")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.subheader("参数扫描热力图")
            heatmap_metric = st.selectbox("热力图指标", ["recall", "qps", "build_time_sec", "index_size_mb"])
            df[scan_param] = df["extra_params"].apply(lambda x: x.get(scan_param) if isinstance(x, dict) else None)
            if df[scan_param].notna().any():
                fig_hm = plot_heatmap(df, x_col=scan_param, y_col="algorithm", z_col=heatmap_metric,
                                      title=f"{scan_algo} — {scan_param} vs {heatmap_metric}")
                st.plotly_chart(fig_hm, use_container_width=True)
            else:
                st.info("无可用的扫描参数绘制热力图")

        # 保存
        os.makedirs("results", exist_ok=True)
        path = f"results/bench_{actual_filter or 'none'}_{selectivity}_{mode}_{int(time.time())}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump([r.to_dict() for r in results], f, indent=2, ensure_ascii=False)
        st.info(f"结果已保存至：{path}")

        append_experiment({
            "path": path,
            "mode": mode,
            "filter_type": actual_filter or "none",
            "selectivity": selectivity,
            "results": [r.to_dict() for r in results],
        })
    except Exception as e:
        st.error(f"实验失败：{e}")
        if logs:
            log_area.text_area("实验日志", value="\n".join(logs), height=200)
