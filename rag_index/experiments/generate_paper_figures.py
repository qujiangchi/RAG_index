"""
从大规模实验结果生成论文级图表。
"""

import os
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

RESULT_DIR = "results/large_scale"
OUTPUT_DIR = "results/large_scale/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_all_results():
    all_results = []
    for fname in sorted(os.listdir(RESULT_DIR)):
        if not fname.endswith(".json"):
            continue
        path = os.path.join(RESULT_DIR, fname)
        with open(path, "r") as f:
            data = json.load(f)
        for item in data:
            # 从文件名推断过滤类型和选择度
            parts = fname.replace(".json", "").split("_")
            if len(parts) >= 2:
                item["filter_type"] = parts[0]
                item["selectivity"] = float(parts[1].replace("sel", ""))
            all_results.append(item)
    return pd.DataFrame(all_results)


def main():
    df = load_all_results()
    print(f"Loaded {len(df)} result records")

    # 图1: Label 过滤的 QPS-Recall 曲线（分选择度）
    fig1 = go.Figure()
    colors = {"bruteforce": "black", "hnsw": "blue", "hnsw_postfilter": "orange", "sieve": "green", "wst": "red"}
    for algo in ["bruteforce", "hnsw", "hnsw_postfilter", "sieve"]:
        sub = df[(df["filter_type"] == "label") & (df["algorithm"].str.contains(algo))]
        if sub.empty:
            continue
        for sel, group in sub.groupby("selectivity"):
            group = group.sort_values("recall")
            fig1.add_trace(go.Scatter(
                x=group["recall"], y=group["qps"],
                mode="lines+markers",
                name=f"{algo} (sel={sel})",
                line=dict(color=colors.get(algo, "gray")),
            ))
    fig1.update_layout(
        title="Label Filtering: QPS vs Recall (100K Dataset)",
        xaxis_title="Recall@10", yaxis_title="QPS (queries/sec)",
        yaxis_type="log", template="plotly_white", width=900, height=500,
    )
    fig1.write_image(os.path.join(OUTPUT_DIR, "fig1_label_qps_recall.png"), scale=2)
    print("[Saved] fig1_label_qps_recall.png")

    # 图2: Range 过滤的 QPS-Recall 曲线
    fig2 = go.Figure()
    for algo in ["hnsw", "wst"]:
        sub = df[(df["filter_type"] == "range") & (df["algorithm"].str.contains(algo))]
        if sub.empty:
            continue
        for sel, group in sub.groupby("selectivity"):
            group = group.sort_values("recall")
            fig2.add_trace(go.Scatter(
                x=group["recall"], y=group["qps"],
                mode="lines+markers",
                name=f"{algo} (sel={sel})",
                line=dict(color=colors.get(algo, "gray")),
            ))
    fig2.update_layout(
        title="Range Filtering: QPS vs Recall (100K Dataset)",
        xaxis_title="Recall@10", yaxis_title="QPS (queries/sec)",
        yaxis_type="log", template="plotly_white", width=900, height=500,
    )
    fig2.write_image(os.path.join(OUTPUT_DIR, "fig2_range_qps_recall.png"), scale=2)
    print("[Saved] fig2_range_qps_recall.png")

    # 图3: 不同选择度下各算法的平均 QPS 柱状图（Label）
    fig3 = make_subplots(rows=1, cols=3, subplot_titles=("Selectivity=0.05", "Selectivity=0.20", "Selectivity=0.50"),
                         shared_yaxes=True)
    for idx, sel in enumerate([0.05, 0.20, 0.50]):
        sub = df[(df["filter_type"] == "label") & (df["selectivity"] == sel)]
        algo_means = sub.groupby("algorithm")["qps"].mean().sort_values(ascending=False)
        fig3.add_trace(go.Bar(x=algo_means.index, y=algo_means.values, showlegend=(idx==0)), row=1, col=idx+1)
    fig3.update_layout(title="Label Filtering: QPS by Algorithm and Selectivity", template="plotly_white", width=1200, height=400)
    fig3.update_yaxes(type="log", title_text="QPS")
    fig3.write_image(os.path.join(OUTPUT_DIR, "fig3_label_qps_bar.png"), scale=2)
    print("[Saved] fig3_label_qps_bar.png")

    # 图4: 不同选择度下各算法的平均 Recall 柱状图（Label）
    fig4 = make_subplots(rows=1, cols=3, subplot_titles=("Selectivity=0.05", "Selectivity=0.20", "Selectivity=0.50"),
                         shared_yaxes=True)
    for idx, sel in enumerate([0.05, 0.20, 0.50]):
        sub = df[(df["filter_type"] == "label") & (df["selectivity"] == sel)]
        algo_means = sub.groupby("algorithm")["recall"].mean().sort_values(ascending=False)
        fig4.add_trace(go.Bar(x=algo_means.index, y=algo_means.values, showlegend=(idx==0)), row=1, col=idx+1)
    fig4.update_layout(title="Label Filtering: Recall by Algorithm and Selectivity", template="plotly_white", width=1200, height=400)
    fig4.update_yaxes(title_text="Recall@10")
    fig4.write_image(os.path.join(OUTPUT_DIR, "fig4_label_recall_bar.png"), scale=2)
    print("[Saved] fig4_label_recall_bar.png")

    # 图5: Range 过滤 QPS 柱状图
    fig5 = make_subplots(rows=1, cols=3, subplot_titles=("Selectivity=0.05", "Selectivity=0.20", "Selectivity=0.50"),
                         shared_yaxes=True)
    for idx, sel in enumerate([0.05, 0.20, 0.50]):
        sub = df[(df["filter_type"] == "range") & (df["selectivity"] == sel)]
        algo_means = sub.groupby("algorithm")["qps"].mean().sort_values(ascending=False)
        fig5.add_trace(go.Bar(x=algo_means.index, y=algo_means.values, showlegend=(idx==0)), row=1, col=idx+1)
    fig5.update_layout(title="Range Filtering: QPS by Algorithm and Selectivity", template="plotly_white", width=1200, height=400)
    fig5.update_yaxes(type="log", title_text="QPS")
    fig5.write_image(os.path.join(OUTPUT_DIR, "fig5_range_qps_bar.png"), scale=2)
    print("[Saved] fig5_range_qps_bar.png")

    # 图6: 索引大小对比（取各算法最大配置）
    size_df = df.groupby(["filter_type", "algorithm"])["index_size_mb"].max().reset_index()
    fig6 = go.Figure()
    for ft in ["label", "range"]:
        sub = size_df[size_df["filter_type"] == ft]
        fig6.add_trace(go.Bar(x=sub["algorithm"], y=sub["index_size_mb"], name=ft))
    fig6.update_layout(title="Peak Index Size by Algorithm", xaxis_title="Algorithm", yaxis_title="Size (MB)",
                       barmode="group", template="plotly_white", width=900, height=450)
    fig6.write_image(os.path.join(OUTPUT_DIR, "fig6_index_size.png"), scale=2)
    print("[Saved] fig6_index_size.png")

    # 保存汇总 CSV
    df.to_csv(os.path.join(OUTPUT_DIR, "all_results.csv"), index=False)
    print("[Saved] all_results.csv")

    print(f"\nAll figures saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
