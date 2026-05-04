"""
结果分析页面 — 多实验对比与导出。
"""

import json
import os

import pandas as pd
import streamlit as st

from rag_index.app.components import (
    scan_results_dir,
    plot_radar, plot_box, plot_cost_benefit,
    render_global_sidebar,
)

render_global_sidebar("结果分析")

st.title("实验结果分析")

result_dir = "results"
if not os.path.exists(result_dir):
    st.warning("暂无实验结果，请先运行评测实验。")
    st.stop()

files = [f for f in os.listdir(result_dir) if f.endswith(".json")]
if not files:
    st.warning("results/ 目录下没有找到 .json 结果文件。")
    st.stop()

# ── 文件选择（固定在顶部） ──
st.subheader("选择结果文件")
selected_files = st.multiselect(
    "结果文件（支持多选对比）",
    sorted(files),
    default=[sorted(files)[-1]] if files else [],
)

if not selected_files:
    st.info("请至少选择一个结果文件")
    st.stop()

# 加载数据
all_data = []
for fname in selected_files:
    path = os.path.join(result_dir, fname)
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            for r in data:
                r["source_file"] = fname
            all_data.extend(data)
    except Exception as e:
        st.error(f"读取 {fname} 失败：{e}")

df = pd.DataFrame(all_data)
if df.empty:
    st.warning("所选文件无有效数据")
    st.stop()

# ── 实验概览 ──
st.subheader("实验概览")
display_cols = ["algorithm", "dataset", "k", "recall", "qps", "build_time_sec", "index_size_mb", "extra_params", "source_file"]
available_cols = [c for c in display_cols if c in df.columns]
st.dataframe(df[available_cols], use_container_width=True, hide_index=True)

# ── QPS-Recall 曲线 ──
st.subheader("QPS-Recall 性能曲线")
import plotly.graph_objects as go
fig = go.Figure()
algo_idx = 0
for (src, algo), group in df.groupby(["source_file", "algorithm"]):
    group = group.sort_values("recall")
    from rag_index.app.components.charts import _algo_color
    color = _algo_color(algo, algo_idx)
    fig.add_trace(go.Scatter(
        x=group["recall"],
        y=group["qps"],
        mode="lines+markers",
        name=f"{algo}（{src}）",
        line=dict(width=2, color=color),
        marker=dict(size=5, color=color),
    ))
    algo_idx += 1

fig.update_layout(
    title=dict(text="QPS-Recall 对比", x=0.5, xanchor="center", font=dict(size=16)),
    xaxis_title="召回率", yaxis_title="查询吞吐量 (QPS)",
    yaxis_type="log", hovermode="x unified",
    font=dict(family="Arial, sans-serif", size=12, color="#333333"),
    legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5, font=dict(size=10)),
    margin=dict(l=60, r=40, t=80, b=80),
    template="plotly_white",
)
st.plotly_chart(fig, use_container_width=True)

# ── 多维度对比（固定三列布局） ──
st.subheader("多维度对比")
col_radar, col_box, col_cost = st.columns(3)

with col_radar:
    st.markdown("**雷达图**")
    if len(df) > 0:
        fig_radar = plot_radar(df)
        st.plotly_chart(fig_radar, use_container_width=True)
    else:
        st.caption("数据不足")

with col_box:
    st.markdown("**箱线图**")
    metric_choice = st.selectbox("指标", ["qps", "recall", "build_time_sec", "index_size_mb"], key="box_metric", label_visibility="collapsed")
    fig_box = plot_box(df, metric=metric_choice)
    st.plotly_chart(fig_box, use_container_width=True)

with col_cost:
    st.markdown("**成本-收益**")
    if "index_size_mb" in df.columns and "qps" in df.columns and "recall" in df.columns:
        fig_cost = plot_cost_benefit(df)
        st.plotly_chart(fig_cost, use_container_width=True)
    else:
        st.caption("缺少必要指标（index_size_mb / qps / recall）")

# ── 导出 ──
st.subheader("导出")
col1, col2 = st.columns(2)
with col1:
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("下载 CSV", csv, file_name="experiment_comparison.csv", mime="text/csv")
with col2:
    if st.button("生成对比报告（Markdown）"):
        report_lines = ["# 实验对比报告\n"]
        report_lines.append(f"**对比文件**：{', '.join(selected_files)}\n")
        report_lines.append(f"**总记录数**：{len(df)}\n")
        report_lines.append("\n## 算法统计\n")
        for algo, group in df.groupby("algorithm"):
            report_lines.append(f"\n### {algo}\n")
            report_lines.append(f"- 记录数：{len(group)}")
            report_lines.append(f"- 平均召回率：{group['recall'].mean():.3f}")
            report_lines.append(f"- 平均 QPS：{group['qps'].mean():.0f}")
            report_lines.append(f"- 平均构建时间：{group['build_time_sec'].mean():.2f}s")
            report_lines.append(f"- 平均索引大小：{group['index_size_mb'].mean():.2f}MB")

        report_md = "\n".join(report_lines)
        st.download_button("下载报告", report_md.encode("utf-8"), file_name="experiment_report.md", mime="text/markdown")
        with st.expander("预览报告"):
            st.markdown(report_md)
