"""
索引顾问页面 — 基于工作负载特征的索引选型推荐。
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from rag_index.benchmark import generate_synthetic_dataset
from rag_index.advisor import HeuristicSelector, workload_from_predicates, format_recommendation
from rag_index.app.components import append_recommendation, get_recommendation_history, render_global_sidebar

render_global_sidebar("索引选型顾问")

st.title("索引选型顾问")

# ── 参数面板（固定在主区顶部） ──
st.subheader("工作负载配置")
col_a, col_b, col_c = st.columns(3)
with col_a:
    n_train = st.slider("数据量", 1000, 50000, 5000, step=1000)
    dim = st.slider("维度", 8, 512, 64, step=8)
with col_b:
    metric = st.selectbox("距离度量", ["l2", "ip", "cosine"])
    dominant_filter = st.selectbox("主导过滤类型", ["无过滤", "标签等值", "数值范围"])
with col_c:
    target_recall = st.slider("目标召回率", 0.5, 0.99, 0.95)
    budget_mb = st.slider("内存预算 (MB)", 10, 1000, 100)

if dominant_filter == "标签等值":
    top_labels = st.text_input("高频标签（逗号分隔）", "2,2,2,5,5,5,5,7")
    predicates = [int(x.strip()) for x in top_labels.split(",") if x.strip().isdigit()]
    profile = workload_from_predicates(predicates, predicate_type="label", n_elements=n_train)
elif dominant_filter == "数值范围":
    profile = workload_from_predicates([], predicate_type="range", n_elements=n_train)
    profile.filter_types = {"range": 100}
    profile.total_queries = 100
else:
    profile = workload_from_predicates([], predicate_type="none", n_elements=n_train)

use_profiling = st.checkbox("启用离线 Profiling", value=False)

if st.button("获取推荐", type="primary"):
    try:
        with st.spinner("正在分析工作负载..."):
            ds = generate_synthetic_dataset(
                name="advisor_ds", n_train=n_train, n_test=200, dim=dim, metric=metric,
                n_labels=10, num_attr_range=(0.0, 1000.0), seed=42,
            )
            selector = HeuristicSelector(target_recall=target_recall, budget_mb=budget_mb)
            if use_profiling:
                rec = selector.profile_and_recommend(ds, profile, sample_n=min(2000, n_train), sample_q=50)
            else:
                rec = selector.recommend(ds, profile)

        st.success("推荐已生成")
        append_recommendation(rec)

        # ── 推荐结果表格 ──
        st.subheader("推荐结果")
        algo = rec.get("algorithm", "Unknown")
        rec_table = {
            "字段": ["推荐算法", "置信度", "推荐理由", "M", "ef_construction", "ef_search"],
            "值": [
                algo,
                "高" if use_profiling else "中",
                rec.get("reason", "基于工作负载特征匹配"),
                rec.get("M", 16),
                rec.get("ef_construction", 200),
                rec.get("ef_search", 50),
            ],
        }
        if "estimated_recall" in rec:
            rec_table["字段"].append("预计召回率")
            rec_table["值"].append(f"{rec['estimated_recall']:.3f}")
        if "estimated_qps" in rec:
            rec_table["字段"].append("预计 QPS")
            rec_table["值"].append(f"{rec['estimated_qps']:.0f}")
        st.table(pd.DataFrame(rec_table))

        with st.expander("查看完整推荐详情"):
            st.text(format_recommendation(rec))

        # ── 选择度分布 ──
        if profile.selectivity_hist:
            fig = go.Figure(data=[go.Histogram(
                x=profile.selectivity_hist, nbinsx=20,
                marker_color="#1f4e79", line=dict(color="white", width=1),
            )])
            fig.update_layout(
                title=dict(text="工作负载选择度分布", x=0.5, xanchor="center", font=dict(size=16)),
                xaxis_title="选择度", yaxis_title="频次",
                font=dict(family="Arial, sans-serif", size=12, color="#333333"),
                template="plotly_white",
                margin=dict(l=60, r=40, t=60, b=60),
            )
            st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"推荐失败：{e}")

# ── 推荐历史 ──
history = get_recommendation_history()
if history:
    st.subheader("推荐历史")
    hist_df = pd.DataFrame(history)
    st.dataframe(hist_df.tail(10), use_container_width=True, hide_index=True)
