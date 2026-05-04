"""
指标卡片组件 — 简洁学术风格，无表情符号。
"""

import streamlit as st
from typing import Dict, Any


def metric_cards(stats: dict):
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("算法", stats.get("name", "-"))
    col2.metric("数据量", f"{stats.get('num_elements', 0):,}")
    col3.metric("构建时间", f"{stats.get('build_time_sec', 0):.3f}s")
    col4.metric("索引大小", f"{stats.get('index_size_mb', 0):.2f} MB")


def system_kpi_cards(summary: Dict[str, Any]):
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        label="已构建索引",
        value=summary.get("algorithm", "无") if summary.get("has_index") else "无",
    )
    col2.metric(label="内存实验数", value=summary.get("experiment_count", 0))
    col3.metric(label="磁盘结果文件", value=summary.get("disk_result_count", 0))
    col4.metric(label="最近实验", value=summary.get("last_experiment", "无"))


def experiment_summary_cards(df: Any):
    if df.empty:
        return
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("算法数", df["algorithm"].nunique())
    col2.metric("最高召回率", f"{df['recall'].max():.3f}")
    col3.metric("最高 QPS", f"{df['qps'].max():.0f}")
    col4.metric("平均构建时间", f"{df['build_time_sec'].mean():.2f}s")
