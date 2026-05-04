"""
绘图工具：生成 QPS-Recall 曲线、柱状图等。
"""

from typing import List, Dict, Any, Optional
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from rag_index.benchmark.evaluator import EvaluationResult


def plot_qps_recall(
    results: List[EvaluationResult],
    title: str = "QPS vs Recall",
    x_title: str = "Recall",
    y_title: str = "QPS (queries/sec)",
    algorithm_key: str = "algorithm",
) -> go.Figure:
    """
    绘制 QPS-Recall 曲线。
    同一 algorithm 的结果连成一条线。
    """
    # 按 algorithm 分组
    groups: Dict[str, List[EvaluationResult]] = {}
    for r in results:
        key = getattr(r, algorithm_key, r.algorithm)
        groups.setdefault(key, []).append(r)

    fig = go.Figure()
    for algo, rs in sorted(groups.items()):
        # 按 recall 排序
        rs_sorted = sorted(rs, key=lambda x: x.recall)
        recalls = [r.recall for r in rs_sorted]
        qpss = [r.qps for r in rs_sorted]
        fig.add_trace(go.Scatter(
            x=recalls,
            y=qpss,
            mode="lines+markers",
            name=algo,
        ))

    fig.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title=y_title,
        yaxis_type="log",
        legend=dict(orientation="h", yanchor="bottom", y=-0.3),
        template="plotly_white",
    )
    return fig


def plot_metrics_bar(
    results: List[EvaluationResult],
    metric: str = "qps",
    title: Optional[str] = None,
    group_by: str = "algorithm",
) -> go.Figure:
    """
    柱状图对比不同算法在某指标上的表现。

    Parameters
    ----------
    metric : str
        "qps", "recall", "build_time_sec", "index_size_mb" 等。
    """
    groups: Dict[str, List[float]] = {}
    for r in results:
        key = getattr(r, group_by, r.algorithm)
        val = getattr(r, metric, 0.0)
        groups.setdefault(key, []).append(val)

    # 取每个组的平均值（若同一算法有多个参数结果）
    labels = []
    values = []
    for k, v in sorted(groups.items()):
        labels.append(k)
        values.append(np.mean(v))

    fig = go.Figure(data=[go.Bar(x=labels, y=values)])
    fig.update_layout(
        title=title or f"{metric} by {group_by}",
        xaxis_title=group_by,
        yaxis_title=metric,
        template="plotly_white",
    )
    return fig


def plot_selectivity_sweep(
    results: List[EvaluationResult],
    title: str = "Performance vs Selectivity",
) -> go.Figure:
    """
    绘制不同选择度下的性能变化（多子图：QPS 和 Recall）。
    """
    # 按 algorithm 分组，每组内按 selectivity 排序
    groups: Dict[str, List[EvaluationResult]] = {}
    for r in results:
        groups.setdefault(r.algorithm, []).append(r)

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("QPS vs Selectivity", "Recall vs Selectivity"),
        shared_yaxes=False,
    )

    for algo, rs in sorted(groups.items()):
        rs_sorted = sorted(rs, key=lambda x: x.selectivity if x.selectivity is not None else 0.0)
        sel = [r.selectivity for r in rs_sorted]
        qpss = [r.qps for r in rs_sorted]
        recalls = [r.recall for r in rs_sorted]

        fig.add_trace(go.Scatter(x=sel, y=qpss, mode="lines+markers", name=algo), row=1, col=1)
        fig.add_trace(go.Scatter(x=sel, y=recalls, mode="lines+markers", name=algo, showlegend=False), row=1, col=2)

    fig.update_layout(title=title, template="plotly_white")
    fig.update_xaxes(title_text="Selectivity", type="log")
    fig.update_yaxes(title_text="QPS", type="log", row=1, col=1)
    fig.update_yaxes(title_text="Recall", row=1, col=2)
    return fig


def results_to_dataframe(results: List[EvaluationResult]):
    """转为 pandas DataFrame。"""
    import pandas as pd
    rows = [r.to_dict() for r in results]
    return pd.DataFrame(rows)
