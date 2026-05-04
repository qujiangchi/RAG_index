"""
可复用图表组件 — 统一学术风格。

配色方案 (学术期刊推荐):
    0: #1f4e79 (深蓝)   1: #c0504d (砖红)
    2: #9bbb59 (草绿)   3: #4bacc6 (天蓝)
    4: #8064a2 (紫灰)   5: #f59d56 (橙黄)

所有图表统一应用 BASE_LAYOUT 配置。
"""

from typing import List, Dict, Any, Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


PALETTE = ["#1f4e79", "#c0504d", "#9bbb59", "#4bacc6", "#8064a2", "#f59d56"]

BASE_LAYOUT = dict(
    font=dict(family="Arial, sans-serif", size=12, color="#333333"),
    title=dict(font=dict(size=16), x=0.5, xanchor="center"),
    xaxis=dict(
        showgrid=True, gridcolor="#E5E5E5", gridwidth=1,
        zeroline=False, linecolor="#CCCCCC", linewidth=1,
    ),
    yaxis=dict(
        showgrid=True, gridcolor="#E5E5E5", gridwidth=1,
        zeroline=False, linecolor="#CCCCCC", linewidth=1,
    ),
    legend=dict(
        orientation="h", yanchor="bottom", y=-0.25,
        xanchor="center", x=0.5, font=dict(size=11),
    ),
    margin=dict(l=60, r=40, t=80, b=80),
    template="plotly_white",
    paper_bgcolor="white",
    plot_bgcolor="white",
)


def _apply_base(fig: go.Figure, title: str = None) -> go.Figure:
    """统一应用基础布局配置。"""
    update = dict(BASE_LAYOUT)
    if title:
        update["title"] = dict(text=title, font=dict(size=16), x=0.5, xanchor="center")
    fig.update_layout(**update)
    return fig


def _algo_color(algo: str, index: int = 0) -> str:
    """根据算法名称或索引返回统一配色。"""
    algo_map = {
        "BruteForce": PALETTE[0], "HNSW": PALETTE[1],
        "PreFilter": PALETTE[2], "PostFilter": PALETTE[3],
        "SIEVE": PALETTE[4], "WST": PALETTE[5],
    }
    return algo_map.get(algo, PALETTE[index % len(PALETTE)])


# --------------------------------------------------------------------------- #
#  核心图表
# --------------------------------------------------------------------------- #

def plot_qps_recall(results: List[Any], title: str = "QPS-Recall 性能曲线") -> go.Figure:
    """QPS-Recall 性能曲线。"""
    df = pd.DataFrame([r.to_dict() for r in results])
    fig = go.Figure()
    algo_idx = 0
    for algo, group in df.groupby("algorithm"):
        group = group.sort_values("recall")
        color = _algo_color(algo, algo_idx)
        fig.add_trace(go.Scatter(
            x=group["recall"],
            y=group["qps"],
            mode="lines+markers",
            name=algo,
            line=dict(width=2, color=color),
            marker=dict(size=6, color=color),
        ))
        algo_idx += 1

    fig.add_hline(y=1000, line_dash="dot", line_color="#999999",
                  annotation_text="QPS=1000", annotation_position="bottom right")
    _apply_base(fig, title=title)
    fig.update_layout(
        xaxis_title="召回率", yaxis_title="查询吞吐量 (QPS)",
        yaxis_type="log", hovermode="x unified",
    )
    return fig


def plot_radar(df: pd.DataFrame, categories: List[str] = None) -> go.Figure:
    """多算法雷达图对比（指标归一化到 [0,1]）。"""
    if categories is None:
        categories = ["recall", "qps", "build_time_sec", "index_size_mb"]
    valid_cats = [c for c in categories if c in df.columns]
    if not valid_cats:
        fig = go.Figure()
        _apply_base(fig, title="无可用指标绘制雷达图")
        return fig

    norm_df = df.copy()
    for cat in valid_cats:
        col_min = norm_df[cat].min()
        col_max = norm_df[cat].max()
        if col_max > col_min:
            if cat in ("build_time_sec", "index_size_mb"):
                norm_df[cat] = 1 - (norm_df[cat] - col_min) / (col_max - col_min)
            else:
                norm_df[cat] = (norm_df[cat] - col_min) / (col_max - col_min)
        else:
            norm_df[cat] = 0.5

    fig = go.Figure()
    algo_idx = 0
    for algo, group in norm_df.groupby("algorithm"):
        values = group[valid_cats].mean().tolist()
        values.append(values[0])
        color = _algo_color(algo, algo_idx)
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=valid_cats + [valid_cats[0]],
            fill="toself",
            name=algo,
            opacity=0.35,
            line=dict(color=color, width=2),
            marker=dict(color=color, size=4),
        ))
        algo_idx += 1

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1], gridcolor="#E5E5E5")),
        title=dict(text="多算法性能雷达图", font=dict(size=16), x=0.5, xanchor="center"),
        font=dict(family="Arial, sans-serif", size=12, color="#333333"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5, font=dict(size=11)),
        margin=dict(l=60, r=60, t=80, b=60),
        template="plotly_white",
    )
    return fig


def plot_heatmap(df: pd.DataFrame, x_col: str, y_col: str, z_col: str,
                 title: str = "参数扫描热力图") -> go.Figure:
    """参数扫描热力图。"""
    pivot = df.pivot_table(index=y_col, columns=x_col, values=z_col, aggfunc="mean")
    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=[str(c) for c in pivot.columns.tolist()],
        y=[str(r) for r in pivot.index.tolist()],
        colorscale="RdYlGn",
        colorbar=dict(title=z_col, titleside="right"),
    ))
    _apply_base(fig, title=title)
    fig.update_layout(xaxis_title=x_col, yaxis_title=y_col)
    return fig


def plot_box(df: pd.DataFrame, metric: str = "recall") -> go.Figure:
    """按算法分组的箱线图。"""
    metric_label = {"recall": "召回率", "qps": "查询吞吐量 (QPS)",
                    "build_time_sec": "构建时间 (s)", "index_size_mb": "索引大小 (MB)"}.get(metric, metric)
    fig = go.Figure()
    algo_idx = 0
    for algo, group in df.groupby("algorithm"):
        color = _algo_color(algo, algo_idx)
        fig.add_trace(go.Box(
            y=group[metric],
            name=algo,
            marker_color=color,
            line=dict(color=color),
        ))
        algo_idx += 1
    _apply_base(fig, title=f"{metric_label} 分布箱线图")
    fig.update_layout(yaxis_title=metric_label, showlegend=False)
    return fig


def plot_cost_benefit(df: pd.DataFrame) -> go.Figure:
    """成本-收益气泡图：X=索引大小, Y=QPS, 气泡大小=召回率。"""
    fig = go.Figure()
    algo_idx = 0
    for algo, group in df.groupby("algorithm"):
        color = _algo_color(algo, algo_idx)
        fig.add_trace(go.Scatter(
            x=group["index_size_mb"],
            y=group["qps"],
            mode="markers",
            name=algo,
            marker=dict(
                size=group["recall"] * 40 + 5,
                sizemode="diameter",
                opacity=0.75,
                color=color,
                line=dict(width=1, color="#333333"),
            ),
            text=group.apply(
                lambda r: f"召回率: {r['recall']:.3f}<br>QPS: {r['qps']:.0f}<br>大小: {r['index_size_mb']:.1f}MB",
                axis=1,
            ),
            hovertemplate="%{text}<extra></extra>",
        ))
        algo_idx += 1
    _apply_base(fig, title="成本-收益分析（气泡大小 = 召回率）")
    fig.update_layout(xaxis_title="索引大小 (MB)", yaxis_title="查询吞吐量 (QPS)", yaxis_type="log")
    return fig


def plot_training_curves(history: List[Dict[str, Any]]) -> go.Figure:
    """RL 训练奖励和损失曲线。"""
    if not history:
        fig = go.Figure()
        _apply_base(fig, title="暂无训练数据")
        return fig
    df = pd.DataFrame(history)
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        subplot_titles=("训练奖励", "损失 / 探索率 Epsilon"),
        vertical_spacing=0.14,
    )

    if "episode" in df.columns and "reward" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["episode"], y=df["reward"],
            mode="lines", name="奖励",
            line=dict(color=PALETTE[0], width=1.5),
        ), row=1, col=1)
        # 平滑移动平均
        if len(df) >= 10:
            df["reward_ma"] = df["reward"].rolling(window=10, min_periods=1).mean()
            fig.add_trace(go.Scatter(
                x=df["episode"], y=df["reward_ma"],
                mode="lines", name="奖励 (MA10)",
                line=dict(color=PALETTE[1], width=2),
            ), row=1, col=1)

    if "episode" in df.columns and "loss" in df.columns:
        valid_loss = df.dropna(subset=["loss"])
        if not valid_loss.empty:
            fig.add_trace(go.Scatter(
                x=valid_loss["episode"], y=valid_loss["loss"],
                mode="lines", name="损失",
                line=dict(color=PALETTE[2], width=1.5),
            ), row=2, col=1)

    if "episode" in df.columns and "epsilon" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["episode"], y=df["epsilon"],
            mode="lines", name="Epsilon",
            line=dict(color=PALETTE[3], width=1.5),
        ), row=2, col=1)

    fig.update_layout(
        font=dict(family="Arial, sans-serif", size=12, color="#333333"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5, font=dict(size=10)),
        margin=dict(l=60, r=40, t=80, b=80),
        template="plotly_white",
        height=600,
        showlegend=True,
    )
    fig.update_xaxes(title_text="训练轮数", row=2, col=1)
    return fig


def plot_q_value_heatmap(q_values: np.ndarray, state_labels: List[str] = None,
                         action_labels: List[str] = None) -> go.Figure:
    """Q 值分布热力图。"""
    fig = go.Figure(data=go.Heatmap(
        z=q_values,
        x=action_labels or [f"A{i}" for i in range(q_values.shape[1])],
        y=state_labels or [f"S{i}" for i in range(q_values.shape[0])],
        colorscale="Viridis",
        colorbar=dict(title="Q 值", titleside="right"),
    ))
    _apply_base(fig, title="Q 值分布热力图（状态 × 动作）")
    fig.update_layout(xaxis_title="动作", yaxis_title="状态")
    return fig


def plot_wst_tree_distribution(root: Any) -> go.Figure:
    """WST 树叶子节点数据量分布。"""
    def collect_leaf_sizes(node):
        if not node:
            return []
        if not node.children:
            return [node.r - node.l]
        sizes = []
        for c in node.children:
            sizes.extend(collect_leaf_sizes(c))
        return sizes

    sizes = collect_leaf_sizes(root)
    if not sizes:
        fig = go.Figure()
        _apply_base(fig, title="WST 树暂无叶子节点数据")
        return fig

    fig = go.Figure(data=[go.Histogram(
        x=sizes, nbinsx=20,
        marker_color=PALETTE[0],
        line=dict(color="white", width=1),
    )])
    _apply_base(fig, title="WST 叶子节点数据量分布")
    fig.update_layout(xaxis_title="节点数据量", yaxis_title="叶子节点数")
    return fig


def plot_sieve_subindexes(sub_indexes: Dict[Any, Any]) -> go.Figure:
    """SIEVE 子索引信息柱状图。"""
    if not sub_indexes:
        fig = go.Figure()
        _apply_base(fig, title="SIEVE 暂无子索引")
        return fig

    labels = []
    sizes = []
    counts = []
    for pred, sub in sorted(sub_indexes.items(), key=lambda x: x[0]):
        labels.append(str(pred))
        sizes.append(sub.size_mb)
        counts.append(len(sub.data_indices))

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("子索引大小 (MB)", "子索引数据量"),
        horizontal_spacing=0.12,
    )
    fig.add_trace(go.Bar(x=labels, y=sizes, marker_color=PALETTE[0], name="大小", showlegend=False), row=1, col=1)
    fig.add_trace(go.Bar(x=labels, y=counts, marker_color=PALETTE[1], name="数量", showlegend=False), row=1, col=2)
    fig.update_layout(
        font=dict(family="Arial, sans-serif", size=12, color="#333333"),
        title=dict(text="SIEVE 子索引分布", font=dict(size=16), x=0.5, xanchor="center"),
        margin=dict(l=60, r=40, t=80, b=60),
        template="plotly_white",
    )
    return fig
