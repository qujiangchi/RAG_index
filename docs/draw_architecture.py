"""
绘制论文所需的系统架构图。
使用 Graphviz 生成高质量矢量图。
"""

import os
from graphviz import Digraph, Graph

os.makedirs("docs/figures", exist_ok=True)


def draw_system_overview():
    """图1: 系统总体架构图"""
    dot = Digraph(comment="System Overview", format="png")
    dot.attr(rankdir="TB", bgcolor="white", fontname="Microsoft YaHei")
    dot.attr("node", shape="box", style="rounded,filled", fontname="Microsoft YaHei", fontsize="12")
    dot.attr("edge", fontname="Microsoft YaHei", fontsize="10")

    # 用户层
    with dot.subgraph(name="cluster_user") as c:
        c.attr(label="用户交互层", style="dashed", color="gray", bgcolor="#f0f0f0")
        c.node("UI", "Streamlit\n可视化界面", fillcolor="#e1f5fe")

    # 应用层
    with dot.subgraph(name="cluster_app") as c:
        c.attr(label="应用服务层", style="dashed", color="gray", bgcolor="#f3e5f5")
        c.node("Builder", "索引构建模块", fillcolor="#f3e5f5")
        c.node("Benchmark", "评测实验模块", fillcolor="#f3e5f5")
        c.node("Advisor", "索引选型顾问", fillcolor="#f3e5f5")
        c.node("RL", "RL 调优模块", fillcolor="#f3e5f5")

    # 核心层
    with dot.subgraph(name="cluster_core") as c:
        c.attr(label="核心索引引擎", style="dashed", color="gray", bgcolor="#e8f5e9")
        c.node("Base", "BaseIndex\n统一接口", fillcolor="#c8e6c9", shape="ellipse")
        c.node("HNSW", "HNSW\n基础索引", fillcolor="#a5d6a7")
        c.node("SIEVE", "SIEVE\n过滤检索", fillcolor="#a5d6a7")
        c.node("WST", "β-WST\n范围过滤", fillcolor="#a5d6a7")
        c.node("Filter", "Pre/Post-filter\n基线策略", fillcolor="#a5d6a7")

    # 数据层
    with dot.subgraph(name="cluster_data") as c:
        c.attr(label="数据与评测层", style="dashed", color="gray", bgcolor="#fff3e0")
        c.node("Dataset", "数据集管理\n(VectorDataset)", fillcolor="#ffe0b2")
        c.node("Eval", "评测框架\n(Evaluator)", fillcolor="#ffe0b2")
        c.node("Plot", "可视化输出\n(Plotly)", fillcolor="#ffe0b2")

    # 边
    dot.edge("UI", "Builder", label="配置参数")
    dot.edge("UI", "Benchmark", label="运行实验")
    dot.edge("UI", "Advisor", label="工作负载")
    dot.edge("UI", "RL", label="训练配置")

    dot.edge("Builder", "Base", label="调用")
    dot.edge("Benchmark", "Eval", label="调用")
    dot.edge("Advisor", "Base", label="推荐")
    dot.edge("RL", "Base", label="探索")

    dot.edge("Base", "HNSW")
    dot.edge("Base", "SIEVE")
    dot.edge("Base", "WST")
    dot.edge("Base", "Filter")

    dot.edge("Eval", "Dataset", label="加载")
    dot.edge("Eval", "Plot", label="输出")

    dot.render("docs/figures/fig_system_overview", cleanup=True)
    print("[Saved] docs/figures/fig_system_overview.png")


def draw_sieve_architecture():
    """图2: SIEVE 索引集合架构图"""
    dot = Digraph(comment="SIEVE Architecture", format="png")
    dot.attr(rankdir="LR", bgcolor="white", fontname="Microsoft YaHei")
    dot.attr("node", shape="box", style="rounded,filled", fontname="Microsoft YaHei", fontsize="11")

    dot.node("Workload", "历史工作负载\n(Predicate 频率统计)", fillcolor="#e3f2fd")
    dot.node("Budget", "内存预算\n(Budget MB)", fillcolor="#e3f2fd")
    dot.node("CostModel", "三维代价模型\n(Size × Latency × Recall)", fillcolor="#fff3e0")
    dot.node("Greedy", "贪心选择器\n(边际收益/成本)", fillcolor="#fff3e0")

    # 子索引集合
    with dot.subgraph(name="cluster_subs") as c:
        c.attr(label="索引集合", style="dashed", color="green", bgcolor="#e8f5e9")
        c.node("BaseIdx", "基础 HNSW\n(全量数据)", fillcolor="#c8e6c9")
        c.node("Sub1", "子索引-1\n(Label=A)", fillcolor="#a5d6a7")
        c.node("Sub2", "子索引-2\n(Label=B)", fillcolor="#a5d6a7")
        c.node("SubN", "子索引-N\n(Label=Z)", fillcolor="#a5d6a7")

    dot.node("Router", "查询路由器\n(代价模型选择最优子索引)", fillcolor="#fce4ec")
    dot.node("Query", "过滤查询\n(filter_label=X)", fillcolor="#f3e5f5")
    dot.node("Result", "查询结果", fillcolor="#f3e5f5")

    dot.edge("Workload", "CostModel")
    dot.edge("Budget", "Greedy")
    dot.edge("CostModel", "Greedy")
    dot.edge("Greedy", "Sub1", style="dashed")
    dot.edge("Greedy", "Sub2", style="dashed")
    dot.edge("Greedy", "SubN", style="dashed")
    dot.edge("Greedy", "BaseIdx", style="dashed")

    dot.edge("Query", "Router")
    dot.edge("Router", "Sub1", label="匹配", style="dashed")
    dot.edge("Router", "Sub2", label="匹配", style="dashed")
    dot.edge("Router", "BaseIdx", label="回退")
    dot.edge("Sub1", "Result")
    dot.edge("Sub2", "Result")
    dot.edge("BaseIdx", "Result")

    dot.render("docs/figures/fig_sieve_architecture", cleanup=True)
    print("[Saved] docs/figures/fig_sieve_architecture.png")


def draw_wst_tree():
    """图3: β-WST 树结构示意图"""
    dot = Digraph(comment="WST Tree", format="png")
    dot.attr(rankdir="TB", bgcolor="white", fontname="Microsoft YaHei")
    dot.attr("node", shape="box", style="rounded,filled", fontname="Microsoft YaHei", fontsize="11")

    # 根节点
    dot.node("Root", "Root\n[attr: 0-10000]\nHNSW(全量)", fillcolor="#ffccbc")

    # 第二层
    dot.node("N1", "Node-1\n[attr: 0-2500]\nHNSW", fillcolor="#ffe0b2")
    dot.node("N2", "Node-2\n[attr: 2500-5000]\nHNSW", fillcolor="#ffe0b2")
    dot.node("N3", "Node-3\n[attr: 5000-7500]\nHNSW", fillcolor="#ffe0b2")
    dot.node("N4", "Node-4\n[attr: 7500-10000]\nHNSW", fillcolor="#ffe0b2")

    # 叶子节点示例
    dot.node("L1", "Leaf\n[attr: 0-1250]\nHNSW", fillcolor="#fff9c4")
    dot.node("L2", "Leaf\n[attr: 1250-2500]\nHNSW", fillcolor="#fff9c4")

    dot.edge("Root", "N1")
    dot.edge("Root", "N2")
    dot.edge("Root", "N3")
    dot.edge("Root", "N4")
    dot.edge("N1", "L1")
    dot.edge("N1", "L2")

    # 查询示例
    dot.node("Q", "查询范围: [2000, 6000]", shape="ellipse", fillcolor="#e1f5fe")
    dot.edge("Q", "N1", label="部分覆盖", style="dashed", color="blue")
    dot.edge("Q", "N2", label="完全覆盖", style="dashed", color="blue")
    dot.edge("Q", "N3", label="完全覆盖", style="dashed", color="blue")

    dot.render("docs/figures/fig_wst_tree", cleanup=True)
    print("[Saved] docs/figures/fig_wst_tree.png")


def draw_advisor_flow():
    """图4: 索引选型顾问流程图"""
    dot = Digraph(comment="Advisor Flow", format="png")
    dot.attr(rankdir="LR", bgcolor="white", fontname="Microsoft YaHei")
    dot.attr("node", shape="box", style="rounded,filled", fontname="Microsoft YaHei", fontsize="11")

    dot.node("Input", "输入:\n数据集 + 工作负载", fillcolor="#e3f2fd")
    dot.node("Parse", "工作负载解析\n(过滤类型/选择度/频率)", fillcolor="#e1f5fe")
    dot.node("Classify", "分类决策\n(无过滤/标签/范围)", fillcolor="#fff3e0")
    dot.node("Heuristic", "启发式选型\n(规则推荐参数)", fillcolor="#fff3e0")
    dot.node("Profile", "离线 Profiling\n(小规模采样评测)", fillcolor="#fce4ec")
    dot.node("Output", "输出:\n推荐配置 + 预估性能", fillcolor="#e8f5e9")

    dot.edge("Input", "Parse")
    dot.edge("Parse", "Classify")
    dot.edge("Classify", "Heuristic", label=">50% 标签→SIEVE\n>50% 范围→WST\n否则→HNSW")
    dot.edge("Heuristic", "Profile", label="可选")
    dot.edge("Profile", "Output")
    dot.edge("Heuristic", "Output", label="快速模式")

    dot.render("docs/figures/fig_advisor_flow", cleanup=True)
    print("[Saved] docs/figures/fig_advisor_flow.png")


def draw_rl_architecture():
    """图5: RL 调优模块架构图"""
    dot = Digraph(comment="RL Architecture", format="png")
    dot.attr(rankdir="LR", bgcolor="white", fontname="Microsoft YaHei")
    dot.attr("node", shape="box", style="rounded,filled", fontname="Microsoft YaHei", fontsize="11")

    dot.node("Env", "IndexSelectionEnv\n(MDP环境)", fillcolor="#e3f2fd")
    dot.node("State", "状态:\n数据规模/选择度/预算/过滤类型", fillcolor="#e1f5fe")
    dot.node("Action", "动作:\n选择索引类型+参数", fillcolor="#e1f5fe")
    dot.node("Reward", "奖励:\nRecall×10 - Latency/50 - Size/Budget", fillcolor="#fff3e0")
    dot.node("Agent", "SimpleDQNAgent\n(双层Q网络)", fillcolor="#fce4ec")
    dot.node("Replay", "经验回放\n(ReplayBuffer)", fillcolor="#f3e5f5")
    dot.node("Train", "训练循环\n(目标网络更新)", fillcolor="#f3e5f5")

    dot.edge("Env", "State")
    dot.edge("State", "Agent", label="观测")
    dot.edge("Agent", "Action", label="决策")
    dot.edge("Action", "Env", label="执行")
    dot.edge("Env", "Reward", label="反馈")
    dot.edge("Reward", "Agent", label="优化")
    dot.edge("Agent", "Replay", style="dashed")
    dot.edge("Replay", "Train", style="dashed")
    dot.edge("Train", "Agent", style="dashed")

    dot.render("docs/figures/fig_rl_architecture", cleanup=True)
    print("[Saved] docs/figures/fig_rl_architecture.png")


def draw_benchmark_pipeline():
    """图6: 评测流水线流程图"""
    dot = Digraph(comment="Benchmark Pipeline", format="png")
    dot.attr(rankdir="TB", bgcolor="white", fontname="Microsoft YaHei")
    dot.attr("node", shape="box", style="rounded,filled", fontname="Microsoft YaHei", fontsize="11")

    dot.node("DS", "数据集生成\n(VectorDataset)", fillcolor="#e3f2fd")
    dot.node("GT", "Ground Truth\n(BruteForce)", fillcolor="#e1f5fe")
    dot.node("Build", "索引构建\n(build())", fillcolor="#fff3e0")
    dot.node("Query", "查询执行\n(query())", fillcolor="#fff3e0")
    dot.node("Metric", "指标计算\n(Recall/QPS/Size/Time)", fillcolor="#fce4ec")
    dot.node("Sweep", "参数扫描\n(run_sweep)", fillcolor="#f3e5f5")
    dot.node("Plot", "图表生成\n(QPS-Recall曲线)", fillcolor="#e8f5e9")

    dot.edge("DS", "GT")
    dot.edge("GT", "Build")
    dot.edge("Build", "Query")
    dot.edge("Query", "Metric")
    dot.edge("Metric", "Sweep", label="循环参数")
    dot.edge("Sweep", "Plot")

    dot.render("docs/figures/fig_benchmark_pipeline", cleanup=True)
    print("[Saved] docs/figures/fig_benchmark_pipeline.png")


def main():
    draw_system_overview()
    draw_sieve_architecture()
    draw_wst_tree()
    draw_advisor_flow()
    draw_rl_architecture()
    draw_benchmark_pipeline()
    print("\nAll architecture figures generated in docs/figures/")


if __name__ == "__main__":
    main()
