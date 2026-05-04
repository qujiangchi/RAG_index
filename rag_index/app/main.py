"""
Streamlit 主入口 — 系统仪表盘。
"""

import streamlit as st

st.set_page_config(
    page_title="RAG 向量索引评测系统",
    page_icon=":material/search:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 1.5rem; }
</style>
""", unsafe_allow_html=True)

from rag_index.app.components import (
    get_system_summary, scan_results_dir,
    system_kpi_cards, experiment_summary_cards,
)

st.sidebar.title("RAGVectorHub")
st.sidebar.markdown("---")
st.sidebar.markdown(
    "使用左侧导航菜单切换功能页面。"
    "所有参数控制已移至主内容区顶部。"
)

st.title("面向 RAG 场景的智能向量索引评测与选型系统")

# ── 顶部 KPI 卡片 ──
st.subheader("系统概览")
summary = get_system_summary()
system_kpi_cards(summary)

st.markdown("---")

# ── 最近实验 ──
st.subheader("最近实验结果")
disk_results = scan_results_dir()
if disk_results:
    import pandas as pd
    df_summary = pd.DataFrame(disk_results)
    df_summary = df_summary.rename(columns={
        "filename": "文件名",
        "algorithm_count": "算法数",
        "record_count": "记录数",
        "modified": "修改时间",
        "top_recall": "最高召回率",
        "top_qps": "最高 QPS",
    })
    st.dataframe(
        df_summary[["文件名", "算法数", "记录数", "最高召回率", "最高 QPS", "修改时间"]],
        use_container_width=True, hide_index=True,
    )

    latest = disk_results[-1]
    try:
        import json
        with open(latest["path"], "r", encoding="utf-8") as f:
            data = json.load(f)
        if data:
            df_latest = pd.DataFrame(data)
            st.subheader(f"最新实验概览（{latest['filename']}）")
            experiment_summary_cards(df_latest)
    except Exception:
        pass
else:
    st.info("暂无实验结果，请先运行评测实验。")

st.markdown("---")

# ── 系统状态 ──
st.subheader("系统状态")
status_col1, status_col2 = st.columns(2)
with status_col1:
    st.markdown("**内存状态**")
    st.markdown(f"- 已构建索引：{'是' if summary['has_index'] else '否'}（{summary['algorithm']}）")
    st.markdown(f"- 内存实验记录：{summary['experiment_count']} 条")
    st.markdown(f"- 配置快照：{summary['snapshot_count']} 个")
with status_col2:
    st.markdown("**快捷操作**")
    if st.button("清除内存实验记录"):
        from rag_index.app.components import clear_experiments
        clear_experiments()
        st.rerun()
    if st.button("刷新磁盘结果"):
        st.rerun()
