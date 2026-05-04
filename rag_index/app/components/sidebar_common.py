"""
统一侧边栏组件。

所有子页面调用 render_global_sidebar()，确保侧边栏内容完全一致。
参数控件不再放入侧边栏，全部移至主内容区顶部固定布局。
"""

import streamlit as st

from rag_index.app.components import get_state


def render_global_sidebar(current_page: str = "") -> None:
    """渲染统一的侧边栏，所有子页面必须调用。"""
    st.sidebar.title("RAGVectorHub")
    st.sidebar.markdown("---")

    if current_page:
        st.sidebar.markdown(f"**当前页面**：{current_page}")

    # 数据集状态展示（只读，避免各页面参数不一致）
    st.sidebar.markdown("**系统状态**")
    ds = get_state("dataset")
    alg = get_state("algorithm")
    if ds is not None:
        st.sidebar.markdown(f"- 索引算法：{alg or '未构建'}")
        st.sidebar.markdown(f"- 数据规模：{len(ds.train):,}")
        st.sidebar.markdown(f"- 向量维度：{ds.train.shape[1]}")
    else:
        st.sidebar.markdown("- 索引状态：未构建")
        st.sidebar.markdown("- 请先在「索引构建」页面生成索引")

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "使用左侧导航菜单切换功能页面。各页面的参数配置已移至主内容区顶部。"
    )
