"""
索引构建页面 — 支持构建、结构可视化与单点查询测试。
"""

import numpy as np
import pandas as pd
import streamlit as st

from rag_index.core import HNSWIndex, SieveCollection, WSTIndex
from rag_index.benchmark import generate_synthetic_dataset
from rag_index.app.components import (
    get_state, set_state, save_snapshot, get_snapshots,
    metric_cards, plot_wst_tree_distribution, plot_sieve_subindexes,
    render_global_sidebar,
)

render_global_sidebar("索引构建")

st.title("索引构建")

# ── 参数面板（固定在主区顶部） ──
st.subheader("构建配置")
col_a, col_b, col_c = st.columns(3)
with col_a:
    st.markdown("**数据集**")
    n_train = st.slider("训练数据量", 1000, 50000, 5000, step=1000, label_visibility="collapsed")
    n_test = st.slider("测试查询数", 100, 2000, 500, step=100, label_visibility="collapsed")
with col_b:
    st.markdown("**向量**")
    dim = st.slider("向量维度", 8, 512, 64, step=8, label_visibility="collapsed")
    metric = st.selectbox("距离度量", ["l2", "ip", "cosine"], label_visibility="collapsed")
with col_c:
    st.markdown("**索引算法**")
    algorithm = st.selectbox("选择算法", ["HNSW", "SIEVE", "WST"], label_visibility="collapsed")

col_d, col_e, col_f = st.columns(3)
with col_d:
    M = st.slider("M（邻居数）", 4, 64, 16)
with col_e:
    ef_construction = st.slider("构造参数 ef_construction", 10, 500, 200)
with col_f:
    ef_search = st.slider("搜索参数 ef_search", 10, 500, 50)

build_clicked = st.button("生成数据并构建索引", type="primary")

# ── 配置快照 ──
with st.expander("配置快照"):
    snap_col1, snap_col2 = st.columns(2)
    with snap_col1:
        snapshot_name = st.text_input("快照名称", value=f"{algorithm}_{n_train}")
        if st.button("保存当前配置"):
            save_snapshot(snapshot_name, {
                "algorithm": algorithm, "n_train": n_train, "n_test": n_test,
                "dim": dim, "metric": metric, "M": M,
                "ef_construction": ef_construction, "ef_search": ef_search,
            })
            st.success(f"快照「{snapshot_name}」已保存")
    with snap_col2:
        snapshots = get_snapshots()
        if snapshots:
            selected_snap = st.selectbox("加载快照", list(snapshots.keys()))
            if st.button("加载"):
                st.info("请根据快照内容手动调整上方参数。")
        else:
            st.caption("暂无已保存的快照")

# ── 构建逻辑 ──
if build_clicked:
    try:
        with st.spinner("正在生成数据集..."):
            ds = generate_synthetic_dataset(
                name="builder_ds",
                n_train=n_train, n_test=n_test, dim=dim, metric=metric,
                n_labels=10, num_attr_range=(0.0, 1000.0), seed=42,
            )

        progress = st.progress(0)
        status = st.empty()
        status.info("正在构建索引...")

        if algorithm == "HNSW":
            idx = HNSWIndex(dim=dim, metric=metric, M=M, ef_construction=ef_construction, ef_search=ef_search)
            idx.build(ds.train, labels=ds.train_labels, num_attrs=ds.train_num_attrs)
        elif algorithm == "SIEVE":
            wp = [int(v) for v in np.unique(ds.train_labels)[:5] for _ in range(20)]
            idx = SieveCollection(dim=dim, metric=metric, M=M, ef_construction=ef_construction, ef_search=ef_search)
            idx.build(ds.train, labels=ds.train_labels, workload_predicates=wp, budget_mb=100.0, target_recall=0.90)
        elif algorithm == "WST":
            idx = WSTIndex(dim=dim, metric=metric, M=M, ef_construction=ef_construction, ef_search=ef_search)
            idx.build(ds.train, num_attrs=ds.train_num_attrs, beta=2, min_leaf_size=max(100, n_train // 50))
        else:
            st.error("未知算法")
            st.stop()

        progress.progress(100)
        status.empty()
        st.success("索引构建完成")

        stats = idx.get_stats()
        metric_cards(stats)

        if algorithm == "SIEVE":
            st.info(
                f"子索引数量：{stats.get('num_sub_indexes', 0)} | "
                f"预算：{stats.get('budget_mb', 0):.1f} MB | "
                f"总大小：{stats.get('total_size_mb', 0):.2f} MB"
            )
        if algorithm == "WST":
            st.info(
                f"树节点数：{stats.get('num_nodes', 0)} | "
                f"β：{stats.get('beta', 2)} | "
                f"策略：{stats.get('strategy', 'tree_search')}"
            )

        set_state("index", idx)
        set_state("dataset", ds)
        set_state("algorithm", algorithm)

        # ── 索引结构可视化 ──
        st.subheader("索引结构可视化")
        if algorithm == "SIEVE" and hasattr(idx, "sub_indexes"):
            fig = plot_sieve_subindexes(idx.sub_indexes)
            st.plotly_chart(fig, use_container_width=True)
        elif algorithm == "WST" and hasattr(idx, "root"):
            c1, c2 = st.columns(2)
            with c1:
                fig_tree = plot_wst_tree_distribution(idx.root)
                st.plotly_chart(fig_tree, use_container_width=True)
            with c2:
                def tree_stats(node, depth=0):
                    if not node:
                        return []
                    info = {
                        "深度": depth,
                        "属性范围": f"[{node.attr_low:.1f}, {node.attr_high:.1f})",
                        "数据量": node.r - node.l,
                        "是否叶子": not node.children,
                    }
                    rows = [info]
                    for c in node.children:
                        rows.extend(tree_stats(c, depth + 1))
                    return rows
                rows = tree_stats(idx.root)
                if rows:
                    df_tree = pd.DataFrame(rows)
                    st.dataframe(df_tree, use_container_width=True, hide_index=True)
    except Exception as e:
        st.error(f"构建失败：{e}")

# ── 单点查询测试 ──
st.subheader("单点查询测试")
idx = get_state("index")
ds = get_state("dataset")
alg = get_state("algorithm")

if idx is None or ds is None:
    st.info("请先在上方配置参数并构建索引")
else:
    st.caption(f"当前索引：{alg} | 数据量：{len(ds.train):,} | 维度：{ds.train.shape[1]}")

    query_tab, filter_tab = st.tabs(["无过滤查询", "过滤查询"])

    with query_tab:
        c1, c2 = st.columns([1, 3])
        with c1:
            query_source = st.radio("查询来源", ["随机采样", "指定向量 ID"])
            k = st.slider("Top-K", 1, 50, 10, key="query_k")
            if query_source == "随机采样":
                if st.button("随机采样"):
                    if len(ds.test) > 0:
                        st.session_state["query_idx"] = int(np.random.randint(0, len(ds.test)))
                    else:
                        st.warning("测试查询集为空")
            else:
                if len(ds.test) > 0:
                    st.session_state["query_idx"] = st.number_input("向量 ID", 0, len(ds.test) - 1, 0)
                else:
                    st.warning("测试查询集为空")

        query_idx = st.session_state.get("query_idx", 0)
        if 0 <= query_idx < len(ds.test):
            q = ds.test[query_idx]
            try:
                with st.spinner("正在查询..."):
                    pred, dists = idx.query(q.reshape(1, -1), k=k)
                with c2:
                    results = []
                    for rank, (pid, d) in enumerate(zip(pred[0], dists[0])):
                        if pid < 0:
                            continue
                        row = {"排名": rank + 1, "向量 ID": int(pid), "距离": float(d)}
                        if ds.train_labels is not None and pid < len(ds.train_labels):
                            row["标签"] = int(ds.train_labels[pid])
                        if ds.train_num_attrs is not None and pid < len(ds.train_num_attrs):
                            row["属性值"] = float(ds.train_num_attrs[pid])
                        results.append(row)
                    if results:
                        st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)
                    else:
                        st.info("未返回有效结果")
            except Exception as e:
                st.error(f"查询失败：{e}")

    with filter_tab:
        c1, c2 = st.columns([1, 3])
        with c1:
            filter_k = st.slider("Top-K", 1, 50, 10, key="filter_k")
            if ds.train_labels is not None and alg in ("HNSW", "SIEVE"):
                unique_labels = sorted(np.unique(ds.train_labels).tolist()) if len(ds.train_labels) > 0 else []
                if unique_labels:
                    filter_label = st.selectbox("过滤标签", unique_labels)
                    if st.button("执行标签过滤查询"):
                        if len(ds.test) > 0:
                            q = ds.test[0]
                            try:
                                with st.spinner("正在查询..."):
                                    pred, dists = idx.query(q.reshape(1, -1), k=filter_k, filter_label=int(filter_label))
                                with c2:
                                    results = []
                                    for rank, (pid, d) in enumerate(zip(pred[0], dists[0])):
                                        if pid < 0:
                                            continue
                                        row = {"排名": rank + 1, "向量 ID": int(pid), "距离": float(d)}
                                        if ds.train_labels is not None and pid < len(ds.train_labels):
                                            row["标签"] = int(ds.train_labels[pid])
                                        results.append(row)
                                    if results:
                                        st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)
                                    else:
                                        st.info("未返回有效结果")
                            except Exception as e:
                                st.error(f"过滤查询失败：{e}")
                        else:
                            st.warning("测试查询集为空")
                else:
                    st.warning("数据集中无标签信息")
            elif ds.train_num_attrs is not None and alg == "WST" and len(ds.train_num_attrs) > 0:
                attr_min = float(ds.train_num_attrs.min())
                attr_max = float(ds.train_num_attrs.max())
                low = st.number_input("范围下限", attr_min, attr_max, float(np.percentile(ds.train_num_attrs, 25)))
                high = st.number_input("范围上限", attr_min, attr_max, float(np.percentile(ds.train_num_attrs, 75)))
                strategy = st.selectbox("查询策略", ["tree_search", "optimized_postfiltering"])
                if st.button("执行范围过滤查询"):
                    if len(ds.test) > 0:
                        q = ds.test[0]
                        try:
                            with st.spinner("正在查询..."):
                                pred, dists = idx.query(q.reshape(1, -1), k=filter_k, range_filter=(low, high), strategy=strategy)
                            with c2:
                                results = []
                                for rank, (pid, d) in enumerate(zip(pred[0], dists[0])):
                                    if pid < 0:
                                        continue
                                    row = {"排名": rank + 1, "向量 ID": int(pid), "距离": float(d)}
                                    if ds.train_num_attrs is not None and pid < len(ds.train_num_attrs):
                                        row["属性值"] = float(ds.train_num_attrs[pid])
                                    results.append(row)
                                if results:
                                    st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)
                                else:
                                    st.info("未返回有效结果")
                        except Exception as e:
                            st.error(f"范围查询失败：{e}")
                    else:
                        st.warning("测试查询集为空")
            else:
                st.warning("当前数据集或算法不支持过滤查询")
