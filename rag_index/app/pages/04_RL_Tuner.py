"""
RL 调优页面 — 强化学习自动索引参数调优。
"""

import os

import numpy as np
import pandas as pd
import streamlit as st

from rag_index.benchmark import generate_synthetic_dataset
from rag_index.advisor import workload_from_predicates
from rag_index.rl_tuner import IndexSelectionEnv, SimpleDQNAgent, RLTrainer
from rag_index.app.components import (
    append_rl_history, get_rl_history,
    plot_training_curves, plot_q_value_heatmap,
    render_global_sidebar,
)

render_global_sidebar("强化学习调优")

st.title("强化学习索引调优")

# ── 参数面板（固定在主区顶部） ──
st.subheader("训练配置")
col_a, col_b, col_c = st.columns(3)
with col_a:
    n_train = st.slider("数据量", 500, 5000, 1000, step=500, key="rl_n")
    dim = st.slider("维度", 8, 128, 32, step=8, key="rl_dim")
with col_b:
    metric = st.selectbox("距离度量", ["l2", "ip", "cosine"], key="rl_metric")
    filter_type = st.selectbox("过滤类型", ["无过滤", "标签等值", "数值范围"], key="rl_filter")
with col_c:
    budget_mb = st.slider("预算 (MB)", 10, 200, 50, key="rl_budget")
    episodes = st.slider("训练轮数", 10, 500, 100, step=10)

batch_size = st.slider("批次大小", 4, 64, 16, step=4)

if filter_type == "标签等值":
    profile = workload_from_predicates([2] * 30 + [5] * 20, predicate_type="label", n_elements=n_train)
elif filter_type == "数值范围":
    profile = workload_from_predicates([], predicate_type="range", n_elements=n_train)
    profile.filter_types = {"range": 50}
    profile.total_queries = 50
else:
    profile = workload_from_predicates([], predicate_type="none", n_elements=n_train)

# ── 模型管理 ──
with st.expander("模型管理"):
    model_dir = "models"
    os.makedirs(model_dir, exist_ok=True)
    existing_models = [f for f in os.listdir(model_dir) if f.endswith(".npz")]
    if existing_models:
        selected_model = st.selectbox("加载历史模型", ["（新训练）"] + existing_models)
        if selected_model and selected_model != "（新训练）" and st.button("加载模型"):
            st.session_state["load_model_path"] = os.path.join(model_dir, selected_model)
            st.success(f"将在训练前加载：{selected_model}")
    else:
        st.caption("暂无已保存的模型")

run_btn = st.button("开始训练", type="primary")

# ── 训练区域 ──
if run_btn:
    try:
        ds = generate_synthetic_dataset(
            name="rl_ds", n_train=n_train, n_test=100, dim=dim, metric=metric,
            n_labels=5, num_attr_range=(0.0, 1000.0), seed=42,
        )
        env = IndexSelectionEnv(ds, profile, budget_mb=budget_mb, sample_n=min(n_train, 500), sample_q=30)

        agent = SimpleDQNAgent(env.state_dim, env.n_actions)
        trainer = RLTrainer(env, agent=agent)
        if st.session_state.get("load_model_path"):
            trainer.load(st.session_state["load_model_path"])
            st.info(f"已加载模型：{st.session_state['load_model_path']}")

        progress = st.progress(0)
        status = st.empty()
        chart_placeholder = st.empty()
        history = []

        for ep in range(1, episodes + 1):
            record_list = trainer.train(episodes=1, batch_size=batch_size, log_interval=9999)
            if not record_list:
                continue
            history.extend(record_list)
            progress.progress(ep / episodes)
            last = record_list[0]
            status.text(
                f"第 {ep}/{episodes} 轮 | Epsilon：{last['epsilon']:.3f} | "
                f"奖励：{last['reward']:.2f} | 损失：{last.get('loss', 'N/A')}"
            )

            if ep % 10 == 0 or ep == episodes:
                fig = plot_training_curves(history)
                chart_placeholder.plotly_chart(fig, use_container_width=True)

        progress.empty()
        st.success("训练完成")
        append_rl_history({
            "episodes": episodes,
            "final_epsilon": history[-1]["epsilon"] if history else 0,
            "final_reward": history[-1]["reward"] if history else 0,
            "history": history,
        })

        # ── 评估 ──
        eval_result = trainer.evaluate(n_trials=10)
        st.subheader("评估结果（贪婪策略）")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("平均奖励", f"{eval_result['avg_reward']:.2f}")
        col2.metric("平均召回率", f"{eval_result['avg_recall']:.3f}")
        col3.metric("平均延迟", f"{eval_result['avg_latency_ms']:.2f}ms")
        col4.metric("平均大小", f"{eval_result['avg_size_mb']:.2f}MB")

        st.info(f"最佳配置：{eval_result['best_config']} | 最佳奖励：{eval_result['best_reward']:.2f}")

        # ── Q 值热力图 ──
        st.subheader("Q 值分布")
        n_sample_states = min(20, len(env.ACTION_SPACE) * 3)
        sample_states = []
        state_labels = []
        for i in range(n_sample_states):
            state = env.reset()
            sample_states.append(state)
            sel = state[0] if len(state) > 0 else 0
            state_labels.append(f"S{i}(选择度={sel:.2f})")

        if sample_states:
            q_matrix = np.vstack([trainer.agent.q_net.forward(s.reshape(1, -1))[0] for s in sample_states])
            action_labels = [f"A{i}:{env.ACTION_SPACE[i]['name'][:8]}" for i in range(env.n_actions)]
            fig_q = plot_q_value_heatmap(q_matrix, state_labels=state_labels, action_labels=action_labels)
            st.plotly_chart(fig_q, use_container_width=True)

        # ── 保存模型 ──
        save_path = os.path.join(model_dir, f"rl_agent_{int(np.random.randint(10000))}.npz")
        trainer.save(save_path)
        st.info(f"模型已保存至：{save_path}")
    except Exception as e:
        st.error(f"训练失败：{e}")

# ── 训练历史 ──
rl_history = get_rl_history()
if rl_history:
    st.subheader("训练历史")
    hist_df = pd.DataFrame([
        {
            "训练轮数": h.get("episodes", "-"),
            "最终 Epsilon": f"{h.get('final_epsilon', 0):.3f}",
            "最终奖励": f"{h.get('final_reward', 0):.2f}",
        }
        for h in rl_history[-10:]
    ])
    st.dataframe(hist_df, use_container_width=True, hide_index=True)
