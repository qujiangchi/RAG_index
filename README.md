# 面向 RAG 场景的智能向量索引评测与选型系统

## 项目简介

本项目是一套面向 RAG（检索增强生成）场景的**统一向量索引评测与选型系统**，集成了 HNSW 基础索引、两种混合检索（标签过滤 + 范围过滤）、工作负载感知的索引选型顾问、简化 RL 调优，以及一键部署的交互式 Streamlit Web 可视化界面。

## 系统架构

```
rag_index/
├── core/            # 核心索引引擎（HNSW、SIEVE、β-WST、基线策略）
├── benchmark/       # 标准化评测框架
├── advisor/         # 索引选型顾问
├── rl_tuner/        # 强化学习调优（简化 SWIRL）
├── app/             # Streamlit 可视化界面
├── experiments/     # 实验脚本
├── data/            # 数据集
├── results/         # 实验结果
└── tests/           # 单元测试
```

## 快速开始

### 1. 安装依赖

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 运行测试

```bash
pytest tests/
```

### 3. 启动可视化界面

```bash
streamlit run rag_index/app/main.py
```

### 4. 运行实验

```bash
python -m rag_index.experiments.run_sweep --config experiments/configs/basic.yaml
```

## 核心能力

- **HNSW 基础索引**：基于 hnswlib 的高性能向量检索
- **SIEVE 过滤检索**：工作负载感知的索引集合，支持任意标签过滤谓词
- **β-WST 范围过滤**：窗口搜索树结构，支持数值范围过滤（时间/价格等）
- **索引选型顾问**：基于代价模型的启发式索引推荐
- **RL 调优**：简化 PPO 实现动态索引配置推荐
- **可视化评测**：一键部署的 Streamlit 交互式界面

## 创新点

1. **统一混合检索框架**：在单一 Python 框架中同时支持标签过滤（SIEVE 思想）和范围过滤（WST 思想）
2. **轻量级工作负载感知顾问**：面向向量索引的简化代价模型，毫秒级配置推荐
3. **一键式交互评测平台**：全流程可视化系统，显著降低向量索引研究门槛

## 参考文献

- Malkov & Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", 2020
- Aumüller et al., "ANN-Benchmarks: A Benchmarking Tool for Approximate Nearest Neighbor Algorithms", 2020
- Li et al., "SIEVE: Effective Filtered Vector Search with Collection of Indexes", PVLDB 2025
- Engels et al., "Approximate Nearest Neighbor Search with Window Filters", 2024
- Kossmann et al., "Magic Mirror in my Hand, Which is the Best in the Land?", PVLDB 2020
- Kossmann et al., "SWIRL: Selection of Workload-aware Indexes using Reinforcement Learning", EDBT 2022
