from setuptools import setup, find_packages

setup(
    name="rag_index",
    version="0.1.0",
    description="面向 RAG 场景的智能向量索引评测与选型系统",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "hnswlib>=0.8.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scipy>=1.10.0",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.7.0",
        "plotly>=5.15.0",
        "streamlit>=1.28.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "stable-baselines3>=2.0.0",
        "gymnasium>=0.29.0",
    ],
)
