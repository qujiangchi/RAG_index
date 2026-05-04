"""
统一 Session State 管理器。

通过 st.session_state["rag_hub"] 作为根命名空间，
避免与其他 Streamlit 应用冲突。
"""

import os
import json
from datetime import datetime
from typing import Any, Dict, List, Optional

import streamlit as st


_STATE_KEY = "rag_hub"


def _ensure_state():
    if _STATE_KEY not in st.session_state:
        st.session_state[_STATE_KEY] = {
            "index": None,
            "dataset": None,
            "algorithm": None,
            "experiment_results": [],
            "config_snapshots": {},
            "recommendation_history": [],
            "rl_training_history": [],
        }


def get_state(key: str, default: Any = None) -> Any:
    _ensure_state()
    return st.session_state[_STATE_KEY].get(key, default)


def set_state(key: str, value: Any) -> None:
    _ensure_state()
    st.session_state[_STATE_KEY][key] = value


def append_experiment(result: Dict[str, Any]) -> None:
    _ensure_state()
    result["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state[_STATE_KEY]["experiment_results"].append(result)


def get_experiments() -> List[Dict[str, Any]]:
    _ensure_state()
    return list(st.session_state[_STATE_KEY]["experiment_results"])


def clear_experiments() -> None:
    _ensure_state()
    st.session_state[_STATE_KEY]["experiment_results"] = []


def save_snapshot(name: str, config: Dict[str, Any]) -> None:
    _ensure_state()
    st.session_state[_STATE_KEY]["config_snapshots"][name] = {
        "config": config,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def get_snapshots() -> Dict[str, Any]:
    _ensure_state()
    return dict(st.session_state[_STATE_KEY]["config_snapshots"])


def append_recommendation(rec: Dict[str, Any]) -> None:
    _ensure_state()
    rec["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state[_STATE_KEY]["recommendation_history"].append(rec)


def get_recommendation_history() -> List[Dict[str, Any]]:
    _ensure_state()
    return list(st.session_state[_STATE_KEY]["recommendation_history"])


def append_rl_history(record: Dict[str, Any]) -> None:
    _ensure_state()
    st.session_state[_STATE_KEY]["rl_training_history"].append(record)


def get_rl_history() -> List[Dict[str, Any]]:
    _ensure_state()
    return list(st.session_state[_STATE_KEY]["rl_training_history"])


def scan_results_dir(result_dir: str = "results") -> List[Dict[str, Any]]:
    """扫描 results/ 目录，返回所有 JSON 实验文件的摘要。"""
    files = []
    if not os.path.exists(result_dir):
        return files
    for fname in sorted(os.listdir(result_dir)):
        if not fname.endswith(".json"):
            continue
        path = os.path.join(result_dir, fname)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list) and len(data) > 0:
                files.append({
                    "filename": fname,
                    "path": path,
                    "algorithm_count": len(set(r.get("algorithm", "") for r in data)),
                    "record_count": len(data),
                    "modified": datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%d %H:%M"),
                    "top_recall": max(r.get("recall", 0) for r in data),
                    "top_qps": max(r.get("qps", 0) for r in data),
                })
        except Exception:
            continue
    return files


def get_system_summary() -> Dict[str, Any]:
    """返回系统仪表盘所需的摘要信息。"""
    _ensure_state()
    state = st.session_state[_STATE_KEY]
    disk_results = scan_results_dir()
    return {
        "has_index": state.get("index") is not None,
        "algorithm": state.get("algorithm", "-"),
        "experiment_count": len(state.get("experiment_results", [])),
        "snapshot_count": len(state.get("config_snapshots", {})),
        "disk_result_count": len(disk_results),
        "last_experiment": state["experiment_results"][-1]["timestamp"] if state.get("experiment_results") else "无",
    }
