"""
工作负载解析与特征提取。
"""

import numpy as np
from typing import List, Callable, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field
from collections import Counter


@dataclass
class WorkloadProfile:
    """工作负载特征摘要。"""
    total_queries: int = 0
    filter_types: Dict[str, int] = field(default_factory=dict)  # "none", "label_eq", "range" 等
    predicate_freq: Dict[Any, int] = field(default_factory=dict)  # 对于标签等值：标签值频率
    selectivity_hist: List[float] = field(default_factory=list)  # 各查询的选择度列表
    avg_selectivity: float = 0.0
    max_selectivity: float = 0.0
    min_selectivity: float = 0.0
    num_attr_range: Optional[Tuple[float, float]] = None  # 数值属性的全局范围


def parse_workload(
    filter_fns: List[Callable[[int], bool]],
    labels: Optional[np.ndarray] = None,
    num_attrs: Optional[np.ndarray] = None,
    n_elements: int = 0,
) -> WorkloadProfile:
    """
    从历史查询的过滤函数列表中提取工作负载特征。

    Parameters
    ----------
    filter_fns : list[callable]
        历史查询的过滤函数。
    labels : np.ndarray, optional
        训练数据的离散标签。
    num_attrs : np.ndarray, optional
        训练数据的数值属性。
    n_elements : int
        训练数据总量。
    """
    profile = WorkloadProfile(total_queries=len(filter_fns))
    selectivities = []
    pred_counter = Counter()

    for fn in filter_fns:
        valid_count = sum(1 for i in range(n_elements) if fn(i))
        sel = valid_count / n_elements if n_elements > 0 else 0.0
        selectivities.append(sel)

        # 尝试识别 predicate 类型和值
        if labels is not None:
            matched_labels = set()
            for i in range(min(n_elements, 200)):  # 采样识别
                if fn(i):
                    matched_labels.add(int(labels[i]))
            if len(matched_labels) == 1:
                profile.filter_types["label_eq"] = profile.filter_types.get("label_eq", 0) + 1
                pred_counter.update([list(matched_labels)[0]])
            elif len(matched_labels) > 1:
                profile.filter_types["label_multi"] = profile.filter_types.get("label_multi", 0) + 1
            else:
                profile.filter_types["unknown"] = profile.filter_types.get("unknown", 0) + 1
        elif num_attrs is not None:
            matched = [num_attrs[i] for i in range(min(n_elements, 200)) if fn(i)]
            if len(matched) > 0:
                profile.filter_types["range"] = profile.filter_types.get("range", 0) + 1
            else:
                profile.filter_types["none"] = profile.filter_types.get("none", 0) + 1
        else:
            profile.filter_types["none"] = profile.filter_types.get("none", 0) + 1

    profile.selectivity_hist = selectivities
    if selectivities:
        profile.avg_selectivity = float(np.mean(selectivities))
        profile.min_selectivity = float(np.min(selectivities))
        profile.max_selectivity = float(np.max(selectivities))
    profile.predicate_freq = dict(pred_counter)
    return profile


def workload_from_predicates(
    predicates: List[Any],
    predicate_type: str = "label",
    n_elements: int = 0,
) -> WorkloadProfile:
    """
    从已知的 predicate 值列表快速构造工作负载特征。
    """
    profile = WorkloadProfile(total_queries=len(predicates))
    profile.filter_types[predicate_type] = len(predicates)
    profile.predicate_freq = dict(Counter(predicates))
    # 估算选择度：假设均匀分布
    if predicate_type == "label" and n_elements > 0:
        n_labels = len(profile.predicate_freq)
        est_sel = 1.0 / max(n_labels, 1)
        profile.avg_selectivity = est_sel
        profile.min_selectivity = est_sel
        profile.max_selectivity = est_sel
    return profile
