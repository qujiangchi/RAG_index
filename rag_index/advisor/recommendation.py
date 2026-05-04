"""
推荐结果格式化与解释。
"""

from rag_index.advisor.heuristic_selector import IndexRecommendation


def format_recommendation(rec: IndexRecommendation) -> str:
    """将推荐结果格式化为可读文本。"""
    lines = [
        f"=== 索引选型推荐 ===",
        f"推荐算法: {rec.recommended_index}",
        f"推荐理由: {rec.reason}",
        f"",
        f"建议参数:",
    ]
    for k, v in rec.params.items():
        lines.append(f"  {k}: {v}")
    lines.extend([
        f"",
        f"预估性能:",
        f"  Recall:     {rec.estimated_recall:.3f}",
        f"  QPS:        {rec.estimated_qps:.1f}",
        f"  Size:       {rec.estimated_size_mb:.2f} MB",
        f"  Build Time: {rec.estimated_build_time_sec:.3f} sec",
    ])
    return "\n".join(lines)


def recommendation_to_dict(rec: IndexRecommendation) -> dict:
    return {
        "recommended_index": rec.recommended_index,
        "reason": rec.reason,
        "params": rec.params,
        "estimated_recall": rec.estimated_recall,
        "estimated_qps": rec.estimated_qps,
        "estimated_size_mb": rec.estimated_size_mb,
        "estimated_build_time_sec": rec.estimated_build_time_sec,
    }
