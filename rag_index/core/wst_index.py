"""
β-WST（β-Window Search Tree）简化实现。

基于 Engels et al., 2024 的论文思想：
1. 数据按数值属性排序。
2. 构建 β 叉树，每个节点覆盖一个属性范围。
3. 每个节点内部维护一个 hnswlib 子索引。
4. 范围查询分解为 O(log_β n) 个不相交节点，分别查询后合并 Top-K。

本实现支持两种查询策略：
- tree_search: 标准 WST 分解查询。
- optimized_postfiltering: 找到最小包含节点，在其上超取后过滤。
"""

import time
import numpy as np
from typing import Optional, Callable, Tuple, Dict, List, Any

from .base_index import BaseIndex
from .hnsw_engine import HNSWIndex


class WSTNode:
    """WST 树节点。"""
    def __init__(self, l: int, r: int, attr_low: float, attr_high: float):
        self.l = l  # 数据索引左边界（含）
        self.r = r  # 数据索引右边界（不含）
        self.attr_low = attr_low
        self.attr_high = attr_high
        self.children: List["WSTNode"] = []
        self.index: Optional[HNSWIndex] = None
        self.data_indices: Optional[np.ndarray] = None  # 映射回原始数据索引
        self.is_leaf = True

    def __repr__(self):
        return f"WSTNode([{self.l},{self.r}), attr=[{self.attr_low:.2f},{self.attr_high:.2f}), leaf={self.is_leaf})"


class WSTIndex(BaseIndex):
    """
    β-Window Search Tree 索引。

    额外 build 参数:
        beta : int, default 2
            树的分叉因子。
        min_leaf_size : int, default 100
            叶子节点最小数据量。
        strategy : str, default "tree_search"
            查询策略："tree_search" 或 "optimized_postfiltering"。
    """

    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        name: str = "wst",
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        num_threads: int = -1,
    ) -> None:
        super().__init__(dim, metric, name)
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.num_threads = num_threads

        self.beta = 2
        self.min_leaf_size = 100
        self.strategy = "tree_search"
        self.root: Optional[WSTNode] = None
        self.sorted_data: Optional[np.ndarray] = None
        self.sorted_attrs: Optional[np.ndarray] = None
        self.sorted_original_indices: Optional[np.ndarray] = None
        self._build_time_sec = 0.0

    def build(
        self,
        data: np.ndarray,
        labels: Optional[np.ndarray] = None,
        num_attrs: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> None:
        if num_attrs is None:
            raise ValueError("WSTIndex requires num_attrs for range filtering.")

        t0_total = time.perf_counter()
        data = np.asarray(data, dtype=np.float32)
        num_attrs = np.asarray(num_attrs, dtype=np.float32)
        self.num_elements = data.shape[0]

        self.beta = kwargs.get("beta", 2)
        self.min_leaf_size = kwargs.get("min_leaf_size", 100)
        self.strategy = kwargs.get("strategy", "tree_search")

        # 按数值属性排序
        sort_order = np.argsort(num_attrs)
        self.sorted_data = data[sort_order]
        self.sorted_attrs = num_attrs[sort_order]
        self.sorted_original_indices = sort_order

        # 递归构建树
        self.root = self._build_tree(0, self.num_elements, self.sorted_attrs[0], self.sorted_attrs[-1])
        self._build_node_indexes(self.root)

        self._build_time_sec = time.perf_counter() - t0_total
        self.is_built = True

    def _build_tree(self, l: int, r: int, attr_low: float, attr_high: float) -> WSTNode:
        """递归构建 β 叉树。"""
        node = WSTNode(l, r, attr_low, attr_high)
        size = r - l
        if size <= self.min_leaf_size:
            node.is_leaf = True
            return node

        # 尝试分成 beta 份
        # 如果每份太小，就不分割
        if size < self.beta * self.min_leaf_size:
            node.is_leaf = True
            return node

        node.is_leaf = False
        step = size / self.beta
        for b in range(self.beta):
            child_l = int(l + b * step)
            child_r = int(l + (b + 1) * step) if b < self.beta - 1 else r
            child_low = self.sorted_attrs[child_l]
            child_high = self.sorted_attrs[child_r - 1]
            child = self._build_tree(child_l, child_r, child_low, child_high)
            node.children.append(child)
        return node

    def _build_node_indexes(self, node: WSTNode) -> None:
        """为每个叶子或内部节点构建 hnswlib 索引。"""
        if node is None:
            return
        sub_data = self.sorted_data[node.l:node.r]
        node.data_indices = self.sorted_original_indices[node.l:node.r]
        if sub_data.shape[0] > 0:
            idx = HNSWIndex(
                dim=self.dim,
                metric=self.metric,
                name=f"wst_node_{node.l}_{node.r}",
                M=max(4, min(self.M, 16)),
                ef_construction=self.ef_construction,
                ef_search=self.ef_search,
                num_threads=1,
            )
            idx.build(sub_data)
            node.index = idx
        for child in node.children:
            self._build_node_indexes(child)

    def _find_covering_nodes(self, node: WSTNode, low: float, high: float) -> List[WSTNode]:
        """
        找到覆盖 [low, high] 的最小不相交节点集合。
        标准 segment tree 范围查询分解。
        """
        if node is None or node.r <= node.l:
            return []
        # 当前节点范围完全在查询范围外
        if node.attr_high < low or node.attr_low > high:
            return []
        # 当前节点范围完全被包含
        if low <= node.attr_low and node.attr_high <= high:
            return [node]
        # 叶子节点且部分重叠：直接包含（由 post-filtering 保证正确性）
        if node.is_leaf:
            return [node]
        # 递归到子节点
        result = []
        for child in node.children:
            result.extend(self._find_covering_nodes(child, low, high))
        return result

    def _find_smallest_containing_node(self, node: WSTNode, low: float, high: float) -> Optional[WSTNode]:
        """
        找到最小（范围最小）的完全包含 [low, high] 的节点。
        用于 optimized postfiltering。
        """
        if node is None or node.r <= node.l:
            return None
        if node.attr_low > low or node.attr_high < high:
            return None  # 不完全包含
        # 当前节点完全包含，尝试找更小的子节点
        best = node
        for child in node.children:
            candidate = self._find_smallest_containing_node(child, low, high)
            if candidate is not None:
                if (candidate.r - candidate.l) < (best.r - best.l):
                    best = candidate
        return best

    def query(
        self,
        q: np.ndarray,
        k: int = 10,
        filter_fn: Optional[Callable[[int], bool]] = None,
        **kwargs: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not self.is_built or self.root is None:
            raise RuntimeError("WSTIndex not built yet.")

        # 从 kwargs 提取范围过滤参数
        range_filter = kwargs.get("range_filter", None)
        strategy = kwargs.get("strategy", self.strategy)

        if range_filter is None and filter_fn is not None:
            # 尝试从 filter_fn 采样推断范围
            matched_vals = []
            for i in range(min(50, self.num_elements)):
                if filter_fn(int(self.sorted_original_indices[i])):
                    matched_vals.append(self.sorted_attrs[i])
            if len(matched_vals) > 0:
                range_filter = (float(min(matched_vals)), float(max(matched_vals)))

        if range_filter is None:
            # 无范围过滤，退化为全量基础查询（查询根节点）
            range_filter = (self.sorted_attrs[0], self.sorted_attrs[-1])
            strategy = "tree_search"

        low, high = range_filter
        q = np.asarray(q, dtype=np.float32)
        single_query = q.ndim == 1
        if single_query:
            q = q.reshape(1, -1)
        m = q.shape[0]

        if strategy == "tree_search":
            nodes = self._find_covering_nodes(self.root, low, high)
        elif strategy == "optimized_postfiltering":
            node = self._find_smallest_containing_node(self.root, low, high)
            nodes = [node] if node is not None else []
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        if not nodes:
            empty_idx = np.full((m, k), -1, dtype=int)
            empty_dist = np.full((m, k), np.inf, dtype=np.float32)
            return (empty_idx[0], empty_dist[0]) if single_query else (empty_idx, empty_dist)

        # 收集所有节点的候选结果，然后合并取 top-k
        all_candidates_indices = []
        all_candidates_distances = []

        # 每个节点多取一些，提高召回；节点越小越需要多取
        fetch_k = min(k * 5, max(100, k * 3))
        inv_perm = self._inv_perm
        for node in nodes:
            if node.index is None or node.data_indices is None:
                continue
            pred_local, dists = node.index.query(q, k=min(fetch_k, node.r - node.l))
            # 映射回原始索引
            pred_global = np.where(pred_local >= 0, node.data_indices[pred_local], -1)
            # 后过滤：只保留在 [low, high] 范围内的
            valid_mask = np.zeros_like(pred_global, dtype=bool)
            for i in range(pred_global.shape[0]):
                for j in range(pred_global.shape[1]):
                    idx = pred_global[i, j]
                    if idx >= 0:
                        attr_val = self.sorted_attrs[inv_perm[idx]]
                        valid_mask[i, j] = low <= attr_val <= high
            pred_global = np.where(valid_mask, pred_global, -1)
            dists = np.where(valid_mask, dists, np.inf)

            all_candidates_indices.append(pred_global)
            all_candidates_distances.append(dists)

        if not all_candidates_indices:
            empty_idx = np.full((m, k), -1, dtype=int)
            empty_dist = np.full((m, k), np.inf, dtype=np.float32)
            return (empty_idx[0], empty_dist[0]) if single_query else (empty_idx, empty_dist)

        # 合并所有候选
        merged_indices = np.concatenate(all_candidates_indices, axis=1)
        merged_distances = np.concatenate(all_candidates_distances, axis=1)

        # 对每条查询取 top-k
        final_indices = np.full((m, k), -1, dtype=int)
        final_distances = np.full((m, k), np.inf, dtype=np.float32)
        for i in range(m):
            row_idx = merged_indices[i]
            row_dist = merged_distances[i]
            # 排除 -1
            valid = row_idx >= 0
            row_idx = row_idx[valid]
            row_dist = row_dist[valid]
            if len(row_idx) == 0:
                continue
            if len(row_idx) <= k:
                final_indices[i, :len(row_idx)] = row_idx
                final_distances[i, :len(row_idx)] = row_dist
            else:
                topk = np.argpartition(row_dist, kth=k - 1)[:k]
                topk = topk[np.argsort(row_dist[topk])]
                final_indices[i, :k] = row_idx[topk]
                final_distances[i, :k] = row_dist[topk]

        if single_query:
            return final_indices[0], final_distances[0]
        return final_indices, final_distances

    @property
    def _inv_perm(self) -> np.ndarray:
        """逆排列：原始索引 -> 排序后位置。"""
        inv = np.empty_like(self.sorted_original_indices)
        inv[self.sorted_original_indices] = np.arange(len(self.sorted_original_indices))
        return inv

    def save(self, path: str) -> None:
        raise NotImplementedError("WSTIndex save/load not yet implemented.")

    def load(self, path: str) -> None:
        raise NotImplementedError("WSTIndex save/load not yet implemented.")

    def get_stats(self) -> Dict[str, Any]:
        stats = super().get_stats()
        stats["M"] = self.M
        stats["ef_construction"] = self.ef_construction
        stats["ef_search"] = self.ef_search
        stats["beta"] = self.beta
        stats["min_leaf_size"] = self.min_leaf_size
        stats["build_time_sec"] = self._build_time_sec
        stats["strategy"] = self.strategy
        # 统计节点数
        def count_nodes(node):
            if node is None:
                return 0
            return 1 + sum(count_nodes(c) for c in node.children)
        stats["num_nodes"] = count_nodes(self.root) if self.root else 0
        # 估算总大小
        total_mb = 0.0
        def sum_size(node):
            nonlocal total_mb
            if node and node.index:
                total_mb += node.index.get_stats().get("index_size_mb", 0.0)
            for c in (node.children if node else []):
                sum_size(c)
        sum_size(self.root)
        stats["index_size_mb"] = total_mb
        return stats
