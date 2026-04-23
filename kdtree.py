# kdtree.py
import heapq
from models import VectorItem, DistFn


class KDNode:
    """One node in the KD-Tree — holds a vector + left/right children."""
    def __init__(self, item: VectorItem):
        self.item  = item
        self.left  = None   # KDNode or None
        self.right = None   # KDNode or None


class KDTree:
    """
    Binary tree that partitions space by cycling through dimensions.
    Fast for low dimensions (≤20D), degrades at high dimensions.

    Time complexity: O(log N) average, O(N) worst case at high dims.
    """

    def __init__(self, dims: int):
        self.root = None
        self.dims = dims

    # ── INSERT ──────────────────────────────────────────────────────

    def _insert(self, node: KDNode | None,
                item: VectorItem, depth: int) -> KDNode:
        """Recursively insert into the correct position."""
        # Base case: empty spot found → place the node here
        if node is None:
            return KDNode(item)

        # Which dimension do we split on at this depth?
        axis = depth % self.dims

        # Go left if smaller, right if larger/equal
        if item.emb[axis] < node.item.emb[axis]:
            node.left  = self._insert(node.left,  item, depth + 1)
        else:
            node.right = self._insert(node.right, item, depth + 1)

        return node

    def insert(self, item: VectorItem) -> None:
        self.root = self._insert(self.root, item, 0)

    # ── KNN SEARCH ──────────────────────────────────────────────────

    def _knn(self, node: KDNode | None, query: list[float],
             k: int, depth: int, dist_fn: DistFn,
             heap: list) -> None:
        """
        Recursive KNN search with pruning.
        heap is a MAX-heap of (-distance, id) — we negate distance
        because Python's heapq is a min-heap by default.
        """
        if node is None:
            return

        # Compute distance from query to this node
        d = dist_fn(query, node.item.emb)

        # Add to heap if we need more results OR this is better than worst
        if len(heap) < k or d < -heap[0][0]:
            heapq.heappush(heap, (-d, node.item.id))
            if len(heap) > k:
                heapq.heappop(heap)  # remove worst

        # Which axis splits at this depth?
        axis  = depth % self.dims
        diff  = query[axis] - node.item.emb[axis]

        # Go to closer subtree first
        closer  = node.left  if diff < 0 else node.right
        farther = node.right if diff < 0 else node.left

        # Always search the closer side
        self._knn(closer, query, k, depth + 1, dist_fn, heap)

        # Only search farther side if it could contain a better result
        # (i.e., the splitting plane is closer than our current worst)
        if len(heap) < k or abs(diff) < -heap[0][0]:
            self._knn(farther, query, k, depth + 1, dist_fn, heap)

    def knn(self, query: list[float], k: int,
            dist_fn: DistFn) -> list[tuple[float, int]]:
        """Public KNN search. Returns (distance, id) list sorted by distance."""
        heap = []  # max-heap stored as [(-dist, id), ...]
        self._knn(self.root, query, k, 0, dist_fn, heap)

        # Convert back from (-dist, id) to (dist, id) and sort
        results = [(-d, id_) for d, id_ in heap]
        results.sort(key=lambda x: x[0])
        return results

    # ── REBUILD ─────────────────────────────────────────────────────

    def rebuild(self, items: list[VectorItem]) -> None:
        """Wipe and rebuild the tree from scratch (used after delete)."""
        self.root = None
        for item in items:
            self.insert(item)