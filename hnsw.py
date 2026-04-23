# hnsw.py
import math
import random
import heapq
from models import VectorItem, DistFn


class HNSWNode:
    """One node in the HNSW graph."""
    def __init__(self, item: VectorItem, max_layer: int):
        self.item      = item
        self.max_layer = max_layer
        # neighbors[layer] = list of neighbor IDs at that layer
        self.neighbors: list[list[int]] = [[] for _ in range(max_layer + 1)]


class HNSW:
    """
    Hierarchical Navigable Small World graph.
    The production-grade approximate nearest neighbor algorithm used by
    Pinecone, Weaviate, Chroma, and Milvus.

    Key idea: multilayer graph where upper layers are sparse 'highways'
    and layer 0 is a dense local neighborhood graph.

    Time complexity: O(log N) insert and search.
    """

    def __init__(self, M: int = 16, ef_build: int = 200):
        self.M         = M           # max neighbors per node (upper layers)
        self.M0        = 2 * M       # max neighbors at layer 0 (denser)
        self.ef_build  = ef_build    # beam width during construction
        self.mL        = 1.0 / math.log(M)  # level multiplier

        self.graph: dict[int, HNSWNode] = {}  # id → HNSWNode
        self.top_layer = -1   # highest layer currently in graph
        self.entry_pt  = -1   # entry point node id

        random.seed(42)       # reproducible results

    # ── LEVEL ASSIGNMENT ────────────────────────────────────────────

    def _rand_level(self) -> int:
        """
        Assign a random max layer to a new node.
        Uses exponential distribution — most nodes get layer 0,
        exponentially fewer reach higher layers.
        This creates the 'highway' structure.
        """
        return int(math.floor(-math.log(random.uniform(0.0001, 1.0)) * self.mL))

    # ── LAYER SEARCH (Beam Search) ───────────────────────────────────

    def _search_layer(self, query: list[float], entry_id: int,
                      ef: int, layer: int,
                      dist_fn: DistFn) -> list[tuple[float, int]]:
        """
        Beam search within a single layer of the graph.

        Uses two heaps working together:
        - candidates (min-heap): nodes to explore next (best first)
        - found (max-heap):      best results so far (worst on top)

        Returns ef nearest neighbors found in this layer.
        """
        visited = {entry_id}

        d0 = dist_fn(query, self.graph[entry_id].item.emb)

        # min-heap: (distance, id) — explore closest first
        candidates = [(d0, entry_id)]

        # max-heap: (-distance, id) — keep worst on top for easy removal
        found = [(-d0, entry_id)]

        while candidates:
            c_dist, c_id = heapq.heappop(candidates)

            # Early stop: best unexplored candidate is worse than
            # our worst result AND we have enough results
            if len(found) >= ef and c_dist > -found[0][0]:
                break

            # Get this node's neighbors at the current layer
            node = self.graph.get(c_id)
            if node is None or layer >= len(node.neighbors):
                continue

            for neighbor_id in node.neighbors[layer]:
                if neighbor_id in visited or neighbor_id not in self.graph:
                    continue
                visited.add(neighbor_id)

                nd = dist_fn(query, self.graph[neighbor_id].item.emb)

                # Add to results if promising
                if len(found) < ef or nd < -found[0][0]:
                    heapq.heappush(candidates, (nd, neighbor_id))
                    heapq.heappush(found, (-nd, neighbor_id))
                    if len(found) > ef:
                        heapq.heappop(found)  # remove worst

        # Convert found back to (dist, id) and sort ascending
        results = [(-d, id_) for d, id_ in found]
        results.sort(key=lambda x: x[0])
        return results

    # ── INSERT ──────────────────────────────────────────────────────

    def insert(self, item: VectorItem, dist_fn: DistFn) -> None:
        """
        Insert a new vector into the HNSW graph.

        Two phases:
        Phase 1 - Fast greedy descent from top layer to node's level+1
                  (just find the right neighborhood quickly)
        Phase 2 - Careful beam search from node's level down to 0
                  (find best neighbors and wire connections)
        """
        node_id = item.id
        level   = self._rand_level()

        self.graph[node_id] = HNSWNode(item, level)

        # First node ever inserted — becomes the entry point
        if self.entry_pt == -1:
            self.entry_pt  = node_id
            self.top_layer = level
            return

        ep = self.entry_pt

        # ── Phase 1: Greedy descent to node's level ──────────────────
        # Fast: ef=1 (just find closest, don't explore broadly)
        for layer in range(self.top_layer, level, -1):
            results = self._search_layer(item.emb, ep, 1, layer, dist_fn)
            if results:
                ep = results[0][1]  # move entry point to closest found

        # ── Phase 2: Careful insert at each layer ≤ node's level ─────
        for layer in range(min(self.top_layer, level), -1, -1):
            # Thorough beam search at this layer
            candidates = self._search_layer(
                item.emb, ep, self.ef_build, layer, dist_fn
            )

            # How many neighbors allowed at this layer?
            max_m = self.M0 if layer == 0 else self.M

            # Select best M neighbors
            selected = [id_ for _, id_ in candidates[:max_m]]

            # Connect new node → selected neighbors
            self.graph[node_id].neighbors[layer] = selected

            # Connect selected neighbors → new node (BIDIRECTIONAL)
            for neighbor_id in selected:
                if neighbor_id not in self.graph:
                    continue

                neighbor_node = self.graph[neighbor_id]

                # Expand neighbor's layer list if needed
                while len(neighbor_node.neighbors) <= layer:
                    neighbor_node.neighbors.append([])

                neighbor_node.neighbors[layer].append(node_id)

                # If neighbor now has too many connections → prune
                if len(neighbor_node.neighbors[layer]) > max_m:
                    # Keep only the closest max_m neighbors
                    conn_with_dist = []
                    for conn_id in neighbor_node.neighbors[layer]:
                        if conn_id in self.graph:
                            d = dist_fn(
                                self.graph[neighbor_id].item.emb,
                                self.graph[conn_id].item.emb
                            )
                            conn_with_dist.append((d, conn_id))
                    conn_with_dist.sort(key=lambda x: x[0])
                    neighbor_node.neighbors[layer] = [
                        id_ for _, id_ in conn_with_dist[:max_m]
                    ]

            # Update entry point for next layer
            if candidates:
                ep = candidates[0][1]

        # If new node reaches a higher layer → becomes new entry point
        if level > self.top_layer:
            self.top_layer = level
            self.entry_pt  = node_id

    # ── KNN SEARCH ──────────────────────────────────────────────────

    def knn(self, query: list[float], k: int, ef: int,
            dist_fn: DistFn) -> list[tuple[float, int]]:
        """
        Find K nearest neighbors to the query vector.

        Same two-phase structure as insert, but read-only:
        Phase 1 - Greedy descent from top to layer 1
        Phase 2 - Thorough beam search at layer 0
        """
        if self.entry_pt == -1:
            return []  # empty graph

        ep = self.entry_pt

        # Phase 1: greedy descent (ef=1, fast)
        for layer in range(self.top_layer, 0, -1):
            results = self._search_layer(query, ep, 1, layer, dist_fn)
            if results:
                ep = results[0][1]

        # Phase 2: thorough search at layer 0
        results = self._search_layer(query, ep, max(ef, k), 0, dist_fn)

        return results[:k]

    # ── REMOVE ──────────────────────────────────────────────────────

    def remove(self, node_id: int) -> None:
        """
        Remove a node from the graph.
        Also removes all edges pointing to it from other nodes.
        """
        if node_id not in self.graph:
            return

        # Remove this node from all neighbors' connection lists
        for other_id, other_node in self.graph.items():
            if other_id == node_id:
                continue
            for layer_neighbors in other_node.neighbors:
                if node_id in layer_neighbors:
                    layer_neighbors.remove(node_id)

        # If this was the entry point, pick any other node
        if self.entry_pt == node_id:
            self.entry_pt = -1
            for other_id in self.graph:
                if other_id != node_id:
                    self.entry_pt = other_id
                    break

        del self.graph[node_id]

    # ── GRAPH INFO ──────────────────────────────────────────────────

    def get_info(self) -> dict:
        """Return graph structure stats (used by /hnsw-info endpoint)."""
        if not self.graph:
            return {
                "top_layer": -1, "node_count": 0,
                "nodes_per_layer": [], "edges_per_layer": [],
                "nodes": [], "edges": []
            }

        max_layer = max(n.max_layer for n in self.graph.values())

        nodes_per_layer = [0] * (max_layer + 1)
        edges_per_layer = [0] * (max_layer + 1)

        for node in self.graph.values():
            for layer in range(node.max_layer + 1):
                nodes_per_layer[layer] += 1
                if layer < len(node.neighbors):
                    edges_per_layer[layer] += len(node.neighbors[layer])

        nodes_info = [
            {
                "id":       node.item.id,
                "metadata": node.item.metadata,
                "category": node.item.category,
                "max_layer": node.max_layer
            }
            for node in self.graph.values()
        ]

        edges_info = []
        for node in self.graph.values():
            for layer, neighbors in enumerate(node.neighbors):
                for neighbor_id in neighbors:
                    edges_info.append({
                        "src": node.item.id,
                        "dst": neighbor_id,
                        "layer": layer
                    })

        return {
            "top_layer":       max_layer,
            "node_count":      len(self.graph),
            "nodes_per_layer": nodes_per_layer,
            "edges_per_layer": edges_per_layer,
            "nodes":           nodes_info,
            "edges":           edges_info
        }