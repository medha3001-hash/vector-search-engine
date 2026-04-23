# vector_db.py
import time
import threading
from dataclasses import dataclass

from models import VectorItem, DIMS
from distance import get_dist_fn
from brute_force import BruteForce
from kdtree import KDTree
from hnsw import HNSW


@dataclass
class SearchHit:
    """One result from a search — the item found + its distance."""
    id:       int
    metadata: str
    category: str
    distance: float
    emb:      list[float]


@dataclass
class SearchResult:
    """Full result from a search call."""
    hits:    list[SearchHit]
    algo:    str
    metric:  str
    latency_us: int          # how long the search took in microseconds


@dataclass
class BenchmarkResult:
    """Result of running all 3 algorithms and timing them."""
    brute_us: int
    kd_us:    int
    hnsw_us:  int
    n:        int            # how many vectors were searched


class VectorDB:
    """
    Unified interface over all three search algorithms.
    Maintains three parallel indexes (BruteForce, KDTree, HNSW)
    so the same data can be searched with any algorithm.

    This is what powers the demo vector search and benchmarking.
    """

    def __init__(self, dims: int = DIMS):
        self.dims    = dims
        self.bf      = BruteForce()
        self.kd      = KDTree(dims)
        self.hnsw    = HNSW(M=16, ef_build=200)
        self.items:  dict[int, VectorItem] = {}   # id → item (source of truth)
        self.next_id = 1
        self.lock    = threading.Lock()            # thread safety

    # ── INSERT ──────────────────────────────────────────────────────

    def insert(self, metadata: str, category: str,
               emb: list[float],
               dist_fn=None) -> int:
        """
        Insert a new vector into ALL THREE indexes simultaneously.
        Returns the assigned ID.
        """
        from distance import cosine   # default distance for HNSW insert
        if dist_fn is None:
            dist_fn = cosine

        with self.lock:
            item = VectorItem(
                id       = self.next_id,
                metadata = metadata,
                category = category,
                emb      = emb
            )
            self.next_id += 1

            # Store in our master dict
            self.items[item.id] = item

            # Insert into all three indexes
            self.bf.insert(item)
            self.kd.insert(item)
            self.hnsw.insert(item, dist_fn)

            return item.id

    # ── SEARCH ──────────────────────────────────────────────────────

    def search(self, query: list[float], k: int,
               metric: str = "cosine",
               algo: str = "hnsw") -> SearchResult:
        """
        Search using the specified algorithm and distance metric.
        Times the search in microseconds.
        """
        dist_fn = get_dist_fn(metric)

        # ── Time the search ──────────────────────────────────────────
        start = time.perf_counter()

        if algo == "brute":
            raw = self.bf.knn(query, k, dist_fn)
        elif algo == "kdtree":
            raw = self.kd.knn(query, k, dist_fn)
        else:
            # Default: HNSW
            raw = self.hnsw.knn(query, k, ef=50, dist_fn=dist_fn)

        end = time.perf_counter()
        latency_us = int((end - start) * 1_000_000)   # convert to microseconds

        # ── Build SearchHit objects ───────────────────────────────────
        hits = []
        for dist, item_id in raw:
            if item_id in self.items:
                item = self.items[item_id]
                hits.append(SearchHit(
                    id       = item.id,
                    metadata = item.metadata,
                    category = item.category,
                    distance = dist,
                    emb      = item.emb
                ))

        return SearchResult(
            hits       = hits,
            algo       = algo,
            metric     = metric,
            latency_us = latency_us
        )

    # ── BENCHMARK ───────────────────────────────────────────────────

    def benchmark(self, query: list[float], k: int,
                  metric: str = "cosine") -> BenchmarkResult:
        """
        Run all three algorithms and return their individual timings.
        This is what powers the 'Compare All Algos' button.
        """
        dist_fn = get_dist_fn(metric)

        # Time BruteForce
        t0 = time.perf_counter()
        self.bf.knn(query, k, dist_fn)
        bf_us = int((time.perf_counter() - t0) * 1_000_000)

        # Time KD-Tree
        t0 = time.perf_counter()
        self.kd.knn(query, k, dist_fn)
        kd_us = int((time.perf_counter() - t0) * 1_000_000)

        # Time HNSW
        t0 = time.perf_counter()
        self.hnsw.knn(query, k, ef=50, dist_fn=dist_fn)
        hnsw_us = int((time.perf_counter() - t0) * 1_000_000)

        return BenchmarkResult(
            brute_us = bf_us,
            kd_us    = kd_us,
            hnsw_us  = hnsw_us,
            n        = len(self.items)
        )

    # ── REMOVE ──────────────────────────────────────────────────────

    def remove(self, item_id: int) -> bool:
        """Remove a vector from all three indexes."""
        with self.lock:
            if item_id not in self.items:
                return False

            del self.items[item_id]
            self.bf.remove(item_id)
            self.hnsw.remove(item_id)

            # KD-Tree can't delete nodes — rebuild from scratch
            self.kd.rebuild(list(self.items.values()))

            return True

    # ── UTILITIES ───────────────────────────────────────────────────

    def all_items(self) -> list[VectorItem]:
        """Return all stored vectors."""
        return list(self.items.values())

    def size(self) -> int:
        return len(self.items)

    def hnsw_info(self) -> dict:
        """Return HNSW graph structure info."""
        return self.hnsw.get_info()