# document_db.py
import threading
from models import DocItem
from distance import cosine
from hnsw import HNSW
from brute_force import BruteForce
from models import VectorItem


class DocumentDB:
    """
    Vector database for REAL documents embedded by Ollama.

    Unlike VectorDB (which uses hand-crafted 16D demo vectors),
    DocumentDB stores actual text with 768D embeddings from
    the nomic-embed-text model.

    Smart fallback:
      < 10 items → BruteForce (more accurate for tiny sets)
      ≥ 10 items → HNSW (faster for growing sets)
    """

    def __init__(self):
        self.store:   dict[int, DocItem] = {}   # id → DocItem
        self.hnsw     = HNSW(M=16, ef_build=200)
        self.bf       = BruteForce()
        self.lock     = threading.Lock()
        self.next_id  = 1
        self.dims     = 0    # set from first inserted embedding

    # ── INSERT ──────────────────────────────────────────────────────

    def insert(self, title: str, text: str,
               emb: list[float]) -> int:
        """
        Store a document chunk with its pre-computed embedding.
        Returns the assigned ID.
        """
        with self.lock:
            # Learn the embedding dimension from the first insert
            if self.dims == 0:
                self.dims = len(emb)

            item = DocItem(
                id    = self.next_id,
                title = title,
                text  = text,
                emb   = emb
            )
            self.next_id += 1

            # Store the full document in our dict
            self.store[item.id] = item

            # Index the embedding for vector search
            vi = VectorItem(
                id       = item.id,
                metadata = title,
                category = "doc",
                emb      = emb
            )
            self.hnsw.insert(vi, cosine)
            self.bf.insert(vi)

            return item.id

    # ── SEARCH ──────────────────────────────────────────────────────

    def search(self, query: list[float], k: int,
               max_dist: float = 0.7) -> list[tuple[float, DocItem]]:
        """
        Find the K most semantically similar document chunks.

        Args:
            query:    the embedded query vector (768D)
            k:        number of results to return
            max_dist: distance threshold — results farther than
                      this are filtered out (not similar enough)

        Returns list of (distance, DocItem) pairs.
        """
        with self.lock:
            if not self.store:
                return []

            # Smart algorithm selection
            if len(self.store) < 10:
                raw = self.bf.knn(query, k, cosine)
            else:
                raw = self.hnsw.knn(query, k, ef=50, dist_fn=cosine)

            # Filter by distance threshold + look up full DocItem
            results = []
            for dist, item_id in raw:
                if item_id in self.store and dist <= max_dist:
                    results.append((dist, self.store[item_id]))

            return results

    # ── REMOVE ──────────────────────────────────────────────────────

    def remove(self, item_id: int) -> bool:
        """Delete a document chunk by ID."""
        with self.lock:
            if item_id not in self.store:
                return False
            del self.store[item_id]
            self.hnsw.remove(item_id)
            self.bf.remove(item_id)
            return True

    # ── UTILITIES ───────────────────────────────────────────────────

    def all_items(self) -> list[DocItem]:
        """Return all stored document chunks."""
        with self.lock:
            return list(self.store.values())

    def size(self) -> int:
        with self.lock:
            return len(self.store)