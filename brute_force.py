# brute_force.py
from models import VectorItem, DistFn


class BruteForce:
    """
    The simplest possible search: compare query against
    every single stored vector, sort by distance, return top K.

    Time complexity: O(N) per search — slow but always correct.
    Used as: baseline comparison + fallback for tiny datasets.
    """

    def __init__(self):
        self.items: list[VectorItem] = []

    def insert(self, item: VectorItem) -> None:
        """Add a vector to the list."""
        self.items.append(item)

    def knn(self, query: list[float], k: int,
            dist_fn: DistFn) -> list[tuple[float, int]]:
        """
        K-Nearest Neighbors search.
        Returns list of (distance, id) tuples, sorted by distance.
        """
        # Step 1: compute distance from query to every stored vector
        results = []
        for item in self.items:
            d = dist_fn(query, item.emb)
            results.append((d, item.id))

        # Step 2: sort by distance (smallest = most similar = first)
        results.sort(key=lambda x: x[0])

        # Step 3: return only the top K
        return results[:k]

    def remove(self, item_id: int) -> None:
        """Remove a vector by its ID."""
        self.items = [v for v in self.items if v.id != item_id]