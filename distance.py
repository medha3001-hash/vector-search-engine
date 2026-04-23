# distance.py
import numpy as np
from models import DistFn


def euclidean(a: list[float], b: list[float]) -> float:
    """
    Straight-line distance between two points in N-dimensional space.
    Same as Pythagoras theorem but for 16 dimensions instead of 2.
    """
    a_arr = np.array(a)
    b_arr = np.array(b)
    return float(np.sqrt(np.sum((a_arr - b_arr) ** 2)))


def cosine(a: list[float], b: list[float]) -> float:
    """
    Measures the ANGLE between two vectors, not their distance.
    Returns 0 = identical direction (most similar)
    Returns 1 = completely opposite (least similar)
    """
    a_arr = np.array(a)
    b_arr = np.array(b)

    dot = np.dot(a_arr, b_arr)        # dot product
    na  = np.linalg.norm(a_arr)       # length of vector a
    nb  = np.linalg.norm(b_arr)       # length of vector b

    # Guard against zero vectors (prevent division by zero)
    if na < 1e-9 or nb < 1e-9:
        return 1.0

    return float(1.0 - dot / (na * nb))


def manhattan(a: list[float], b: list[float]) -> float:
    """
    Sum of absolute differences — like counting city blocks.
    """
    a_arr = np.array(a)
    b_arr = np.array(b)
    return float(np.sum(np.abs(a_arr - b_arr)))


def get_dist_fn(metric: str) -> DistFn:
    """
    Factory function — returns the right distance function
    based on the metric name string.
    """
    if metric == "cosine":
        return cosine
    if metric == "manhattan":
        return manhattan
    return euclidean  # default