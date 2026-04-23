# models.py
from dataclasses import dataclass, field
from typing import Callable
import numpy as np

# Constant: demo vectors are always 16-dimensional
DIMS = 16

@dataclass
class VectorItem:
    id: int
    metadata: str
    category: str
    emb: list[float]

@dataclass
class DocItem:
    id: int
    title: str
    text: str
    emb: list[float]

# Type alias: any function that takes two float lists
# and returns a float distance value
DistFn = Callable[[list[float], list[float]], float]