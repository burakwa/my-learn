import numpy as np 
from typing import Dict, Callable

def entropy(y: np.ndarray) -> float:
     _, counts = np.unique(y, return_counts=True)
     probabilities = counts / len(y)
     return -np.sum([p * np.log2(p) for p in probabilities if p > 0])
def gini(y: np.ndarray) -> float:
     """Gini Impurity hesabı."""
     _ , counts = np.unique(y , return_counts=True)
     probabilities = counts / len(y)
     return 1.0 - np.sum(probabilities ** 2)

CRITERIA: Dict[str, Callable[[np.ndarray], float]] = {
    "entropy": entropy,
    "gini": gini
}