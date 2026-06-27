import numpy as np
from numpy.typing import NDArray


def soft_thresholding(
    rho: NDArray[np.float64], threshold: float
) -> NDArray[np.float64]:
    return np.sign(rho) * np.maximum(np.abs(rho) - threshold, 0.0)
