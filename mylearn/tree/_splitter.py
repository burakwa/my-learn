import numpy as np 
from typing import Tuple , Optional , Iterable
from ..metrics import CRITERIA

def find_best_split(
        X : np.ndarray,
        y : np.ndarray,
        feature_indices: Iterable[int],
        criterion_name: str

) -> Tuple[Optional[int], Optional[float], float]:
    """
    Verilen özellikler arasından en iyi bölünme noktasını bulur.
    
    Returns:
        Tuple[Optional[int], Optional[float], float]: 
        (En iyi özellik indeksi, En iyi eşik değeri, Bilgi kazancı)
    """
    criterion_func = CRITERIA[criterion_name]

    best_gain: float = -1.0
    best_feature: Optional[int] = None
    best_threshold: Optional[float] = None
    
    parent_impurity: float = criterion_func(y)
    n_samples: int = len(y)

    for feat_idx in feature_indices:
        X_column = X[:, feat_idx]
        thresholds = np.unique(X_column)
        for thr in thresholds:
            left_idxs = X_column <= thr
            right_idxs = ~left_idxs
            if np.sum(left_idxs) == 0 or np.sum(right_idxs) == 0:
                continue
            n_l, n_r = np.sum(left_idxs), np.sum(right_idxs)
            child_impurity = (n_l / n_samples) * criterion_func(y[left_idxs]) + (n_r / n_samples) * criterion_func(y[right_idxs])
            gain = parent_impurity - child_impurity

            if gain > best_gain:
                best_gain = gain
                best_feature = feat_idx

                best_threshold = float(thr)

    return best_feature, best_threshold, best_gain
            