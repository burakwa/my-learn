from typing import Any, Optional, Union

import numpy as np

from ..base import BaseEstimator, ClassifierMixin
from ..metrics import CRITERIA
from ._node import Node
from ._splitter import find_best_split

# Kullanıcıdan gelen veriyi kabul etmek için tip birleşimi
ArrayLike = Union[np.ndarray, list]


class DecisionTreeClassifier(BaseEstimator, ClassifierMixin):
    """Karar Ağacı Sınıflandırıcı."""

    def __init__(
        self,
        max_depth: int = 10,
        min_samples_split: int = 2,
        criterion: str = "entropy",
    ) -> None:
        """
        | Değişken          | Görevi                     |
        | ----------------- | -------------------------- |
        | max_depth         | ağacın ne kadar büyüyeceği |
        | min_samples_split | ne zaman bölüneceği        |
        | criterion         | en iyi split nasıl seçilir |
        | root              | ağacın başlangıç noktası   |
        | n_classes         | kaç sınıf olduğu           |
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.criterion = criterion
        self.root: Optional[Node] = None
        self.n_classes: int = 0

    def fit(self, X: ArrayLike, y: ArrayLike) -> "DecisionTreeClassifier":
        X_arr = np.array(X)
        y_arr = np.array(y)
        if self.criterion not in CRITERIA:
            raise ValueError(
                f"Desteklenmeyen kriter: {self.criterion}. Seçenekler: {list(CRITERIA.keys())}"
            )

        self.n_classes = len(np.unique(y_arr))
        self.root = self._grow_tree(X_arr, y_arr)
        return self

    def _grow_tree(self, X: np.ndarray, y: np.ndarray, depth: int = 0) -> Node:
        n_samples, n_feats = X.shape
        n_labels = len(np.unique(y))
        if (
            depth >= self.max_depth
            or n_labels == 1
            or n_samples < self.min_samples_split
        ):
            return Node(value=self._most_common_label(y))

        # En iyi bölünmeyi bul
        feat_idxs = range(n_feats)
        best_feature, best_thresh, best_gain = find_best_split(
            X, y, feat_idxs, self.criterion
        )

        if best_feature is None or best_gain == 0:
            return Node(value=self._most_common_label(y))

        # Dalları oluştur
        left_idxs = X[:, best_feature] <= best_thresh
        right_idxs = ~left_idxs

        left = self._grow_tree(X[left_idxs, :], y[left_idxs], depth + 1)
        right = self._grow_tree(X[right_idxs, :], y[right_idxs], depth + 1)

        # DEĞİŞİKLİK BURADA: Oluşturulan düğümü (Node) geri döndürüyoruz
        return Node(feature=best_feature, threshold=best_thresh, left=left, right=right)

    def _most_common_label(self, y: np.ndarray) -> Any:
        labels, counts = np.unique(y, return_counts=True)
        return labels[np.argmax(counts)]

    def predict(self, X: ArrayLike) -> np.ndarray:
        X_arr = np.array(X)
        return np.array([self._traverse_tree(x, self.root) for x in X_arr])

    def _traverse_tree(self, x: np.ndarray, node: Node) -> Any:
        if node.is_leaf_node():
            return node.value
        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)
