import numpy as np
import numpy.typing as npt
from ..base import BaseEstimator, ClassifierMixin
from ..metrics._pairwise import euclidean_distance  # Dışarıdaki fonksiyonu kullanıyoruz

class KNeighborsClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, n_neighbors: int = 5, metric: str = 'euclidean'):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self._X_train = None
        self._y_train = None

    def fit(self, X: npt.NDArray[np.float64], y: npt.NDArray[np.int64]) -> "KNeighborsClassifier":
        X = np.atleast_2d(X)
        y = np.asarray(y)
        
        if X.shape[0] != y.shape[0]:
            raise ValueError("X ve y'nin örnek sayısı (n_samples) eşleşmelidir.")
            
        self._X_train = X
        self._y_train = y
        return self

    def predict(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
        X = np.atleast_2d(X)
        predictions = []
        
        for x in X:
            if self.metric == 'euclidean':
                # euclidean_distance fonksiyonunuzun çıktı boyutuna göre (n_samples, 1) ise
                # .flatten() veya .squeeze() kullanarak tek boyutlu (n_samples,) hale getirin.
                distances = euclidean_distance(x, self._X_train).ravel()
            else:
                raise ValueError(f"Desteklenmeyen metrik: {self.metric}")
            
            # Doğru mesafeler üzerinden en yakın komşuları bulma
            k_indices = np.argsort(distances)[:self.n_neighbors]
            
            k_nearest_labels = self._y_train[k_indices]
            most_common_label = np.bincount(k_nearest_labels).argmax()
            predictions.append(most_common_label)
            
        return np.array(predictions, dtype=np.int64)