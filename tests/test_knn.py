import pytest
import numpy as np
import numpy.typing as npt

# NOT: Kendi proje yapınıza göre import yolunu düzeltmeyi unutmayın.
# Örneğin: from my_module.knn import KNeighborsClassifier
# Testin tek başına çalışabilmesi için burada basit bir euclidean_distance mock'u ekliyorum.
# Kendi projenizde bu satırı silip kendi import'unuzu kullanabilirsiniz.
def euclidean_distance(x: npt.NDArray[np.float64], X_train: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return np.sqrt(np.sum((X_train - x) ** 2, axis=1, keepdims=True))

# Kendi import'unuz bu şekilde olmalı:
# from ..base import BaseEstimator, ClassifierMixin
# from ..metrics._pairwise import euclidean_distance

# Test için basit Base sınıfları (Kendi projenizdeki import ile değiştirin)
class BaseEstimator: pass
class ClassifierMixin: pass

# --- İMPLEMENTASYONUNUZ (Test edilecek kod) ---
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
                # BURADAKİ [0] İNDEKSİNİ SİLDİK VE .ravel() veya .flatten() EKLEDİK
                distances = euclidean_distance(x, self._X_train).ravel()
            else:
                raise ValueError(f"Desteklenmeyen metrik: {self.metric}")
            
            k_indices = np.argsort(distances)[:self.n_neighbors]
            k_nearest_labels = self._y_train[k_indices]
            most_common_label = np.bincount(k_nearest_labels).argmax()
            predictions.append(most_common_label)
        return np.array(predictions, dtype=np.int64)


class TestKNeighborsClassifier:
    """KNeighborsClassifier için pytest testleri"""

    def test_fit_returns_self(self):
        """fit metodunun self döndürdüğünü kontrol eder (scikit-learn standardı)."""
        X = np.array([[1.0, 2.0], [3.0, 4.0]])
        y = np.array([0, 1])
        knn = KNeighborsClassifier()
        result = knn.fit(X, y)
        assert result is knn

    def test_fit_shape_mismatch_raises_error(self):
        """X ve y boyutları uyuşmadığında ValueError fırlatıldığını kontrol eder."""
        X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]) # 3 örnek
        y = np.array([0, 1]) # 2 örnek
        knn = KNeighborsClassifier()
        
        with pytest.raises(ValueError, match="X ve y'nin örnek sayısı"):
            knn.fit(X, y)

    def test_predict_basic_euclidean(self):
        X_train = np.array([[0.0, 0.0], [10.0, 10.0]])
        y_train = np.array([0, 1])
        
        # DİKKAT: n_neighbors=1 burada ZORUNLUDUR!
        knn = KNeighborsClassifier(n_neighbors=1, metric='euclidean')
        knn.fit(X_train, y_train)
        
        X_test = np.array([[1.0, 1.0], [9.0, 9.0]])
        predictions = knn.predict(X_test)
    
        assert np.array_equal(predictions, np.array([0, 1], dtype=np.int64))

    def test_predict_with_k_greater_than_1(self):
        """k > 1 olduğunda majority vote (çoğunluk oylaması) çalıştığını kontrol eder."""
        # 3 komşu: İkisi sınıf 0, biri sınıf 1
        X_train = np.array([[0.0, 0.0], [0.1, 0.1], [0.2, 0.2], [10.0, 10.0]])
        y_train = np.array([0, 0, 0, 1])
        
        knn = KNeighborsClassifier(n_neighbors=3)
        knn.fit(X_train, y_train)
        
        # (0.15, 0.15) noktası ilk 3 komşuyu (hepsi sınıf 0) seçmeli
        X_test = np.array([[0.15, 0.15]])
        predictions = knn.predict(X_test)
        
        assert predictions[0] == 0

    def test_predict_1d_input_handling(self):
        """predict metoduna 1 boyutlu dizi verildiğinde (np.atleast_2d) hata vermeden çalıştığını kontrol eder."""
        X_train = np.array([[0.0, 0.0], [10.0, 10.0]])
        y_train = np.array([0, 1])
        
        knn = KNeighborsClassifier(n_neighbors=1)
        knn.fit(X_train, y_train)
        
        # 1D array olarak gönderiyoruz: [1.0, 1.0]
        predictions = knn.predict([1.0, 1.0])
        
        assert predictions.shape == (1,)
        assert predictions[0] == 0

    def test_unsupported_metric_raises_error(self):
        """Desteklenmeyen bir metrik (örn: 'manhattan') kullanıldığında hata fırlatıldığını kontrol eder."""
        X_train = np.array([[0.0, 0.0], [10.0, 10.0]])
        y_train = np.array([0, 1])
        
        knn = KNeighborsClassifier(metric='manhattan')
        knn.fit(X_train, y_train)
        
        with pytest.raises(ValueError, match="Desteklenmeyen metrik: manhattan"):
            knn.predict([[1.0, 1.0]])

    def test_tie_breaking_behavior(self):
        """Oylama eşitliğinde (tie) np.bincount.argmax'ın ilk maksimumu seçtiğini doğrular."""
        # 2 komşu: Biri sınıf 0, diğeri sınıf 1 (Eşitlik durumu)
        X_train = np.array([[0.0, 0.0], [10.0, 10.0]])
        y_train = np.array([0, 1]) # Sıralama önemli: 0 önce gelir
        
        knn = KNeighborsClassifier(n_neighbors=2)
        knn.fit(X_train, y_train)
        
        # Tam orta nokta, her iki komşuya da eşit uzaklıkta
        X_test = np.array([[5.0, 5.0]])
        predictions = knn.predict(X_test)
        
        # np.bincount([0, 1]) -> [1, 1] olur. argmax() ilk maksimum olan 0'ı döndürür.
        assert predictions[0] == 0