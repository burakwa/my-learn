import numpy as np 
from typing import Union
from ..base import BaseEstimator, ClassifierMixin

def _sigmoid(z : np.ndarray) -> np.ndarray:
    z = np.clip(z , -250 , 250)
    return 1.0 / (1.0 + np.exp(-z))

class LogisticRegression(BaseEstimator , ClassifierMixin):
    """
    Lojistik Regresyon Sınıflandırma Modeli.
    
    Optimizasyon için Gradyan İnişi (Gradient Descent) kullanır.
    Şu an için sadece ikili (binary) sınıflandırma (0 ve 1) destekler.
    """
    def __init__(self , learning_rate : float = 0.01 , max_iter : int = 1000 , tol : float = 1e-4 , fit_intercept: bool = True):
        
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.fit_intercept = fit_intercept
        
        # Eğitildikten sonra dolacak özellikler
        self.coef_: Union[np.ndarray, None] = None #Ağırlıkları ifade eder 
        self.intercept_: Union[float, None] = None # Sabit değeri ifade eder 
        self.is_fitted_: bool = False # Öğrenip öğrenmediğini ifade eder 

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LogisticRegression':
        X = np.asarray(X , np.float64)
        y = np.asarray(y , np.float64)

        if X.ndim != 2:
            raise ValueError(f"X 2 boyutlu olmalıdır, ancak {X.ndim} boyutlu verildi.")
        if y.ndim != 1:
            raise ValueError(f"y 1 boyutlu olmalıdır, ancak {y.ndim} boyutlu verildi.")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X ve y'nin örnek sayıları eşleşmiyor.")
        
        unique_classes = np.unique(y)
        if len(unique_classes) != 2:
            raise ValueError(
                f"Lojistik regresyon şu an için sadece ikili sınıflandırma destekler. "
                f"Bulunan sınıflar: {unique_classes}"
            )
         
        # Intercept sütunu ekleme
        if self.fit_intercept:
            X_b = np.c_[np.ones((X.shape[0], 1)), X]
        else:
            X_b = X
        

        n_samples, n_features = X_b.shape

        # Ağırlıkları sıfır ile başlat
        weights = np.zeros(n_features)

        for _ in range(self.max_iter):
            # 1. İleri yayılım (Forward pass)
            z = X_b @ weights
            y_pred = _sigmoid(z)

            # 2. Hata ve Gradyan hesaplama
            error = y_pred - y
            gradient = (1 / n_samples) * (X_b.T @ error)
            
            # 3. Ağırlıkları güncelle
            weights -= self.learning_rate * gradient
            
            # 4. Yakınsama (Convergence) kontrolü
            if np.linalg.norm(gradient) < self.tol:
                break

        if self.fit_intercept:
            self.intercept_ = float(weights[0])
            self.coef_ = weights[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = weights

        self.is_fitted_ = True
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("Model henüz eğitilmedi. Lütfen önce .fit() metodunu çağırın.")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        z = X @ self.coef_ + self.intercept_
        return _sigmoid(z)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Tahmin edilen sınıf etiketlerini (0 veya 1) döndürür."""
        probs = self.predict_proba(X)
        # Olasılık >= 0.5 ise 1, değilse 0
        return (probs >= 0.5).astype(int)
        