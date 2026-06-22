import numpy as np
from ..base import BaseEstimator, RegressorMixin
class Ridge(BaseEstimator , RegressorMixin):
    """
    L2 düzenlileştirmeli doğrusal regresyon (Ridge Regression).
    
    Parametreler:
    -----------
    alpha : float, default=1.0
        Düzenlileştirme (ceza) katsayısı.
    fit_intercept : bool, default=True
        Kesim teriminin (bias) hesaplanıp hesaplanmayacağını belirler.
    """
    def __init__(self , alpha : float = 1.0 , fit_intercept : bool = True):
        self.alpha = alpha
        self.fit_intercept = fit_intercept
    def fit(self, X: np.ndarray, y: np.ndarray) -> "Ridge":

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        n_samples, n_features = X.shape

        # 1. Veriyi Merkezi Hale Getirme (Centering)
        # Bu sayede intercept'e ceza uygulanmasını engelleriz.

        if self.fit_intercept:
            self.X_offset_ = np.mean(X, axis=0)
            self.y_offset_ = np.mean(y)
            X_centered = X - self.X_offset_
            y_centered = y - self.y_offset_   
        else:
            self.X_offset_ = np.zeros(n_features)
            self.y_offset_ = 0.0
            X_centered = X
            y_centered = y
        
        # 2. Kapalı Form Çözüm (Normal Equation)
        # w = (X^T X + alpha * I)^-1 X^T y
        # np.linalg.inv yerine np.linalg.solve kullanmak daha güvenlidir.
        A = X_centered.T @ X_centered + self.alpha * np.eye(n_features)
        b = X_centered.T @ y_centered

        self.coef_ = np.linalg.solve(A , b)
    
        # 3. Intercept Hesaplama
        if self.fit_intercept:
            self.intercept_ = self.y_offset_ - self.X_offset_ @ self.coef_
        else:
            self.intercept_ = 0.0

        return self

    def predict(self, X : np.ndarray):
        """
        Yeni veriler için tahmin yapar.
        """
        X = np.asarray(X, dtype=np.float64)
        return X @ self.coef_ + self.intercept_
        