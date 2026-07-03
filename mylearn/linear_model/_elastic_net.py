from __future__ import annotations
import numpy as np
import numpy.typing as npt
from typing import Optional, Literal
from ..base import ArrayLike, BaseEstimator, RegressorMixin
from ..metrics._losses import soft_thresholding

def check_X_y(X: npt.NDArray, y: npt.NDArray):
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)

class ElasticNet(BaseEstimator, RegressorMixin):
        def __init__(
        self, 
        alpha: float = 1.0, 
        l1_ratio: float = 0.5, 
        fit_intercept: bool = True,
        max_iter: int = 1000, 
        tol: float = 1e-4
    ) -> None:   
            self.alpha = alpha
            self.l1_ratio = l1_ratio
            self.fit_intercept = fit_intercept
            self.max_iter = max_iter
            self.tol = tol

            self.coef_: Optional[npt.NDArray[np.float64]] = None
            self.intercept_: float = 0.0
            self.n_iter_: int = 0
        
        def _validate_params(self) -> None:
            """Parametrelerin matematiksel ve tip kurallarını doğrular."""
            if self.alpha < 0.0:
                raise ValueError(f"alpha negatif olamaz, alınan: {self.alpha}")
            if not (0.0 <= self.l1_ratio <= 1.0):
                raise ValueError(
                    f"l1_ratio [0, 1] aralığında olmalıdır, alınan: {self.l1_ratio}"
                )
            if self.max_iter <= 0:
                raise ValueError(f"max_iter pozitif bir tam sayı olmalıdır, alınan: {self.max_iter}")
            if self.tol <= 0.0:
                raise ValueError(f"tol pozitif bir float olmalıdır, alınan: {self.tol}")

        def fit(self, X: npt.NDArray, y: npt.NDArray) -> ElasticNet:
             
            self._validate_params()
            X, y = check_X_y(X, y)

            n_samples, n_features = X.shape

            self.coef_ = np.zeros(n_features, dtype=np.float64)
            self.intercept_ = 0.0

            l1_penalty = self.alpha * self.l1_ratio
            l2_penalty = self.alpha * (1.0 - self.l1_ratio)

            if self.fit_intercept:
                # Intercept'i regularize etmiyoruz, bu yüzden X ve y'yi ortalıyoruz
                X_offset = np.mean(X, axis=0)
                y_offset = np.mean(y)
                X_centered = X - X_offset
                y_centered = y - y_offset
            
            for iteration in range(self.max_iter):
                coef_old = self.coef_.copy()
                
                for j in range(n_features):
                    # X_j dışındaki tüm özellikleri kullanarak residual (kalan) hesapla
                    # rho_j = (1/n) * X_j^T * (y - X_{-j} * w_{-j})
                    residual = y_centered - X_centered @ self.coef_ + X_centered[:, j] * self.coef_[j]
                    rho_j = np.dot(X_centered[:, j], residual) / n_samples
                    
                    # X_j^T * X_j / n_samples
                    z_j = np.dot(X_centered[:, j], X_centered[:, j]) / n_samples
                    
                    # Yeni ağırlığı güncelle (Soft thresholding + L2 paydası)
                    self.coef_[j] = soft_thresholding(rho_j, l1_penalty) / (z_j + l2_penalty)
                
                # Yakınsama (Convergence) kontrolü
                if np.max(np.abs(self.coef_ - coef_old)) < self.tol:
                    self.n_iter_ = iteration + 1
                    break
            else:
                self.n_iter_ = self.max_iter
                # İsteğe bağlı: Uyarı verebilirsin (warnings.warn("Convergence warning..."))

            # Intercept'i geri hesapla
            if self.fit_intercept:
                self.intercept_ = y_offset - np.dot(X_offset, self.coef_)
                
            return self
        def predict(self, X: npt.NDArray) -> npt.NDArray[np.float64]:
            """Tahminleri döndürür."""
            if self.coef_ is None:
                raise ValueError("Model henüz eğitilmedi. Önce fit() metodunu çağırın.")
            
            X = np.asarray(X, dtype=np.float64)
            return np.dot(X, self.coef_) + self.intercept_