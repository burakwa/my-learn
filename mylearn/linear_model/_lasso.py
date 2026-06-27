from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from ..base import ArrayLike, BaseEstimator, RegressorMixin
from ..metrics._losses import soft_thresholding


class Lasso(BaseEstimator, RegressorMixin):
    """
    L1 Regularizasyonlu Lineer Regresyon (Lasso).
    Proximal Gradient Descent kullanır.

    Parametreler
    ----------
    alpha : float, default=1.0
        Regularizasyon gücü.
    learning_rate : float, default=0.01
        Öğrenme oranı.
    n_iters : int, default=1000
        Maksimum epoch sayısı.
    tol : float, default=1e-4
        Erken durdurma (early stopping) toleransı.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        learning_rate: float = 0.01,
        n_iters: int = 1000,
        tol: float = 1e-4,
    ) -> None:
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.tol = tol
        self.coef_: Optional[NDArray] = None
        self.intercept_: Optional[float] = None

        # Öğrenilen Parametreler (State) - Fit öncesi None olmalı
        self.coef_: Optional[NDArray[np.float64]] = None
        self.intercept_: Optional[float] = None
        self.is_fitted_: bool = False
        self.n_iter_: Optional[int] = None

    def _validate_input(
        self, X: ArrayLike, y: Optional[ArrayLike] = None
    ) -> Tuple[NDArray[np.float64], Optional[NDArray[np.float64]]]:
        """Girdi verilerini float64 NumPy dizilerine dönüştürür ve boyutları doğrular."""
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)

        y_arr: Optional[NDArray[np.float64]] = None
        if y is not None:
            y_arr = np.asarray(y, dtype=np.float64)
            if y_arr.ndim == 1:
                y_arr = y_arr.reshape(-1, 1)

            if X_arr.shape[0] != y_arr.shape[0]:
                raise ValueError(
                    f"X ve y'nin örnek sayısı eşleşmiyor: {X_arr.shape[0]} != {y_arr.shape[0]}"
                )

        return X_arr, y_arr

    def fit(self, X: ArrayLike, y: ArrayLike) -> "Lasso":
        X_arr, y_arr = self._validate_input(X, y)
        if y_arr is None:
            raise ValueError("y verisi sağlanmalıdır.")
        n_samples, n_features = X_arr.shape

        self.coef_ = np.zeros(n_features, dtype=np.float64)
        self.intercept_ = 0.0
        prev_coef = self.coef_.copy()
        prev_intercept = self.intercept_

        # Proximal Gradient Descent Döngüsü
        n_iter = 0
        for i in range(self.n_iters):
            n_iter = i + 1
            y_pred = X_arr @ self.coef_ + self.intercept_
            error = y_pred - y_arr.flatten()

            # Gradyan Hesaplama
            grad_w = (1 / n_samples) * (X_arr.T @ error)
            grad_b = (1 / n_samples) * np.sum(error)

            # Ağırlıkları ve bias'ı güncelleme
            self.coef_ -= self.learning_rate * grad_w
            self.intercept_ -= self.learning_rate * grad_b

            # Proximal Adım (Soft Thresholding)
            self.coef_ = soft_thresholding(self.coef_, self.alpha * self.learning_rate)

            # Erken durdurma kontrolü: pesos'un değişimi kontrol et
            coef_change = np.linalg.norm(self.coef_ - prev_coef)
            intercept_change = abs(self.intercept_ - prev_intercept)

            if coef_change < self.tol and intercept_change < self.tol:
                break

            prev_coef = self.coef_.copy()
            prev_intercept = self.intercept_

        self.is_fitted_ = True
        self.n_iter_ = n_iter
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Tahmin yapar."""
        if not self.is_fitted_:
            raise RuntimeError("Model henüz eğitilmedi. Önce fit() metodunu çağırın.")

        X_arr, _ = self._validate_input(X)
        # mypy için coef_ ve intercept_'in None olmadığını garanti et
        assert self.coef_ is not None and self.intercept_ is not None

        return np.dot(X_arr, self.coef_) + self.intercept_
