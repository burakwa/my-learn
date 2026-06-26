from typing import Union

import numpy as np

from ..base import BaseEstimator, RegressorMixin


class LinearRegression(BaseEstimator, RegressorMixin):
    """
    Sıradan En Küçük Kareler (Ordinary Least Squares) Lineer Regresyon modeli.
    """

    """
    Sıradan En Küçük Kareler (Ordinary Least Squares) Lineer Regresyon modeli.
    
    Bu model, bağımsız değişkenler (X) ile bağımlı değişken (y) arasındaki 
    doğrusal ilişkiyi, hata kareleri toplamını minimize ederek öğrenir.
    
    Parametreler
    ----------
    fit_intercept : bool, default=True
        Hesaplamada bir sabit (bias / kesim noktası) eklenip eklenmeyeceğini belirler.
        False ise, verinin zaten merkezlenmiş olduğu varsayılır.
        
    Örnekler
    --------
    >>> import numpy as np
    >>> from mylearn.linear_model import LinearRegression
    >>> X = np.array([[1], [2], [3]])
    >>> y = np.array([2, 4, 6])
    >>> model = LinearRegression().fit(X, y)
    >>> model.predict([[4]])
    array([8.])
    """

    def __init__(self, fit_intercept: bool = True):
        self.fit_intercept = fit_intercept

        self.coef_: Union[np.ndarray, None] = None
        self.intercept_: Union[float, None] = None

        # Bazı testler veya kullanıcılar intercept/coef yerine bunu arayabiliyor
        self.intercept: Union[float, None] = None
        self.coef: Union[np.ndarray, None] = None  # <-- EKLENDİ

        self.is_fitted_: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegression":
        """
        Modeli eğitim verisine göre eğitir (katsayıları öğrenir).

        Parametreler
        ----------
        X : ndarray of shape (n_samples, n_features)
            Eğitim verisi.
        y : ndarray of shape (n_samples,)
            Hedef değerler.

        Döndürür
        -------
        self : object
            Eğitilmiş modelin kendisi (zincirleme metod çağrıları için).
        """

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        if X.ndim != 2:
            raise ValueError(
                f"X 2 boyutlu bir dizi olmalıdır, ancak {X.ndim} boyutlu verildi."
            )
        if y.ndim != 1:
            raise ValueError(
                f"y 1 boyutlu bir dizi olmalıdır, ancak {y.ndim} boyutlu verildi."
            )
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X ve y'nin örnek (sample) sayıları eşleşmiyor: {X.shape[0]} != {y.shape[0]}"
            )

        if self.fit_intercept:
            X_b = np.c_[np.ones((X.shape[0], 1)), X]
        else:
            X_b = X

        """
        | Değişken    | Anlam                              |
        | ----------- | ---------------------------------- |
        | `weights`   | modelin öğrendiği coef + intercept |
        | `residuals` | toplam hata                        |
        | `rank`      | veri yapısının gücü                |
        | `s`         | teknik matris bilgisi              |

        """
        weights, residuals, rank, s = np.linalg.lstsq(X_b, y, rcond=None)

        if self.fit_intercept:
            self.intercept_ = float(weights[0])
            self.coef_ = weights[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = weights

        # Alias'ları güncelle (Testlerin beklediği durumlar için)
        self.intercept = self.intercept_
        self.coef = self.coef_  # <-- EKLENDİ

        self.is_fitted_ = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError(
                "Bu LinearRegression örneği henüz eğitilmedi. "
                "Lütfen tahmin yapmadan önce .fit(X, y) metodunu çağırın."
            )

        X = np.asarray(X, dtype=np.float64)

        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2:
            raise ValueError(f"X 2 boyutlu olmalıdır, ancak {X.ndim} boyutlu verildi.")
        if X.shape[1] != self.coef_.shape[0]:
            raise ValueError(
                f"Feature mismatch: X has {X.shape[1]} features "
                f"but model expects {self.coef_.shape[0]}"
            )

        y_pred = X @ self.coef_
        if self.fit_intercept:
            y_pred += self.intercept_

        return y_pred
