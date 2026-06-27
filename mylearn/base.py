from typing import Any, Dict, Union

import numpy as np

"""
Tüm tahmin edici (estimator) sınıfları için temel sınıf.
"""

ArrayLike = Union[np.ndarray, list, tuple]


class BaseEstimator:
    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        out = {}
        for key in self.__dict__:
            # Sadece kullanıcı tarafından ayarlanan parametreleri al (sonu '_' ile bitmeyenler)
            if not key.endswith("_"):
                out[key] = getattr(self, key)
        return out

    def set_params(self, **params: Any) -> "BaseEstimator":
        """
        Modelin hiperparametrelerini günceller ve modeli döndürür.
        """
        for key, value in params.items():
            # Parametre modelde var mı?
            if not hasattr(self, key):
                raise ValueError(f"Geçersiz parametre: '{key}'")
            setattr(self, key, value)
        return self


class RegressorMixin:
    """
    Regresyon modelleri için ortak metotları sağlayan karışım (mixin) sınıfı.
    Bu sınıf ne yapıyor?
    Bu sınıfın amacı:
    Tüm regresyon modellerine ortak bir score() metodu kazandırmak.

    """

    def score(self, X: Any, y: Any) -> float:
        from mylearn.metrics import r2_score

        y_pred = self.predict(X)
        return r2_score(y, y_pred)


class ClassifierMixin:
    def score(self, X: Any, y: Any) -> float:
        """Doğruluk (Accuracy) skorunu hesaplar."""
        predictions = self.predict(X)
        return (predictions == y).mean()
