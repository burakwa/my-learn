# tests/test_lasso.py
from typing import Tuple

import numpy as np
import pytest
from numpy.typing import NDArray

from mylearn.base import BaseEstimator, RegressorMixin
from mylearn.linear_model import Lasso

# ==========================================
# 1. FIXTURES (DİKKAT: return kısımlarını kontrol edin!)
# ==========================================


@pytest.fixture
def sparse_dataset() -> Tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
]:
    np.random.seed(42)
    n_samples, n_features = 200, 10

    X = np.random.randn(n_samples, n_features)
    true_coef = np.zeros(n_features, dtype=np.float64)
    true_coef[0] = 3.5
    true_coef[1] = -2.0
    true_intercept = 1.5

    y = np.dot(X, true_coef) + true_intercept + np.random.randn(n_samples) * 0.5
    return X, y, true_coef


@pytest.fixture
def simple_dataset() -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Basit şekil ve temel işlevsellik testleri için veri."""
    np.random.seed(123)
    X = np.random.rand(50, 3)
    y = np.random.rand(50)

    # !!! KRİTİK: Bu satır eksikse NoneType hatası alırsınız !!!
    return X, y


# ==========================================
# 2. API VE STATE YÖNETİMİ TESTLERİ
# ==========================================


class TestLassoAPI:
    def test_inheritance(self) -> None:
        model = Lasso()
        assert isinstance(model, BaseEstimator)
        assert isinstance(model, RegressorMixin)

    def test_get_set_params(self) -> None:
        model = Lasso(alpha=0.5, tol=1e-3)
        params = model.get_params()
        assert params["alpha"] == 0.5
        assert params["tol"] == 1e-3

        model.set_params(alpha=2.0)
        assert model.alpha == 2.0

    def test_invalid_param_raises(self) -> None:
        model = Lasso()
        with pytest.raises(ValueError, match="Geçersiz parametre"):
            model.set_params(non_existent_param=10)

    def test_initial_state_is_none(self) -> None:
        model = Lasso()
        assert getattr(model, "coef_", None) is None
        assert getattr(model, "intercept_", None) is None
        assert getattr(model, "is_fitted_", False) is False
        assert getattr(model, "n_iter_", None) is None


# ==========================================
# 3. GİRDİ DOĞRULAMA TESTLERİ
# ==========================================


class TestLassoValidation:
    def test_predict_before_fit_raises(self) -> None:
        model = Lasso()
        X_dummy = np.array([[1.0, 2.0, 3.0]])
        with pytest.raises(RuntimeError, match="Model henüz eğitilmedi"):
            model.predict(X_dummy)

    def test_mismatched_shapes_raises(self) -> None:
        model = Lasso()
        X = np.random.rand(10, 3)
        y = np.random.rand(8)

        # Regex'i basitleştirdik, Türkçe karakter sorunlarını önlemek için sadece "eşleşmiyor" kelimesini arıyoruz.
        with pytest.raises(ValueError, match="eşleşmiyor"):
            model.fit(X, y)

    def test_accepts_list_inputs(self, simple_dataset: Tuple[NDArray, NDArray]) -> None:
        X_arr, y_arr = simple_dataset
        model = Lasso(n_iters=10)
        model.fit(X_arr.tolist(), y_arr.tolist())
        preds = model.predict(X_arr.tolist())
        assert isinstance(preds, np.ndarray)


# ==========================================
# 4. MATEMATİKSEL VE FONKSİYONEL TESTLER
# ==========================================


class TestLassoFunctionality:
    def test_predict_shape(self, simple_dataset: Tuple[NDArray, NDArray]) -> None:
        X, y = simple_dataset
        model = Lasso(n_iters=50)
        model.fit(X, y)
        assert model.predict(X).shape == y.shape

    def test_sparsity_property(
        self, sparse_dataset: Tuple[NDArray, NDArray, NDArray]
    ) -> None:
        X, y, _ = sparse_dataset

        model = Lasso(alpha=1.0, learning_rate=0.01, n_iters=3000)
        model.fit(X, y)

        zero_count = np.sum(np.abs(model.coef_) < 1e-7)
        assert zero_count > 0, "Lasso katsayıları sıfırlayarak seyreklik yaratmalı!"
        assert zero_count >= 5, (
            "Model alakasız (gürültü) özellikleri yeterince temizleyemedi."
        )

    def test_early_stopping_and_n_iter(
        self, sparse_dataset: Tuple[NDArray, NDArray, NDArray]
    ) -> None:
        X, y, _ = sparse_dataset

        # MATEMATİKSEL DÜZELTME: learning_rate'i 0.1'e çıkardık ve tol'ı 1e-2 yaptık.
        # Bu, modelin 10.000 iterasyona gelmeden çok daha hızlı yakınsamasını (converge) garanti eder.
        model = Lasso(alpha=0.1, learning_rate=0.1, n_iters=10000, tol=1e-2)
        model.fit(X, y)

        assert model.n_iter_ is not None
        assert model.n_iter_ < 10000, "Erken durdurma (early stopping) çalışmadı."
        assert model.is_fitted_ is True

    def test_intercept_not_regularized(
        self, sparse_dataset: Tuple[NDArray, NDArray, NDArray]
    ) -> None:
        X, y, _ = sparse_dataset
        true_intercept = 1.5

        model = Lasso(alpha=5.0, n_iters=3000)
        model.fit(X, y)

        assert model.intercept_ is not None
        assert abs(model.intercept_ - true_intercept) < 1.0, (
            "Intercept regularize edilmemeli, ancak sıfıra çok yaklaşmış."
        )
