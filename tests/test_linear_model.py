import numpy as np
import pytest

from mylearn.linear_model import (
    LinearRegression,  # Kendi import yolunuza göre düzenleyin
)


def test_linear_regression_fit_and_predict():
    # 1. ARRANGE (Hazırla)
    X = np.array([[1], [2], [3], [4], [5]])
    y = np.array([5, 7, 9, 11, 13])

    model = LinearRegression(fit_intercept=True)

    # 2. ACT (Uygula)
    model.fit(X, y)
    predictions = model.predict(np.array([[6], [7]]))

    # 3. ASSERT (Doğrula)
    expected_predictions = np.array([15.0, 17.0])
    assert np.allclose(predictions, expected_predictions)

    # getattr artık model.coef'ü güvenli bir şekilde "default" değer olarak değerlendirebilir
    # çünkü __init__ içinde None olarak tanımlandı.
    assert np.isclose(getattr(model, "intercept_", model.intercept), 3.0, atol=1e-5)
    assert np.isclose(getattr(model, "coef_", model.coef)[0], 2.0, atol=1e-5)


def test_linear_regression_predict_before_fit_raises_error():
    # 1. ARRANGE (Hazırla)
    model = LinearRegression()
    X_new = np.array([[1], [2]])

    # 2. ACT & 3. ASSERT (Uygula ve Doğrula)
    # DİKKAT: match parametresi Regex kullanır.
    # Parantezleri ve noktayı eşleştirmek için \ (ters bölü) ile "escape" ediyoruz.
    # Başındaki 'r' harfi (raw string) Python'ın \ karakterlerini yutmasını engeller.
    with pytest.raises(
        RuntimeError,
        match=(
            r"Bu LinearRegression örneği henüz eğitilmedi\. "
            r"Lütfen tahmin yapmadan önce \.fit\(X, y\) metodunu çağırın\."
        ),
    ):
        model.predict(X_new)
