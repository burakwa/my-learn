import numpy as np 
import pytest
from mylearn.linear_model import LinearRegression

def test_linear_regression_fit_and_predict():
    # 1. ARRANGE (Hazırla)
    # y = 2*x + 3 denklemini sağlayan basit bir veri seti oluşturalım.
    X = np.array([[1], [2], [3], [4], [5]])
    y = np.array([5, 7, 9, 11, 13])
    
    model = LinearRegression(fit_intercept=True)
    
    # 2. ACT (Uygula)
    model.fit(X, y)
    predictions = model.predict(np.array([[6], [7]]))
    
    # 3. ASSERT (Doğrula)
    # Beklenen sonuç: x=6 için 15, x=7 için 17 olmalı.
    expected_predictions = np.array([15.0, 17.0])
    
    # NOT: Float sayılarda '==' kullanılmaz, yuvarlama hataları olabilir.
    # Bunun yerine numpy'ın 'allclose' (yaklaşık eşitlik) fonksiyonu kullanılır.
    assert np.allclose(predictions, expected_predictions)
    
    # Ekstra doğrulama: Katsayılar doğru öğrenilmiş mi?
    assert np.isclose(getattr(model, "intercept_", model.intercept), 3.0, atol=1e-5)
    assert np.isclose(getattr(model, "coef_", model.coef)[0], 2.0, atol=1e-5)

def test_linear_regression_predict_before_fit_raises_error():
    # 1. ARRANGE (Hazırla)
    model = LinearRegression()
    X_new = np.array([[1], [2]])
    
    # 2. ACT & 3. ASSERT (Uygula ve Doğrula)
    # pytest.raises, bu kod bloğunun BELİRLİ BİR HATA fırlatmasını bekler.
    # Eğer hata fırlatmazsa test BAŞARISIZ olur (ki bu istediğimiz şeydir).
    with pytest.raises(RuntimeError, match=(
        "Bu LinearRegression örneği henüz eğitilmedi. "
        "Lütfen tahmin yapmadan önce .fit(X, y) metodunu çağırın."
    )):
        model.predict(X_new)

