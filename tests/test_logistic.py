# tests/test_logistic.py

import numpy as np
import pytest
from mylearn.linear_model._logistic import LogisticRegression

def test_logistic_regression_fit_and_predict():
    # 1. ARRANGE: Basit bir AND kapısı verisi (Lineer olarak ayrılabilir)
    # x1=0, x2=0 -> 0
    # x1=0, x2=1 -> 0
    # x1=1, x2=0 -> 0
    # x1=1, x2=1 -> 1
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 0, 0, 1])
    
    model = LogisticRegression(learning_rate=0.5, max_iter=2000, fit_intercept=True)
    
    # 2. ACT
    model.fit(X, y)
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    
    # 3. ASSERT
    # Tahminlerin şekli ve tipi doğru mu?
    assert predictions.shape == y.shape
    assert set(np.unique(predictions)).issubset({0, 1})
    
    # AND kapısını doğru öğrenmiş mi? (Son satır 1, diğerleri 0 olmalı)
    assert np.array_equal(predictions, y)
    
    # Olasılıklar 0 ile 1 arasında mı?
    assert np.all(probabilities >= 0.0) and np.all(probabilities <= 1.0)
    
    # [1, 1] girdisi için olasılık 0.5'ten büyük olmalı
    assert probabilities[-1] > 0.5


def test_logistic_regression_predict_before_fit_raises_error():
    model = LogisticRegression()
    X_new = np.array([[1, 2]])
    
    with pytest.raises(RuntimeError, match=r"Model henüz eğitilmedi"):
        model.predict(X_new)
        
    with pytest.raises(RuntimeError, match=r"Model henüz eğitilmedi"):
        model.predict_proba(X_new)


def test_logistic_regression_non_binary_y_raises_error():
    model = LogisticRegression()
    X = np.array([[1], [2], [3]])
    y = np.array([0, 1, 2]) # 3 sınıf var, hata vermeli
    
    with pytest.raises(ValueError, match=r"sadece ikili sınıflandırma destekler"):
        model.fit(X, y)