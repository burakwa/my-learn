import pytest
import numpy as np
from numpy.testing import assert_allclose

from mylearn.linear_model import Ridge

@pytest.fixture
def simple_regression_data():
    """Basit ve bilinen bir regresyon verisi."""
    # y yaklaşık olarak 2*x1 + 3*x2 + 1 şeklinde bir ilişkiye sahip olsun
    X = np.array([
        [1.0, 1.0],
        [2.0, 1.0],
        [3.0, 2.0],
        [4.0, 2.0],
        [5.0, 3.0]
    ])
    y = np.array([6.0, 8.0, 13.0, 15.0, 20.0])
    return X, y

def test_ridge_shapes_and_attributes(simple_regression_data):
    """Modelin fit sonrası doğru öznitelikleri ve şekilleri oluşturduğunu test eder."""
    X, y = simple_regression_data
    model = Ridge(alpha=1.0, fit_intercept=True)
    model.fit(X, y)
    
    assert hasattr(model, 'coef_')
    assert hasattr(model, 'intercept_')
    assert hasattr(model, 'X_offset_')
    assert hasattr(model, 'y_offset_')
    
    # Katsayıların boyutu özellik sayısıyla (2) eşleşmeli
    assert model.coef_.shape == (X.shape[1],)
    # Intercept bir skaler olmalı
    assert isinstance(model.intercept_, (float, np.floating))

def test_ridge_exact_math_identity_matrix():
    """
    Birim matris (Identity Matrix) kullanarak Ridge denkleminin 
    tam matematiksel çözümünü test eder.
    
    X = I (2x2), y = [2, 3], alpha = 1.0, fit_intercept = False
    Formül: w = (X^T X + alpha * I)^-1 X^T y
    X^T X = I olduğundan: w = (I + I)^-1 y = (2I)^-1 y = y / 2
    Beklenen w = [1.0, 1.5]
    """
    X = np.array([[1.0, 0.0], 
                  [0.0, 1.0]])
    y = np.array([2.0, 3.0])
    
    model = Ridge(alpha=1.0, fit_intercept=False)
    model.fit(X, y)
    
    expected_coef = np.array([1.0, 1.5])
    
    assert_allclose(model.coef_, expected_coef, rtol=1e-5)
    assert model.intercept_ == 0.0

def test_ridge_regularization_effect(simple_regression_data):
    """
    alpha (ceza katsayısı) arttıkça katsayıların L2 normunun 
    (büyüklüğünün) küçüldüğünü test eder. Bu, L2 regularizasyonunun temel özelliğidir.
    """
    X, y = simple_regression_data
    
    # Düşük ceza
    model_small_alpha = Ridge(alpha=0.01)
    model_small_alpha.fit(X, y)
    
    # Yüksek ceza
    model_large_alpha = Ridge(alpha=1000.0)
    model_large_alpha.fit(X, y)
    
    norm_small = np.linalg.norm(model_small_alpha.coef_)
    norm_large = np.linalg.norm(model_large_alpha.coef_)
    
    # Yüksek alpha, katsayıları daha çok sıfıra çekmelidir
    assert norm_large < norm_small
    
    # Ekstra: Alpha çok büyürse katsayılar neredeyse 0 olmalıdır
    assert norm_large < 0.1 

def test_ridge_no_intercept(simple_regression_data):
    """fit_intercept=False durumunda intercept'in kesinlikle 0 olduğunu test eder."""
    X, y = simple_regression_data
    
    model = Ridge(alpha=1.0, fit_intercept=False)
    model.fit(X, y)
    
    assert model.intercept_ == 0.0
    # X_offset_ ve y_offset_ de 0 olmalı çünkü merkezi hale getirme yapılmadı
    assert_allclose(model.X_offset_, np.zeros(X.shape[1]))
    assert model.y_offset_ == 0.0

def test_ridge_predict_shape(simple_regression_data):
    """predict metodunun doğru boyutta çıktı verdiğini test eder."""
    X, y = simple_regression_data
    model = Ridge(alpha=1.0)
    model.fit(X, y)
    
    predictions = model.predict(X)
    
    assert predictions.shape == y.shape
    
    # Tek bir satır için de test et
    single_pred = model.predict(X[0:1])
    assert single_pred.shape == (1,)