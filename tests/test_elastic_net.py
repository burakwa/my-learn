import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal
from mylearn.linear_model._elastic_net import ElasticNet

@pytest.fixture
def regression_data():
    """Basit bir sentetik regresyon verisi oluşturur."""
    np.random.seed(42)
    X = np.random.randn(100, 5)
    # Sadece ilk 2 özellik gerçekten önemli olsun (Sparse weight)
    true_coef = np.array([3.0, -1.5, 0.0, 0.0, 0.0])
    y = np.dot(X, true_coef) + 0.5 * np.random.randn(100)
    return X, y, true_coef

class TestElasticNet:
    
    def test_init_defaults(self):
        """Varsayılan parametrelerin doğru ayarlandığını test eder."""
        model = ElasticNet()
        assert model.alpha == 1.0
        assert model.l1_ratio == 0.5
        assert model.fit_intercept is True
        
    def test_invalid_params(self):
        """Geçersiz parametrelerin ValueError fırlattığını test eder."""
        with pytest.raises(ValueError, match="l1_ratio"):
            ElasticNet(l1_ratio=1.5).fit(np.array([[1]]), np.array([1]))
            
        with pytest.raises(ValueError, match="alpha"):
            ElasticNet(alpha=-1.0).fit(np.array([[1]]), np.array([1]))

    def test_fit_and_predict(self, regression_data):
        """Modelin eğitilip tahmin yapabildiğini test eder."""
        X, y, true_coef = regression_data
        model = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=1000)
        
        # fit metodunun self döndürdüğünü test et (sklearn standardı)
        returned_model = model.fit(X, y)
        assert returned_model is model
        
        # Katsayıların boyutunu kontrol et
        assert model.coef_.shape == (5,)
        
        # Tahminlerin boyutunu kontrol et
        predictions = model.predict(X)
        assert predictions.shape == y.shape
        
    def test_elastic_net_vs_lasso_ridge(self, regression_data):
        """
        l1_ratio=1 iken Lasso'a, l1_ratio=0 iken Ridge'e benzer davranış 
        sergilediğini (katsayıların küçüldüğünü) test eder.
        """
        X, y, _ = regression_data
        
        # L1 ağırlıklı (Lasso benzeri) -> Daha fazla katsayıyı tam 0 yapmalı
        model_l1 = ElasticNet(alpha=0.1, l1_ratio=0.9).fit(X, y)
        zeros_l1 = np.sum(model_l1.coef_ == 0.0)
        
        # L2 ağırlıklı (Ridge benzeri) -> Katsayıları küçültür ama 0 yapmaz
        model_l2 = ElasticNet(alpha=0.1, l1_ratio=0.1).fit(X, y)
        zeros_l2 = np.sum(model_l2.coef_ == 0.0)
        
        # L1'in sıfırladığı özellik sayısı L2'den fazla veya eşit olmalıdır
        assert zeros_l1 >= zeros_l2

    def test_predict_before_fit_raises_error(self):
        """fit() çağrılmadan predict() çağrılırsa hata fırlatılmalıdır."""
        model = ElasticNet()
        with pytest.raises(ValueError, match="Önce fit"):
            model.predict(np.array([[1, 2]]))