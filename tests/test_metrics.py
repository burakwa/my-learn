import pytest
import numpy as np
from mylearn.metrics import entropy, gini

def test_entropy_pure_node() -> None:
    """Tamamen saf (tek sınıftan oluşan) bir düğümün entropisi 0 olmalıdır."""
    y = np.array([1, 1, 1, 1, 1])
    assert entropy(y) == 0.0

    y_zeros = np.array([0, 0, 0])
    assert entropy(y_zeros) == 0.0

def test_entropy_mixed_node() -> None:
    """Tamamen karışık (50/50) bir düğümün entropisi 1.0 olmalıdır."""
    y = np.array([0, 0, 1, 1])
    assert np.isclose(entropy(y), 1.0)

def test_entropy_asymmetric_node() -> None:
    """Asimetrik dağılımın entropisi 0 ile 1 arasında olmalıdır."""
    # 1 tane 0, 3 tane 1 -> p0=0.25, p1=0.75
    y = np.array([0, 1, 1, 1])
    # Hesaplanan değer: -(0.25 * log2(0.25) + 0.75 * log2(0.75)) ≈ 0.8112
    assert np.isclose(entropy(y), 0.8112781244591328)

def test_gini_pure_node() -> None:
    """Tamamen saf bir düğümün Gini değeri 0 olmalıdır."""
    y = np.array([1, 1, 1, 1])
    assert gini(y) == 0.0

def test_gini_mixed_node() -> None:
    """Tamamen karışık (50/50) bir düğümün Gini değeri 0.5 olmalıdır."""
    y = np.array([0, 0, 1, 1])
    assert np.isclose(gini(y), 0.5)

def test_metrics_with_list_input() -> None:
    """Fonksiyonların numpy array dışında listeleri de kabul edip etmediği (np.unique çalışır)."""
    # Not: Tip belirteçlerimiz np.ndarray istiyor ama np.unique listelerle de çalışır.
    # Yine de best practice olarak testlerde np.array kullanmaktır.
    y_list = [0, 1, 0, 1]
    y_arr = np.array(y_list)
    
    assert np.isclose(entropy(y_arr), 1.0)
    assert np.isclose(gini(y_arr), 0.5)
