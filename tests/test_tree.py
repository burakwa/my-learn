import pytest
import numpy as np
from typing import List, Union
from mylearn.tree import DecisionTreeClassifier

# Testlerde kullanmak için ArrayLike takma adı
ArrayLike = Union[np.ndarray, List[List[float]], List[float]]

def test_basic_fit_and_predict() -> None:
    """Basit bir AND kapısı verisinde temel fit ve predict testi."""
    X: ArrayLike = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y: ArrayLike = np.array([0, 0, 0, 1]) 

    clf = DecisionTreeClassifier(max_depth=3, criterion="entropy")
    clf.fit(X, y)
    predictions = clf.predict(X)
    
    # Eğitim verisi üzerinde %100 doğruluk bekliyoruz
    assert np.array_equal(predictions, y)

def test_predict_with_list_input() -> None:
    """Kullanıcının numpy array yerine liste göndermesi durumunda (ArrayLike) çalışmalı."""
    X_list = [[0, 0], [0, 1], [1, 0], [1, 1]]
    y_list = [0, 0, 0, 1]

    clf = DecisionTreeClassifier(max_depth=3)
    clf.fit(X_list, y_list)
    
    # Predict'e de liste veriyoruz
    preds = clf.predict([[1, 1], [0, 0]])
    assert np.array_equal(preds, np.array([1, 0]))

def test_gini_criterion() -> None:
    """Gini kriteri ile modelin eğitilebilmesi."""
    X = np.array([[1], [2], [3], [4], [5], [6]])
    y = np.array([0, 0, 0, 1, 1, 1])
    
    clf = DecisionTreeClassifier(max_depth=2, criterion="gini")
    clf.fit(X, y)
    preds = clf.predict(X)
    
    assert len(preds) == len(y)
    assert set(preds).issubset({0, 1})

def test_max_depth_limit() -> None:
    """max_depth parametresinin ağacın büyümesini sınırlaması."""
    # Çok gürültülü (noisy) bir veri
    X = np.array([[1], [2], [3], [4], [5], [6], [7], [8]])
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1]) 
    
    # Derinliği 1 ile sınırlarsak, ağaç sadece kök düğümde 1 kez bölünebilir
    clf = DecisionTreeClassifier(max_depth=1)
    clf.fit(X, y)
    
    # Kök düğümün (root) yaprak (leaf) olup olmadığını veya 
    # sol/sağ çocuklarının yaprak olup olmadığını kontrol edebiliriz.
    # max_depth=1 ise root'un left ve right'ı yaprak olmalıdır.
    assert clf.root is not None
    assert clf.root.left is not None and clf.root.left.is_leaf_node()
    assert clf.root.right is not None and clf.root.right.is_leaf_node()

def test_min_samples_split() -> None:
    """min_samples_split parametresinin erken durdurma (early stopping) yapması."""
    X = np.array([[1], [2], [3], [4]])
    y = np.array([0, 1, 0, 1])
    
    # Örnek sayısı 4, ama min_samples_split'i 10 yaparsak hiç bölünmemeli
    clf = DecisionTreeClassifier(min_samples_split=10)
    clf.fit(X, y)
    
    # Kök düğüm direkt yaprak olmalı
    assert clf.root is not None
    assert clf.root.is_leaf_node()

def test_invalid_criterion_raises_error() -> None:
    """Geçersiz bir kriter verildiğinde ValueError fırlatması."""
    X = np.array([[1], [2]])
    y = np.array([0, 1])
    clf = DecisionTreeClassifier(criterion="invalid_metric")
    
    with pytest.raises(ValueError, match="Desteklenmeyen kriter"):
        clf.fit(X, y)

def test_single_class_target() -> None:
    """Hedef değişken (y) sadece tek bir sınıftan oluşuyorsa hata vermemeli, direkt yaprak oluşturmalı."""
    X = np.array([[1], [2], [3]])
    y = np.array([1, 1, 1]) # Sadece 1'ler var
    
    clf = DecisionTreeClassifier()
    clf.fit(X, y)
    
    # Kök düğüm yaprak olmalı ve değeri 1 olmalı
    assert clf.root is not None
    assert clf.root.is_leaf_node()
    assert clf.root.value == 1
    
    preds = clf.predict([[5], [10]])
    assert np.array_equal(preds, np.array([1, 1]))