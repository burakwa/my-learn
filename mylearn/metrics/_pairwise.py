import numpy as np 
import numpy.typing as npt 

def euclidean_distance(X : npt.NDArray[np.float64] , Y : npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """
    X ve Y arasındaki çift yönlü Öklid mesafesini hesaplar.
    X shape: (n_samples_X, n_features)
    Y shape: (n_samples_Y, n_features)
    Dönüş shape: (n_samples_X, n_samples_Y)
    """
    # (X - Y)^2 = X^2 + Y^2 - 2*X*Y
    X_sq = np.sum(X**2 , axis=1 , keepdims=True)
    Y_sq = np.sum(Y**2 , axis=1 , keepdims=True)

    distances_sq = X_sq + Y_sq.T - 2 * np.dot(X, Y.T)
        
    # Sayısal hatalar nedeniyle (floating point) çok küçük negatif değerler oluşabilir,
    # bunları 0'a eşitleyelim ki karekök hata vermesin.
    distances_sq = np.maximum(distances_sq, 0)
    
    return np.sqrt(distances_sq)