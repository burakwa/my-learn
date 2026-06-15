import numpy as np 
from typing import Union
from ..base import BaseEstimator, RegressorMixin

class LinearRegression(BaseEstimator , RegressorMixin):
    """
    Sıradan En Küçük Kareler (Ordinary Least Squares) Lineer Regresyon modeli.
    
    Bu model, bağımsız değişkenler (X) ile bağımlı değişken (y) arasındaki 
    doğrusal ilişkiyi, hata kareleri toplamını minimize ederek öğrenir.
    
    Parametreler
    ----------
    fit_intercept : bool, default=True
        Hesaplamada bir sabit (bias / kesim noktası) eklenip eklenmeyeceğini belirler.
        False ise, verinin zaten merkezlenmiş olduğu varsayılır.
        
    Örnekler
    --------
    >>> import numpy as np
    >>> from mylearn.linear_model import LinearRegression
    >>> X = np.array([[1], [2], [3]])
    >>> y = np.array([2, 4, 6])
    >>> model = LinearRegression().fit(X, y)
    >>> model.predict([[4]])
    array([8.])
    """

    def __init__(self , fit_intercept: bool = True):
        self.fit_intercept = fit_intercept

        self.coef_ : Union[np.ndarray, None] = None
        self.intercept_ : Union[float , None] = None
        # Modelin eğitilip eğitilmediğini takip etmek için bir bayrak
        self.is_fitted_: bool = False
    
    def fit(self , X:np.ndarray , y:np.ndarray) -> 'LinearRegression':
        """
        Modeli eğitim verisine göre eğitir (katsayıları öğrenir).
        
        Parametreler
        ----------
        X : ndarray of shape (n_samples, n_features)
            Eğitim verisi.
        y : ndarray of shape (n_samples,)
            Hedef değerler.
            
        Döndürür
        -------
        self : object
            Eğitilmiş modelin kendisi (zincirleme metod çağrıları için).
        """
        # 1. Girdi Doğrulama (Input Validation)
        X = np.asarray(X , dtype=np.float64)
        y = np.asarray(y , dtype=np.float64)

        if X.ndim !=2:
            raise ValueError(f"X 2 boyutlu bir dizi olmalıdır, ancak {X.ndim} boyutlu verildi.")
        if y.ndim !=1:
            raise ValueError(f"y 1 boyutlu bir dizi olmalıdır, ancak {y.ndim} boyutlu verildi.")
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"X ve y'nin örnek (sample) sayıları eşleşmiyor: {X.shape[0]} != {y.shape[0]}")

        # 2. Intercept (Bias) İşlemleri
        if self.intercept_:
            X_b = np.c_[np.ones((X.shape[0], 1)) , X]
        else:
            X_b = X
            self.intercept_ = 0.0
        
        # 3. Modeli Eğit (En Küçük Kareler Çözümü)
        # NOT: Manuel olarak (X^T * X)^-1 * X^T * y hesaplamak sayısal olarak kararsızdır.
        # Bunun yerine numpy'ın optimize edilmiş ve kararlı olan lstsq fonksiyonunu kullanıyoruz.

        """
        | Değişken    | Anlam                              |
        | ----------- | ---------------------------------- |
        | `weights`   | modelin öğrendiği coef + intercept |
        | `residuals` | toplam hata                        |
        | `rank`      | veri yapısının gücü                |
        | `s`         | teknik matris bilgisi              |

        """
        weights, residuals, rank, s = np.linalg.lstsq(X_b , y , rcond=None)

        if self.fit_intercept:
            self.intercept_ = float(weights[0])
            self.coef_ = weights[1:]
        else:
            self.coef_ = weights
        self.is_fitted_ = True
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Eğitilmiş model kullanarak yeni veriler için tahminlerde bulunur.
        
        Parametreler
        ----------
        X : ndarray of shape (n_samples, n_features)
            Tahmin yapılacak veriler.
            
        Döndürür
        -------
        y_pred : ndarray of shape (n_samples,)
            Tahmin edilen hedef değerler.
        """

        if not getattr(self , "is_fitted_" , False):
            raise RuntimeError(
                "Bu LinearRegression örneği henüz eğitilmedi. "
                "Lütfen tahmin yapmadan önce .fit(X, y) metodunu çağırın."
            )
        
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"X 2 boyutlu bir dizi olmalıdır, ancak {X.ndim} boyutlu verildi.")

        # Tahmin hesaplama: y = X * coef + intercept
        y_pred = X.dot(self.coef_)
        if self.fit_intercept:
            y_pred += self.intercept_

        return y_pred