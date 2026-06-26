import numpy as np 

def r2_score(y_true : np.ndarray , y_pred : np.ndarray) -> float:
    """
    R-kare (Belirlilik Katsayısı) skorunu hesaplar.
    
    Parametreler
    ----------
    y_true : ndarray
        Gerçek hedef değerler.
    y_pred : ndarray
        Modelin tahmin ettiği değerler.
        
    Döndürür
    -------
    float
        R² skoru. En iyi değer 1.0'dır.
    """

    y_true = np.asarray(y_true , dtype=np.float64)
    y_pred = np.asarray(y_pred , dtype=np.float64)
    
    
    #Residual Sum of Squares
    ss_res = np.sum((y_true - y_pred) **2)
    #Total Sum of Squares
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    return 1.0 - (ss_res / ss_tot)