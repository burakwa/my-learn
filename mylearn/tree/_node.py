from typing import Optional , Any

class Node:
    """Karar ağacındaki her bir düğümü temsil eden sınıf."""
    def __init__(self , feature: Optional[int] = None,
                 threshold: Optional[float] = None, 
                 left: Optional["Node"] = None,
                 right: Optional["Node"] = None,
                value: Optional[Any] = None) -> None:
        self.feature = feature #Bölme yapılacak sütunun indeksidir.      
        self.threshold = threshold  #Karşılaştırma eşiğidir.
        self.left = left #Koşul doğruysa gidilecek alt düğüm.           
        self.right = right #Koşul yanlışsa gideleceğin düğümdür           
        self.value = value # Yaprak düğümlerde saklanan sonuçtur.
              
    def is_leaf_node(self) -> bool:
        """Düğümün yaprak olup olmadığını kontrol eder."""
        return self.value is not None

        