# 🧠 mylearn

> Makine öğrenmesi algoritmalarını, matematiğini ve Python paketleme ekosistemini derinlemesine anlamak amacıyla sıfırdan geliştirilen hobi ve öğrenme odaklı bir kütüphane.

## 🚧 Proje Durumu (Work in Progress)

Bu proje **aktif olarak geliştirilmektedir**. Temelleri sağlamlaştırmak, yeni algoritmalar eklemek, test kapsamlılığını artırmak ve modern Python araçlarını (Poetry, pytest, CI/CD) öğrenmek için sürekli üzerinde çalışıyorum. 

⚠️ **Önemli Not:** Bu kütüphane tamamen eğitim, keşif ve "içeriği görmek" (under the hood) amaçlıdır. `scikit-learn` veya `xgboost` gibi kütüphanelerin yerini tutması veya üretim (production) ortamında kullanılması **kesinlikle amaçlanmamıştır**.

## 🎯 Neden Bu Projeyi Geliştiriyorum?

Hazır kütüphaneler harika olsa da, bir algoritmayı en temel matematiksel haliyle (örneğin gradyan iniş veya ağaç bölme kriterleri) kodlamak, makine öğrenmesinin mantığını kavramak için paha biçilemez bir deneyim. Ayrıca bu proje bana sadece algoritmaları değil; modern Python paket yönetimi (`Poetry`), test yazımı (`pytest`), tip güvenliği ve açık kaynak standartlarını da öğretiyor.

## ✨ Mevcut Özellikler

Kütüphane aktif olarak büyümektedir. Şu an bulunan ve testleri yazılmış modüller:

- Lineer Regresyon : https://medium.com/@burakkilnnc/ridge-regresyon-ve-linear-regresyon-399aa1c9af19
- Ridge Regresyon : https://medium.com/@burakkilnnc/ridge-regresyon-ve-linear-regresyon-399aa1c9af19
- K-En Yakın Komşu (k-NN)
- Karar ağaçları (decision tree) : https://medium.com/@burakkilnnc/detaylar%C4%B1yla-decisiontreeclassifier-nedir-nas%C4%B1l-kullan%C4%B1l%C4%B1r-6a481615f0e0
- Lojistik regresyon
- Lasso Regresyon : https://medium.com/@burakkilnnc/detaylar%C4%B1yla-lasso-regresyon-nedir-ve-nas%C4%B1l-%C3%A7al%C4%B1%C5%9F%C4%B1r-245972715e21
- ElasticNet
*(Yeni algoritmalar ve modüller eklendikçe bu liste güncellenecektir.)*

## 🛠️ Kurulum ve Geliştirme

Bu projeyi kendi makinenizde incelemek veya geliştirmeye katkıda bulunmak isterseniz:

1. Depoyu klonlayın:
   ```bash
   git clone https://github.com/burakwa/my-learn.git
   cd mylearn-project
   ```
2. Gerkli Kütüphaneleri Yükleyin 
   ```bash
   poetry install 
   ```
3. Testleri Çalıştırmak İçin
   ```bash
   poetry run pytest
   ```