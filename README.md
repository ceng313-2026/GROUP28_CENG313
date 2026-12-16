# GROUP28_CENG313
CENG313 dersi için hazırladığımız bu projede Kaggle'daki LLM Classification Finetuning yarışmasını seçtik.
Yarışma bağlantısı: https://www.kaggle.com/competitions/llm-classification-finetuning
Grup üyeleri:
Eren Ülger-23118080034
Furkan Demiröz-23118080009

Projenin amacı:
Veride kullanıcı soruları, iki farklı dil modelinin cevapları ve kullanıcı tercihleri bulunmaktadır. Amaç, verilen soru ve cevaplara göre kullanıcının A cevabını mı, B cevabını mı tercih edeceğini veya beraberlik sonucunu tahmin etmektir.

Kullandığımız veri setinin özellikleri:
Eğitim dosyasında 57.477 satır ve 9 sütun bulunmaktadır. Kullanılan temel sütunlar:
- prompt: Kullanıcının soruları.
- response_a ve response_b: İki modelin cevapları.
- winner_model_a, winner_model_b ve winner_tie: Kullanıcı tercihini gösteren etiketler.
Soru ve cevap sütunları JSON biçimindeki metinlerden oluşmaktadır. Bunları Python listelerine dönüştürdük. Hedef sınıfları A kazanır için 0, B kazanır için 1, beraberlik için 2 olarak tanımladık.

Assignment 1: EDA ve başlangıç modeli
Bu bölümde:
- Veri tiplerini, eksik değerleri ve tekrar eden kayıtları kontrol ettik.
- Hedef etiketlerinin ve JSON yapısının geçerliliğini inceledik.
- Sınıf dağılımı, kelime sayıları ve konuşma turu sayıları için grafikler hazırladık.
- Veriyi eğitim ve doğrulama bölümlerine ayırdık.

## Assignment 2: Önerilen Çözüm ve Değerlendirme

### Yaklaşım ve Mimari
1. ödevde kurulan `GroupShuffleSplit(test_size=0.20, random_state=42)` bölünmesi (46.007 eğitim, 11.470 doğrulama) birebir korunmuş ve test verisinde bulunmayan `model_a` / `model_b` sütunları veri sızıntısını önlemek amacıyla çıkarılmıştır.

Önerilen çözüm dört ana bileşenden oluşmaktadır:
- **Simetri Tabanlı Veri Artırma (A/B Swap):** Yalnızca eğitim setine uygulanarak (`46.007 -> 92.014` satır) pozisyon yanlılığı azaltılmıştır.
- **Karşılaştırmalı Özellik Mühendisliği (`src/features.py`):** Tüm konuşma ve son tur için kelime/karakter uzunluk farkları ve oranları, mutlak uzunluk farkları (beraberlik sinyali), Markdown biçimlendirme sayıları (kod bloğu, madde işareti, başlık, kalın yazı), boş/null tur ve reddetme (refusal) sayaçları ile yalnızca eğitim seti üzerinde eğitilmiş TF-IDF kosinüs benzerlikleri dahil toplam **53 özellik** üretilmiştir.
- **Çok Aileli Modelleme ve TTA (`src/train_gbdt.py` & `src/train_transformer.py`):** Yapısal özellikler üzerinde **LightGBM** ve **CatBoost** modelleri, metin anlamsallığını yakalamak üzere bütçeli Head+Tail kırpma uygulanan fine-tuned **RoBERTa-base** modeli eğitilmiştir. Doğrulama ve test aşamasında `(A, B)` ve `(B, A)` tahminlerinin ortalaması alınarak **Test-Time Augmentation (TTA)** uygulanmıştır.
- **Ağırlıklı Ensemble (`src/evaluate.py`):** Farklı model ailelerinin olasılık tahminleri doğrulama Log Loss değerini en aza indirecek şekilde birleştirilmiştir.

### Doğrulama Sonuçları (Ablation Study)
Detaylı sonuç tablosu `results/comparison_table.csv`, görseller `results/figures/` ve test tahminleri `results/submission.csv` altında yer almaktadır.

| Model / Deney | Val Log Loss | Val Accuracy | Val Macro-F1 |
| :--- | :---: | :---: | :---: |
| Baseline (Ödev 1 - Dummy prior) | 1.0976 | %34.80 | 0.1721 |
| Deney 1: Uzunluk Özellikleri (18) + LightGBM + TTA | 1.0529 | %44.86 | 0.4422 |
| Deney 2: 53 Özellik + A/B Swap + LightGBM + TTA | 1.0339 | %46.40 | 0.4560 |
| Deney 3: 53 Özellik + A/B Swap + CatBoost + TTA | 1.0327 | %46.75 | 0.4597 |
| Deney 4: Fine-Tuned RoBERTa-base + Head/Tail + TTA | 1.0768 | %41.18 | 0.4120 |
| **Önerilen Çözüm (Final Weighted Ensemble)** | **1.0310** | **%47.17** | **0.4640** |
