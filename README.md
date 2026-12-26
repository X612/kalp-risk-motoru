# Kalp Hastalıkları Tespit Yapay Zeka Motoru (`kalp-risk`)

**Framingham Kalp Çalışması** açık erişimli kohort verisi (`n = 4.240`) üzerinde bireylerin **10 yıl içinde koroner kalp hastalığına (`TenYearCHD`) yakalanma riskini** rutin klinik ve demografik ölçümlerden tahmin eden; **veri sızıntısına izin vermeyen (leakage-free)**, **olasılık kalibrasyonu doğrulanmış** ve **SHAP ile açıklanabilir** makine öğrenmesi projesi.

> **Klinik Uyarı:** Bu yazılım tıbbi tanı koyma aracı değildir ve hekim değerlendirmesinin yerini tutmaz. Yalnızca bireysel risk farkındalığı oluşturmak ve koruyucu sağlık / hekime yönlendirme süreçlerini desteklemek amacıyla geliştirilmiştir.

---

## İçindekiler

1. [Projenin Amacı ve Öne Çıkan Katkıları](#1-projenin-amacı-ve-öne-çıkan-katkıları)
2. [Proje Klasör ve Dosya Yapısı](#2-proje-klasör-ve-dosya-yapısı)
3. [Veri Seti ve Veri Kalitesi Denetimi](#3-veri-seti-ve-veri-kalitesi-denetimi)
4. [Ön İşleme Mimarisi (`preprocessing.py`)](#4-ön-işleme-mimarisi-preprocessingpy)
5. [Deneysel Düzen ve Çapraz Doğrulama Stratejisi](#5-deneysel-düzen-ve-çapraz-doğrulama-stratejisi)
6. [Modelleme Bulguları ve Karşılaştırmalar](#6-modelleme-bulguları-ve-karşılaştırmalar)
   - [6.1 Ön İşleme ve Özellik Seçimi Deneyleri](#61-ön-işleme-ve-özellik-seçimi-deneyleri)
   - [6.2 Model Ailelerinin Karşılaştırması](#62-model-ailelerinin-karşılaştırması)
   - [6.3 Sınıf Dengesizliği ve Olasılık Kalibrasyonu Analizi](#63-sınıf-dengesizliği-ve-olasılık-kalibrasyonu-analizi)
   - [6.4 Ayrılmış Test Kümesi ve Framingham (2008) Kıyaslaması](#64-ayrılmış-test-kümesi-ve-framingham-2008-kıyaslaması)
   - [6.5 Klinik Karar Eşiği Analizi](#65-klinik-karar-eşiği-analizi)
   - [6.6 Alt Grup Adalet Analizi ve Karar Eğrisi Analizi (DCA)](#66-alt-grup-adalet-analizi-ve-karar-eğrisi-analizi-dca)
7. [Açıklanabilirlik: Katsayılar, Odds Ratio ve Tam SHAP Analizi](#7-açıklanabilirlik-katsayılar-odds-ratio-ve-tam-shap-analizi)
8. [Üretilen Görseller (`figures/`)](#8-üretilen-görseller-figures)
9. [Dağıtım Paketi (`models/`), Web Arayüzü (`app.py`) ve Otomatik Testler](#9-dağıtım-paketi-models-web-arayüzü-apppy-ve-otomatik-testler)
10. [Kurulum, Çalıştırma ve Canlı Bulut Yayını](#10-kurulum-çalıştırma-ve-canlı-bulut-yayını)
11. [Sınırlılıklar ve Gelecek Çalışmalar](#11-sınırlılıklar-ve-gelecek-çalışmalar)
12. [Kaynaklar](#12-kaynaklar)

---

## 1. Projenin Amacı ve Öne Çıkan Katkıları

Literatürde Framingham veri seti üzerinde yapılan birçok makine öğrenmesi çalışmasında:
- `SMOTE` gibi sınıf dengeleme yöntemleri eğitim/test ayrımından önce tüm veriye uygulanarak **veri sızıntısına (data leakage)** yol açılmakta,
- Dengesiz veride yanıltıcı olan klasik **doğruluk (accuracy)** ölçütüne odaklanılmakta,
- Tahmin edilen risk yüzdelerinin gerçek gözlemlenen riskle tutarlılığı (**olasılık kalibrasyonu**) göz ardı edilmektedir.

Bu proje, söz konusu metodolojik sorunları gidererek aşağıdaki katkıları sunar:

1. **Alan Bilgisine Dayalı Eksik Veri Doldurma (`ClinicalImputer`):** `cigsPerDay` sütunundaki 29 eksik değerin tamamının aktif sigara içicilerine ait olduğu saptanmış; genel medyan (`0`) ile yanlışlıkla "sigara içmiyor" etiketi basmak yerine sigara, hipertansiyon ve diyabet durumuna göre koşullu doldurma uygulanmıştır.
2. **Sızıntısız Çift Düzeyli Doğrulama:** `%20` test kümesi (`n = 848`) tüm ön işleme, özellik seçimi, hiperparametre ve eşik belirleme adımlarından izole tutulmuş; eğitim kümesinde hem 5 katlı `StratifiedKFold` hem de 5×5 tekrarlı `RepeatedStratifiedKFold` (25 kat) kullanılmıştır.
3. **Kalibrasyon Kanıtı:** `SMOTE`, `class_weight='balanced'` ve `scale_pos_weight` yöntemlerinin ROC-AUC'yi artırmadığı, buna karşılık Brier skorunu `0,115` → `0,209` düzeyine bozarak risk olasılıklarını yapay biçimde şişirdiği deneysel olarak gösterilmiştir.
4. **Sadeleştirilmiş 8 Çekirdek Değişkenli Final Model:** 15 girdi değişkeni L1/L2/ElasticNet analizleriyle **8 rutin klinik değişkene** indirilmiş; daha az girdiyle hem çapraz doğrulama başarımı artırılmış (`5×5 CV ROC-AUC: 0,736 ± 0,022`) hem de test kümesinde yanlış alarm sayısı azaltılmıştır (`251` → `236`).
5. **Klasik Klinik Skor Kıyaslaması, Alt Grup Adaleti ve Karar Eğrisi Analizi (DCA):** Final model, **D'Agostino vd. (2008)** ofis tabanlı (BMI kullanan) Framingham 10 yıllık CVD risk denklemi ile aynı test kümesinde kıyaslanmış (`Test ROC-AUC ≈ 0,70`); **TRIPOD+AI** rehberi doğrultusunda cinsiyet/yaş alt gruplarında adalet denetimi ve **Karar Eğrisi Analizi (DCA)** ile `%14,8` eşiğinde 100 kişide **23,7 gereksiz sevki önlediği** gösterilmiştir.
6. **Doğrulanmış Türkçe Klinik Karar Destek Web Arayüzü ve Test Paketi:** Saf `scikit-learn` boru hattı (`models/final_model.joblib`), bireysel lokal SHAP açıklaması, *"Ya Değiştirirsem?"* yaşam tarzı simülatörü, acil klinik sınır uyarıları, indirilebilir `.html` hasta özeti ve QR paylaşım modülü içeren Türkçe Streamlit arayüzüne (`app.py`) dönüştürülmüş ve `9/9` otomatik birim/entegrasyon testiyle (`tests/test_kalp_risk.py`) doğrulanmıştır.

---

## 2. Proje Klasör ve Dosya Yapısı

```text
kalp-risk/
├── framingham_heart_study.csv     # Framingham Kalp Çalışması ham veri seti (4.240 satır, 16 sütun)
├── app.py                         # Türkçe Streamlit klinik karar destek arayüzü, lokal SHAP ve yaşam tarzı simülatörü
├── preprocessing.py               # Sızıntısız ClinicalImputer, sütun seçiciler ve Framingham 2008 risk fonksiyonu
├── clinical_evaluation.py         # TRIPOD+AI alt grup adalet analizi (cinsiyet/yaş) ve Karar Eğrisi Analizi (DCA)
├── qr_utils.py                    # Harici paket gerektirmeyen saf Python ISO/IEC 18004 PNG QR kod üreticisi
├── kalp-risk.ipynb                # Baştan sona EDA, ön işleme deneyleri, modelleme, kalibrasyon, DCA ve SHAP defteri
├── update_report_docx.py          # Akademik raporu OpenXML stillerini koruyarak güncelleyen otomasyon betiği
├── proje_raporu_final.docx        # Tüm bulgular, literatür kaynakları ve arayüz görselleriyle tamamlanmış final rapor
├── proje_raporu_taslak.docx       # Güncellenmiş proje raporu kopyası
├── DEPLOYMENT.md                  # Streamlit Community Cloud canlı yayın ve jüri poster QR kod kılavuzu
├── requirements.txt               # Bulut ve yerel kurulum için taşınabilir Python bağımlılık listesi
├── .gitignore                     # Sanal ortam ve geçici dosyaları dışlayan Git yapılandırması
├── .streamlit/
│   └── config.toml                # Kurumsal tıbbi arayüz renk ve tema yapılandırması
├── README.md                      # Projeyle ilgili tüm teknik ve bilimsel detayları içeren ana dokümantasyon
├── AGENTS.md                      # AI asistanı görev ve model seçimi çalışma kuralları
├── tests/
│   └── test_kalp_risk.py          # Veri sızıntısı, klinik monotonluk, SHAP toplamsallığı ve UI entegrasyon testleri (9/9)
├── models/
│   ├── final_model.joblib         # Dağıtıma hazır Pipeline (StandardScaler + LogisticRegression, C=0.05, 8 özellik)
│   ├── model_metadata.json        # Model metrikleri, karar eşiği (0.148), özellik listesi ve varsayılan medyanlar
│   └── clinical_evaluation_summary.json # Test kümesi alt grup adalet ve DCA sayısal doğrulama çıktıları
├── figures/
│   ├── eda_boxplots.png           # Eğitim kümesi sayısal değişken kutu grafikleri (aykırı değer analizi)
│   ├── eda_correlation.png        # Eğitim kümesi değişkenler arası korelasyon ısı haritası
│   ├── model_comparison.png       # 13 modelin 5×5 tekrarlı CV ROC-AUC karşılaştırma grafiği
│   ├── roc_pr_curves.png          # Test kümesi ROC ve Precision-Recall eğrileri (Final vs Baseline vs Framingham 2008)
│   ├── calibration_curve.png      # SMOTE ve sınıf ağırlıklandırmanın kalibrasyon eğrisi üzerindeki etkisi
│   ├── shap_bar.png               # Test kümesi ortalama mutlak SHAP değişken önem sıralaması
│   ├── shap_summary.png           # Test kümesi SHAP özet (beeswarm) grafiği
│   ├── subgroup_fairness.png      # Cinsiyet ve yaş alt gruplarında ROC-AUC ve E/O kalibrasyon adalet analizi
│   ├── decision_curve_dca.png     # Karar Eğrisi Analizi (DCA): Final Model vs Framingham 2008 vs SMOTE'lu Model
│   ├── streamlit_ui_showcase.png  # Türkçe Streamlit klinik karar destek arayüzü tam görünüm ekran görüntüsü
│   └── deployment_qr.png          # Jüri sunumu ve poster paylaşımı için üretilmiş yüksek çözünürlüklü QR kod
└── venv/                          # Python sanal ortamı
```

---

## 3. Veri Seti ve Veri Kalitesi Denetimi

- **Kaynak:** Framingham Heart Study açık erişimli kohort veri seti (`framingham_heart_study.csv`)
- **Örneklem Boyutu:** `4.240` katılımcı, `16` sütun (`15` öznitelik + `1` hedef değişken)
- **Tekrar Eden Kayıt:** `0` (tekrar eden satır yoktur)
- **Hedef Dağılımı (`TenYearCHD`):**
  - `0` (10 yıl içinde KKH gelişmedi): **3.596 kişi (%84,8)**
  - `1` (10 yıl içinde KKH gelişti): **644 kişi (%15,2)**

### Değişken Sözlüğü

| Değişken | Tür | Final Modelde mi? | Eksik Sayısı (%) | Açıklama |
| :--- | :--- | :---: | :---: | :--- |
| `male` | İkili (0/1) | **Evet** | 0 (%0,00) | Cinsiyet (`1`: Erkek, `0`: Kadın) |
| `age` | Sayısal (yıl) | **Evet** | 0 (%0,00) | Katılımcının yaşı |
| `education` | Sıralı (1–4) | Hayır | 105 (%2,48) | Eğitim düzeyi |
| `currentSmoker` | İkili (0/1) | Hayır | 0 (%0,00) | Aktif sigara kullanım durumu (`cigsPerDay` ile yüksek tekrarlı) |
| `cigsPerDay` | Sayısal (adet/gün) | **Evet** | 29 (%0,68) | Günde içilen ortalama sigara adedi |
| `BPMeds` | İkili (0/1) | **Evet** | 53 (%1,25) | Antihipertansif (tansiyon) ilaç kullanımı |
| `prevalentStroke` | İkili (0/1) | **Evet** | 0 (%0,00) | Geçirilmiş inme (felç) öyküsü |
| `prevalentHyp` | İkili (0/1) | Hayır | 0 (%0,00) | Mevcut hipertansiyon tanısı (`sysBP`/`BPMeds` ile ilişkili) |
| `diabetes` | İkili (0/1) | Hayır | 0 (%0,00) | Mevcut diyabet tanısı (`glucose` ile ilişkili) |
| `totChol` | Sayısal (mg/dL) | **Evet** | 50 (%1,18) | Toplam serum kolesterol düzeyi |
| `sysBP` | Sayısal (mmHg) | **Evet** | 0 (%0,00) | Sistolik (büyük) kan basıncı |
| `diaBP` | Sayısal (mmHg) | Hayır | 0 (%0,00) | Diyastolik (küçük) kan basıncı (`sysBP` ile yüksek korelasyonlu) |
| `BMI` | Sayısal (kg/m²) | Hayır | 19 (%0,45) | Vücut kitle indeksi (Framingham 2008 ofis skorunda kullanılır) |
| `heartRate` | Sayısal (atım/dk) | Hayır | 1 (%0,02) | İstirahat kalp atış hızı |
| `glucose` | Sayısal (mg/dL) | **Evet** | 388 (%9,15) | Kan şekeri (glikoz) düzeyi |
| `TenYearCHD` | İkili (0/1) | *Hedef* | 0 (%0,00) | 10 yıllık koroner kalp hastalığı gelişimi |

### Tespit Edilen 3 Kritik Klinik Tutarlılık Bulgusu

1. **Aktif Sigara İçicilerinde `cigsPerDay` Eksikliği:** `cigsPerDay` değişkenindeki **29 eksik kaydın tamamı** `currentSmoker == 1` (aktif içici) olan bireylere aittir. Standart genel medyan (`0,0`) ile doldurma yapıldığında bu 29 aktif içici modele yanlışlıkla "sigara içmiyor" olarak girmektedir.
2. **Diyabetik Katılımcılarda `glucose` Eksikliği:** `diabetes == 1` olan 109 katılımcının 4'ünde glikoz değeri eksiktir; diyabetli ve diyabetsiz bireylerin glikoz medyanları büyük fark gösterdiğinden (`147,5 mg/dL` vs `78,0 mg/dL`) koşullu medyan gereklidir.
3. **Hipertansiyon ve İlaç Tutarlılığı:** `BPMeds == 1` olan 124 katılımcının tamamında `prevalentHyp == 1` mevcuttur; dolayısıyla hipertansiyonu olmayanlarda (`prevalentHyp == 0`) eksik `BPMeds` değerinin `0` olduğu kesindir.

---

## 4. Ön İşleme Mimarisi (`preprocessing.py`)

Hem Jupyter defterinde hem de üretim ortamında tekrarlanabilir ve sızıntısız çalışması için özel dönüştürücüler `preprocessing.py` modülünde `scikit-learn` uyumlu (`BaseEstimator`, `TransformerMixin`) olarak tanımlanmıştır:

- **`CORE_FEATURES`:** Final modelde kullanılan 8 çekirdek klinik değişken:
  `["male", "age", "cigsPerDay", "BPMeds", "prevalentStroke", "totChol", "sysBP", "glucose"]`
- **`ClinicalImputer`:** Yalnızca eğitim katı (`fit`) üzerinden istatistik öğrenerek veri sızıntısını önleyen koşullu doldurucu:
  - `cigsPerDay` eksikse: `currentSmoker == 1` için eğitimdeki içici medyanı (`20,0`), `currentSmoker == 0` için `0,0`.
  - `BPMeds` eksikse: `prevalentHyp == 0` için `0,0`, `prevalentHyp == 1` için eğitimdeki hipertansif mod değeri (`0,0`).
  - `glucose` eksikse: `diabetes == 0` için `78,0`, `diabetes == 1` için `147,5`.
  - Diğer tüm sütunlardaki eksikler: ilgili sütunun eğitim kümesi medyanı.
- **`ColumnSelector` & `DropColumns`:** `Pipeline` içinde güvenli özellik alt kümesi seçimi ve sütun çıkarma işlemleri.
- **`framingham_office_risk(df_in)`:** D'Agostino vd. (2008, *Circulation*) makalesindeki cinsiyete özgü katsayıları (`ln(age)`, `ln(BMI)`, `ln(sysBP)` × ilaç durumu, sigara ve diyabet) kullanarak laboratuvar HDL gerektirmeyen 10 yıllık ofis tabanlı CVD risk olasılığını hesaplar.

---

## 5. Deneysel Düzen ve Çapraz Doğrulama Stratejisi

- **Eğitim / Test Ayrımı (`random_state = 42`, tabakalı / stratified):**
  - **Eğitim Kümesi (`%80`):** `3.392` katılımcı (`515` pozitif, `%15,18`)
  - **Test Kümesi (`%20`):** `848` katılımcı (`129` pozitif, `%15,21`) — *Yalnızca en son aşamada tek seferlik değerlendirme için kullanılmıştır.*
- **Çapraz Doğrulama (Eğitim Kümesi Üzerinde):**
  - `cv5`: 5 katlı `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
  - `rc`: 5×5 tekrarlı `RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)` (toplam 25 değerlendirme katı)
- **Önceki Sürümlere Göre Giderilen Teknik Hatalar:**
  1. Dengesiz veride bozuk olasılık sıralaması üreten `SVC(probability=True)` yerine `CalibratedClassifierCV(LinearSVC / SVC)` kullanıldı.
  2. Yakınsama sorunu yaşayan çok katmanlı `MLPClassifier` yerine L2 düzenlileştirmeli (`alpha=3.0`, `hidden_layer_sizes=(16,)`) mimari kuruldu.
  3. Eksik değer yayan türetilmiş özellikler ve çoklu doğrusallık (`sysBP`–`diaBP`, `currentSmoker`–`cigsPerDay`) L1/ElasticNet ve çekirdek özellik seçimiyle temizlendi.

---

## 6. Modelleme Bulguları ve Karşılaştırmalar

### 6.1 Ön İşleme ve Özellik Seçimi Deneyleri

5×5 tekrarlı çapraz doğrulama (25 kat) üzerinde farklı ölçekleme, eksik veri doldurma ve özellik seçimi boru hatlarının karşılaştırması:

| Deney / Boru Hattı | ROC-AUC (± std) | PR-AUC | Brier | Doğruluk |
| :--- | :---: | :---: | :---: | :---: |
| Orijinal Baseline (`Median + Std + LR C=1`) | 0,731 ± 0,022 | 0,361 | 0,116 | 0,855 |
| `MinMaxScaler + LR` | 0,733 ± 0,023 | 0,356 | 0,116 | 0,855 |
| `RobustScaler + LR` | 0,731 ± 0,022 | 0,362 | 0,116 | 0,856 |
| `KNNImputer (k=5) + LR` | 0,732 ± 0,022 | 0,361 | 0,116 | 0,855 |
| `IterativeImputer (MICE) + LR` | 0,732 ± 0,022 | 0,361 | 0,116 | 0,855 |
| `PCA (%95 varyans) + LR` | 0,733 ± 0,022 | 0,358 | 0,116 | 0,854 |
| `ClinicalImputer + PowerTransform + LR` | 0,730 ± 0,022 | 0,346 | 0,117 | 0,852 |
| `ClinicalImputer + Düzeltilmiş FE + LR` | 0,732 ± 0,022 | 0,361 | 0,116 | 0,855 |
| `ClinicalImputer + Std + LR (C=1.0)` | 0,732 ± 0,022 | 0,361 | 0,116 | 0,855 |
| `ClinicalImputer - (edu, smoker) + L2 (C=0.05)` | 0,734 ± 0,022 | 0,363 | 0,115 | 0,855 |
| `ClinicalImputer - (edu, smoker) + L1 (C=0.1)` | 0,734 ± 0,022 | 0,364 | 0,115 | 0,855 |
| `ClinicalImputer - (edu, smoker) + ENet (C=0.05)` | 0,734 ± 0,023 | 0,364 | 0,115 | 0,854 |
| **`ClinicalImputer + 8 Çekirdek Değişken + LR (C=0.05)`** | **0,736 ± 0,022** | **0,369** | **0,115** | **0,854** |

> **Yorum:** `PowerTransformer` aşırı yüksek glikoz gibi gerçek klinik uç risk sinyallerini sıkıştırdığı için PR-AUC'yi düşürmüştür (`0,361` → `0,346`). Buna karşılık gürültülü/tekrarlı değişkenlerin çıkarılması ve güçlü L2 düzenlileştirme (`C=0.05`) hem ROC-AUC hem PR-AUC hem de Brier skorunu eş zamanlı iyileştirmiştir.

### 6.2 Model Ailelerinin Karşılaştırması

| Model | SMOTE'lu (5-kat) | Ayarlı (5-kat) | Ayarlı (5×5 CV) | PR-AUC | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Lojistik Regresyon (8 çekirdek, C=0,05)** | — | **0,735 ± 0,031** | **0,736 ± 0,022** | **0,369** | **0,115** |
| Topluluk (`Voting: LR + MLP + GBC`) | — | 0,735 ± 0,032 | 0,736 ± 0,023 | 0,370 | 0,115 |
| Yapay Sinir Ağı (`MLPClassifier`) | 0,617 ± 0,020 | 0,734 ± 0,031 | 0,735 ± 0,023 | 0,365 | 0,115 |
| Lojistik Regresyon (`L1` otomatik, 13 değ.) | — | 0,733 ± 0,031 | 0,734 ± 0,022 | 0,364 | 0,115 |
| Lojistik Regresyon (`Baseline`, 15 değ.) | 0,729 ± 0,028 | 0,731 ± 0,030 | 0,731 ± 0,022 | 0,361 | 0,116 |
| LDA (`shrinkage=auto`) | — | 0,730 ± 0,031 | 0,732 ± 0,023 | 0,358 | 0,117 |
| Lineer SVM (`CalibratedClassifierCV`) | 0,590* | 0,730 ± 0,031 | 0,732 ± 0,022 | 0,359 | 0,116 |
| Random Forest | 0,708 ± 0,033 | 0,725 ± 0,032 | 0,725 ± 0,025 | 0,346 | 0,117 |
| Gradient Boosting (`max_depth=1`) | — | 0,722 ± 0,033 | 0,725 ± 0,025 | 0,353 | 0,117 |
| Extra Trees (düzenlileştirilmiş) | — | 0,722 ± 0,032 | 0,723 ± 0,024 | 0,342 | 0,118 |
| XGBoost | 0,695 ± 0,036 | 0,720 ± 0,034 | 0,723 ± 0,026 | 0,350 | 0,117 |
| Karar Ağacı | 0,671 ± 0,041 | 0,676 ± 0,028 | 0,674 ± 0,022 | 0,257 | 0,124 |
| RBF SVM (`CalibratedClassifierCV`) | — | 0,655 ± 0,031 | 0,648 ± 0,029 | 0,308 | 0,123 |

*\*Eski `SVC(probability=True)` boru hattı sonucu.*

> **Neden 8 Çekirdekli Lojistik Regresyon Seçildi?** Yumuşak oylama topluluğu (`LR+MLP+GBC`) ile aynı zirve başarımı (`0,736`) yakalamasına karşın çok daha sade, şeffaf, tek adımlı katsayı/OR yorumuna sahip ve düşük varyanslı olduğu için final model olarak seçilmiştir.

### 6.3 Sınıf Dengesizliği ve Olasılık Kalibrasyonu Analizi

| Yaklaşım (5×5 CV) | ROC-AUC (± std) | PR-AUC | Brier Skoru (Düşük = İyi) |
| :--- | :---: | :---: | :---: |
| **SMOTE'suz Lojistik Regresyon** | **0,732 ± 0,022** | **0,361** | **0,116** |
| SMOTE'lu Lojistik Regresyon | 0,730 ± 0,020 | 0,350 | 0,209 |
| `class_weight="balanced"` Lojistik Regresyon | 0,732 ± 0,022 | 0,356 | 0,208 |
| XGBoost (düzenli, ağırlıksız) | 0,723 ± 0,026 | 0,350 | 0,117 |
| XGBoost (`scale_pos_weight`) | 0,722 ± 0,025 | 0,344 | 0,208 |

- Kalibrasyon analizinde `SMOTE` ve sınıf ağırlıklandırma yöntemlerinin gerçekte **%25–37** bandında olan klinik riski **%60–78** olarak tahmin ettiği (olasılıkları sistematik olarak şişirdiği) kanıtlanmıştır. Sınıf dengesizliği olasılıkları bozmak yerine **doğru karar eşiği seçimi (`0,148`)** ile yönetilmiştir.

### 6.4 Ayrılmış Test Kümesi ve Framingham (2008) Kıyaslaması

Ayrılmış test kümesinde (`n = 848`, `129` pozitif; sabit olasılık tabanlı *naive* Brier = `0,129`) tek seferlik değerlendirme sonuçları:

| Model | Test ROC-AUC | %95 Bootstrap GA (1.000 tekrar) | PR-AUC | Brier | Brier Skill Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Orijinal Baseline LR (15 değişken) | 0,702 | `[0,657; 0,751]` | 0,299 | 0,121 | 0,059 |
| Otomatik L1 LR (13 değişken, `C=0.1`) | 0,701 | `[0,656; 0,750]` | 0,296 | 0,121 | 0,061 |
| **Final Model LR (8 çekirdek, `C=0.05`)** | **0,699** | **`[0,656; 0,749]`** | **0,292** | **0,122** | **0,058** |
| Framingham 2008 (Ofis / BMI tabanlı) | 0,703 | `[0,657; 0,752]` | 0,299 | 0,122 | 0,057 |

- Dört modelin test ROC-AUC değerleri `%95` güven aralıkları içinde tamamen örtüşmektedir (aralarındaki `0,001–0,004` fark istatistiksel olarak anlamlı değildir). Final modelimiz **15 yerine yalnızca 8 girdiyle** klasik Framingham 2008 skoruyla aynı ayırt edicilik gücüne ulaşmaktadır.

### 6.5 Klinik Karar Eşiği Analizi

- **Eşik Seçim Kuralı:** Test kümesine bakılmadan, eğitim kümesi 5 katlı OOF (out-of-fold) tahminlerinde **duyarlılık (recall) ≥ 0,70** koşulunu sağlayan en yüksek eşik seçilmiştir: **`threshold = 0,148`** (%14,8 risk).
- **Test Kümesi Karışıklık Matrisi (`threshold = 0,148`):**

| Gerçek \ Tahmin | Düşük Risk (`< 0,148`) | Yüksek Risk (`≥ 0,148`) | Toplam |
| :--- | :---: | :---: | :---: |
| **Sağlıklı (`TenYearCHD = 0`)** | `483` (TN) | `236` (FP) | `719` |
| **Hasta (`TenYearCHD = 1`)** | `49` (FN) | `80` (TP) | `129` |

- **Performans Özeti (`threshold = 0,148`):**
  - **Yakalanan Hasta (Duyarlılık / Recall):** `80 / 129` (**%62,0**) — *15 değişkenli baseline ile birebir aynı sayıda hasta yakalanmıştır.*
  - **Yanlış Alarm (False Positive):** `251`'den **`236`'ya düşmüştür** (15 daha az yanlış alarm).
  - **Özgüllük (Specificity):** **%67,2** (`483 / 719`)
  - **Kesinlik (Precision / PPV):** **%25,3** (`80 / 316`) — Genel prevalans `%15,2` olduğundan yüksek risk grubundaki bir bireyin hasta çıkma olasılığı taban orana göre **~1,67 kat** daha yüksektir.

### 6.6 Alt Grup Adalet Analizi ve Karar Eğrisi Analizi (DCA)

**TRIPOD+AI** (Collins vd., 2024) ve **Vickers & Elkin (2006)** klinik karar analizi ilkeleri doğrultusunda `clinical_evaluation.py` ile ayrılmış test kümesi üzerinde alt grup adalet ve net klinik fayda analizleri gerçekleştirilmiştir:

| Alt Grup | `n` | Pozitif | Gözlenen Risk (%) | Tahmin Ort. Risk (%) | `E/O` Oranı | ROC-AUC (%95 GA) | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tüm Test Kümesi** | 848 | 129 | 15,21 | 14,88 | **0,978** | 0,699 `[0,656; 0,749]` | 0,122 |
| **Kadın (`male = 0`)** | 482 | 52 | 10,79 | 12,31 | **1,141** | 0,680 `[0,604; 0,748]` | 0,095 |
| **Erkek (`male = 1`)** | 366 | 77 | 21,04 | 18,26 | **0,868** | 0,678 `[0,613; 0,744]` | 0,156 |
| **`< 50` Yaş** | 461 | 50 | 10,85 | 8,55 | **0,788** | 0,711 `[0,630; 0,784]` | 0,092 |
| **`≥ 50` Yaş** | 387 | 79 | 20,41 | 22,42 | **1,098** | 0,647 `[0,578; 0,714]` | 0,157 |

- **Alt Grup Dengesi:** Kadın (`0,680`) ve erkek (`0,678`) alt gruplarında ayırt edicilik neredeyse özdeştir; genel test kümesinde Beklenen/Gözlenen risk oranı (`E/O = 0,978`) ideale (`1,00`) çok yakındır.
- **Karar Eğrisi Analizi (DCA) Sonucu:** Final model `%5,5` ile `%33,5` arasındaki tüm klinik karar eşiklerinde hem *"Herkesi Sevk Et"* hem de *"Kimseyi Sevk Etme"* stratejilerinden daha yüksek **Net Klinik Fayda (Net Benefit)** üretmektedir. Seçilen `%14,8` eşiğinde `Net Benefit = 0,0460` (`Herkesi Sevk Et = 0,0048`) olup gerçek pozitif kaybı olmaksızın **her 100 bireyde 23,7 gereksiz ileri tetkik/sevk önlenmektedir**. Buna karşılık kalibrasyonu bozuk SMOTE'lu model `%15` üzerindeki eşiklerde aşırı yanlış pozitif üreterek negatif net faydaya düşmektedir.

---

## 7. Açıklanabilirlik: Katsayılar, Odds Ratio ve Tam SHAP Analizi

Final modelin standartlaştırılmış lojistik regresyon katsayıları (`β`), 1 standart sapma artış başına olasılık oranları (`Odds Ratio = exp(β)`) ve alt örnekleme yapılmaksızın tüm eğitim kümesi arka plan alınarak (`shap.LinearExplainer`, `max_samples = 3.392`) hesaplanan ortalama mutlak SHAP değerleri:

| Sıra | Değişken | Klinik Karşılığı | Std. Katsayı (`β`) | Odds Ratio (`exp β`) | Ort. `\|SHAP\|` |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | `age` | Yaş | +0,546 | **1,727** | **0,471** |
| 2 | `sysBP` | Sistolik Kan Basıncı (mmHg) | +0,350 | **1,419** | **0,269** |
| 3 | `male` | Erkek Cinsiyet (0/1) | +0,222 | **1,248** | **0,220** |
| 4 | `cigsPerDay` | Günlük Sigara Sayısı | +0,241 | **1,273** | **0,201** |
| 5 | `glucose` | Açlık/Rutin Kan Şekeri (mg/dL) | +0,179 | **1,195** | **0,088** |
| 6 | `totChol` | Toplam Kolesterol (mg/dL) | +0,103 | **1,109** | **0,081** |
| 7 | `BPMeds` | Tansiyon İlacı Kullanımı (0/1) | +0,073 | **1,076** | **0,026** |
| 8 | `prevalentStroke` | Geçirilmiş İnme Öyküsü (0/1) | +0,095 | **1,099** | **0,012** |

- Tüm katsayıların işareti kardiyoloji literatürüyle %100 uyumludur (pozitif yönlü risk artışı).
- İleri yaş ve yüksek sistolik kan basıncı bireysel tahminleri en güçlü sürükleyen iki ana faktördür; değiştirilebilir yaşam tarzı faktörleri arasında **günlük sigara tüketimi** ve **kan basıncı kontrolü** en yüksek etkiye sahiptir.

---

## 8. Üretilen Görseller (`figures/`)

`kalp-risk.ipynb` çalıştırıldığında `figures/` dizinine yüksek çözünürlüklü olarak kaydedilen analiz grafikleri:

1. **`figures/eda_boxplots.png`** — Eğitim kümesindeki 8 sayısal değişkenin dağılımı, çarpıklığı ve aykırı değerlerini gösteren kutu grafiği.
2. **`figures/eda_correlation.png`** — Eğitim kümesi değişkenleri arasındaki Pearson korelasyon matrisi (`sysBP`–`diaBP` ve `currentSmoker`–`cigsPerDay` arasındaki yüksek eşdoğrusallığı gösterir).
3. **`figures/model_comparison.png`** — 13 farklı makine öğrenmesi modelinin 5×5 tekrarlı çapraz doğrulama ROC-AUC ortalamaları ve standart sapmaları.
4. **`figures/roc_pr_curves.png`** — Ayrılmış test kümesinde Final Model (8 çekirdek), Orijinal Baseline (15 değişken) ve Framingham 2008 Ofis Skorunun ROC ve Precision-Recall eğrileri.
5. **`figures/calibration_curve.png`** — SMOTE'suz Final Model ile SMOTE'lu ve sınıf ağırlıklı (`class_weight='balanced'`, `scale_pos_weight`) modellerin olasılık kalibrasyon eğrileri.
6. **`figures/shap_bar.png`** — Test kümesi üzerinde tam arka planlı ortalama mutlak SHAP (`|SHAP|`) değişken önem sıralaması.
7. **`figures/shap_summary.png`** — Her bir değişken değerinin (düşük=mavi, yüksek=kırmızı) modelin log-olasılık çıktısını hangi yönde ve ne kadar etkilediğini gösteren SHAP özet (beeswarm) grafiği.
8. **`figures/subgroup_fairness.png`** — Cinsiyet ve yaş alt gruplarında ROC-AUC (%95 bootstrap GA) ve gözlenen vs. tahmin edilen ortalama risk (`E/O` kalibrasyonu) karşılaştırması.
9. **`figures/decision_curve_dca.png`** — Karar Eğrisi Analizi (DCA): Final Model, Framingham 2008 Ofis Skoru ve SMOTE'lu modelin eşik olasılıklara göre net klinik fayda eğrileri.
10. **`figures/streamlit_ui_showcase.png`** — Türkçe Streamlit klinik karar destek arayüzünün örnek hasta senaryosu, lokal SHAP ve yaşam tarzı simülatörü ekran görüntüsü.
11. **`figures/deployment_qr.png`** — Canlı uygulamaya mobil cihazlardan erişim için üretilen yüksek çözünürlüklü PNG QR kod.

---

## 9. Dağıtım Paketi (`models/`), Web Arayüzü (`app.py`) ve Otomatik Testler

### Türkçe Klinik Karar Destek Arayüzü (`app.py`)
`app.py` modülü son kullanıcılar ve hekim/jüri gösterimleri için **ilk açılışta tamamen boş başlayan**, ortalanmış iki adımlı (*1. Sağlık Bilgilerinizi Girin → 2. Değerlendirme Sonucunuz*) ve 3 detay sekmeli sade bir karar destek ortamı sunar:
1. **Sade Kişisel Risk Özeti & Doktor Uyarısı:** 8 rutin klinik girdi (veya isteğe bağlı tek tıkla örnek hasta profilleri) ile kalibre 10 yıllık KKH risk tahmini, açık tıbbi sorumluluk uyarısı, fizyolojik acil sınır uyarıları (`sysBP ≥ 180 mmHg`, `glucose ≥ 200 mg/dL`, inme öyküsü), opsiyonel Boy/Kilo (`BMI`) ile **D'Agostino vd. (2008)** ofis skoru yan yana kıyası ve indirilebilir `.html` sonuç raporu.
2. **Bu Sonuç Neden Çıktı? (Bireysel SHAP Analizi):** Riskinizi artıran ve düşüren değerlerin sade Türkçe özeti ile tam logit-toplamsal bireysel SHAP katkı grafiği.
3. **Yaşam Tarzı Simülatörü (Değerlerim Düzelirse?):** Sigarayı bırakma, büyük tansiyon, toplam kolesterol ve kan şekeri iyileştirmelerinin 10 yıllık riski ne kadar düşürdüğünü anlık simüle eder.
4. **Bilimsel Doğrulama & QR Paylaşım:** Alt grup adalet tablosunu, DCA ve kalibrasyon grafiklerini sunar; `qr_utils.py` ile canlı URL için anında yüksek çözünürlüklü PNG QR kod üretir.

### Otomatik Yazılım ve Klinik Mantık Testleri (`tests/test_kalp_risk.py`)
`python -m unittest discover -s tests -v` komutuyla çalışan **9 kapsamlı test**:
- Eğitim/test ayrımında **sıfır veri sızıntısı (zero data leakage)** ve koşullu eksik veri doldurma (`ClinicalImputer`) doğruluğu,
- 8 çekirdek değişkenin tamamında **klinik monotonluk** (diğer değişkenler sabitken risk faktörü artışının tahmini riski asla düşürmemesi),
- Lokal SHAP değerlerinin taban log-olasılıkla toplamının model logit çıktısına **tam matematiksel eşitliği** (`1e-9` hassasiyet),
- Framingham 2008 denklemi, DCA net fayda hesabı, klinik acil uyarı kuralları, `.html` rapor üretimi, PNG QR kod geçerliliği ve `app.py` başsız (headless) entegrasyon testi.

### Taşınabilir Model Paketi (`models/`)

Son kullanıcı arayüzünde 8 çekirdek klinik girdi doğrudan kullanıcıdan alınacağı için `models/final_model.joblib` dosyası herhangi bir özel modül (`preprocessing.py`) bağımlılığı gerektirmeyen saf `scikit-learn` `Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(C=0.05))])` nesnesi olarak kaydedilmiştir.

`models/model_metadata.json` içeriğindeki temel parametreler:
- **Özellik sırası (`features`):** `["male", "age", "cigsPerDay", "BPMeds", "prevalentStroke", "totChol", "sysBP", "glucose"]`
- **Karar eşiği (`threshold`):** `0.148`
- **Varsayılan eğitim medyanları (`default_medians`):** Eksik girdi durumunda güvenli geri dönüş değerleri (`age: 49`, `totChol: 234`, `sysBP: 128`, `glucose: 78` vb.).

### Python ile Örnek Tahmin Kodu

```python
import json
import joblib
import pandas as pd

# 1. Model ve meta veriyi yükle
model = joblib.load("models/final_model.joblib")
with open("models/model_metadata.json", encoding="utf-8") as f:
    meta = json.load(f)

# 2. Yeni birey verisi hazırla (8 çekirdek klinik değişken)
ornek_kisi = pd.DataFrame([{
    "male": 1,              # 1: Erkek, 0: Kadın
    "age": 55,              # Yaş
    "cigsPerDay": 20,       # Günlük sigara adedi
    "BPMeds": 0,            # Tansiyon ilacı (0: Hayır, 1: Evet)
    "prevalentStroke": 0,   # İnme öyküsü (0: Hayır, 1: Evet)
    "totChol": 245.0,       # Toplam kolesterol (mg/dL)
    "sysBP": 148.0,         # Sistolik kan basıncı (mmHg)
    "glucose": 95.0,        # Glikoz (mg/dL)
}])[meta["features"]]

# 3. 10 yıllık KKH olasılığını ve eşik kararını hesapla
risk_olasiligi = float(model.predict_proba(ornek_kisi)[0, 1])
yuksek_risk = risk_olasiligi >= meta["threshold"]

print(f"10 Yıllık KKH Tahmini Riski: %{risk_olasiligi * 100:.1f}")
print(f"Karar (Eşik %{meta['threshold'] * 100:.1f}): {'Yüksek Risk - Hekim Kontrolü Önerilir' if yuksek_risk else 'Düşük/Orta Risk'}")
```

---

## 10. Kurulum, Çalıştırma ve Canlı Bulut Yayını

Projede hazır bir Python sanal ortamı (`venv/`) ve taşınabilir `requirements.txt` dosyası bulunmaktadır. PowerShell üzerinden:

```powershell
# 1. Sanal ortamı etkinleştirin (veya sıfırdan kurun: pip install -r requirements.txt)
.\venv\Scripts\Activate.ps1

# 2. Türkçe Streamlit klinik karar destek arayüzünü başlatın
streamlit run app.py

# 3. Otomatik yazılım ve klinik mantık testlerini (9/9 test) çalıştırın
python -m unittest discover -s tests -v

# 4. İsteğe bağlı: Jupyter analiz defterini açın
jupyter lab kalp-risk.ipynb
```

**Canlı Bulut Yayını (Streamlit Community Cloud / QR Kod):** Uygulamayı birkaç dakika içinde ücretsiz canlı URL'ye taşımak ve sunum/poster QR kodunu indirmek için adım adım rehber [`DEPLOYMENT.md`](./DEPLOYMENT.md) dosyasında yer almaktadır.

---

## 11. Sınırlılıklar ve Gelecek Çalışmalar

### Sınırlılıklar
- **Popülasyon Genellenebilirliği:** Framingham kohortu ağırlıklı olarak beyaz Amerikalı katılımcılardan ve geçmiş on yıllardan oluşmaktadır; Türkiye popülasyonunda doğrudan klinik kullanım öncesinde yerel kohortlarla **dış doğrulama (external validation)** ve **yeniden kalibrasyon (recalibration / intercept-slope update)** yapılmalıdır.
- **HDL Kolesterol Eksikliği:** Açık CSV veri setinde HDL/LDL kolesterol ve HbA1c yer almadığı için laboratuvar tabanlı klasik Framingham denklemi yerine D'Agostino (2008) ofis tabanlı (BMI) sürümle kıyaslama yapılmıştır.
- **Test Kümesi Örneklem Genişliği:** Test kümesinde `129` pozitif vaka bulunduğundan ROC-AUC `%95` güven aralığı `[0,656; 0,749]` genişliğindedir.

### Tamamlanan Kilometre Taşları ve Gelecek Çalışmalar
- [x] **Türkçe Streamlit Karar Destek Arayüzü (`app.py`):** Bireysel lokal SHAP, *"Ya Değiştirirsem?"* yaşam tarzı simülatörü, Framingham 2008 ofis kıyası, klinik acil uyarılar, `.html` hasta özeti ve QR paylaşım modülü tamamlandı.
- [x] **TRIPOD+AI Klinik Doğrulama ve Otomatik Testler:** Cinsiyet/yaş alt grup adalet analizi, Karar Eğrisi Analizi (`clinical_evaluation.py`) ve `9/9` otomatik test paketi (`tests/test_kalp_risk.py`) tamamlandı.
- [x] **Final Proje Raporu (`proje_raporu_final.docx`):** Güncel DSÖ/TÜİK literatürü, DCA/adalet bulguları ve arayüz görselleriyle rapor sonlandırıldı.
- [ ] **Türkiye Çok Merkezli Dış Doğrulama:** Yerel kardiyoloji poliklinik verileri üzerinde kalibrasyon eğimi/kesişim güncellemesi ve HDL/HbA1c biyobelirteçlerinin entegrasyonu.

---

## 12. Kaynaklar

1. **Chawla, N. V., Bowyer, K. W., Hall, L. O. & Kegelmeyer, W. P. (2002).** SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial Intelligence Research*, 16, 321–357.
2. **Collins, G. S., Moons, K. G. M., Dhiman, P. et al. (2024).** TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*, 385, e078378.
3. **D'Agostino, R. B., Vasan, R. S., Pencina, M. J. et al. (2008).** General cardiovascular risk profile for use in primary care: The Framingham Heart Study. *Circulation*, 117(6), 743–753.
4. **Lemaître, G., Nogueira, F. & Aridas, C. K. (2017).** Imbalanced-learn: A Python toolbox to tackle the curse of imbalanced datasets in machine learning. *Journal of Machine Learning Research*, 18(17), 1–5.
5. **Lundberg, S. M. & Lee, S.-I. (2017).** A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems (NeurIPS)*, 30.
6. **Mahmood, S. S., Levy, D., Vasan, R. S. & Wang, T. J. (2014).** The Framingham Heart Study and the epidemiology of cardiovascular disease: a historical perspective. *The Lancet*, 383(9921), 999–1008.
7. **Pedregosa, F. et al. (2011).** Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
8. **SCORE2 Working Group & ESC Cardiovascular Risk Collaboration (2021).** SCORE2 risk prediction algorithms: new models to estimate 10-year risk of cardiovascular disease in Europe. *European Heart Journal*, 42(25), 2439–2454.
9. **Türkiye İstatistik Kurumu [TÜİK]. (2025).** *Ölüm ve Ölüm Nedeni İstatistikleri Haber Bülteni*. Ankara: TÜİK.
10. **van den Goorbergh, R., van Smeden, M., Timmerman, D. & Van Calster, B. (2022).** The harm of class imbalance corrections for risk prediction models: illustration and simulation using logistic regression. *Journal of the American Medical Informatics Association*, 29(9), 1525–1534.
11. **Vickers, A. J. & Elkin, E. B. (2006).** Decision curve analysis: a novel method for evaluating prediction models. *Medical Decision Making*, 26(6), 565–574.
12. **Wilson, P. W. F., D'Agostino, R. B., Levy, D. et al. (1998).** Prediction of coronary heart disease using risk factor categories. *Circulation*, 97(18), 1837–1847.
13. **World Health Organization [WHO]. (2024).** *Cardiovascular diseases (CVDs) Fact Sheet*. Geneva: WHO.
