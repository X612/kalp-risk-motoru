# Canlı Bulut Yayını ve Jüri QR Kod Kılavuzu (`DEPLOYMENT.md`)

Bu proje, **Streamlit Community Cloud** veya **Hugging Face Spaces** üzerinde ücretsiz olarak birkaç dakika içinde canlı yayına alınmaya hazırdır.

---

## 1. Yerel Bilgisayarda Çalıştırma

```powershell
# 1. Sanal ortamı etkinleştirin
.\venv\Scripts\Activate.ps1

# 2. Türkçe karar destek arayüzünü başlatın
streamlit run app.py

# 3. Otomatik yazılım ve klinik mantık testlerini (9/9 test) çalıştırın
python -m unittest discover -s tests -v
```

---

## 2. Streamlit Community Cloud Üzerinde Ücretsiz Canlı Yayın (3 Adım)

1. **GitHub Deposu Oluşturun:**
   Proje klasöründeki dosyaları (`venv/` hariç; `.gitignore` otomatik dışlar) bir GitHub deposuna yükleyin:
   - `app.py`
   - `preprocessing.py`
   - `clinical_evaluation.py`
   - `qr_utils.py`
   - `requirements.txt`
   - `.streamlit/config.toml`
   - `models/final_model.joblib`, `models/model_metadata.json`, `models/clinical_evaluation_summary.json`
   - `figures/*.png`
2. **Streamlit Cloud'a Bağlayın:**
   - https://share.streamlit.io adresine GitHub hesabınızla giriş yapın ve **"Create app"** butonuna tıklayın.
   - Deponuzu seçin, **Main file path** alanına `app.py` yazın (ör. özel alt alan adı olarak `kalp-risk-motoru` belirleyin) ve **Deploy** butonuna basın.
3. **Jüri Poster / Sunum QR Kodunuzu İndirin:**
   - Canlı bağlantınız (ör. `https://kalp-risk-motoru.streamlit.app`) açıldığında uygulamanın **4. Sekmesine (`Bilimsel Doğrulama & QR Paylaşım`)** gidin.
   - Kendi canlı URL'nizi kutucuğa yapıştırarak yüksek çözünürlüklü PNG QR kodunuzu tek tıkla indirin (`figures/deployment_qr.png` dosyası varsayılan URL için hazır üretilmiştir).
