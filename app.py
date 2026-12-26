"""Kalp Hastalıkları Tespit Yapay Zeka Motoru — Sade ve Anlaşılır Türkçe Karar Destek Arayüzü.

Özellikler (Eksiksiz, Sadeleştirilmiş Akış):
1. İlk açılışta hiçbir değer ön-dolu gelmez; kullanıcı kendi değerlerini girer veya isterse tek tıkla örnek profil yükler.
2. 8 çekirdek klinik değişken ile kalibre edilmiş 10 yıllık koroner kalp hastalığı (TenYearCHD) risk tahmini.
3. Açık tıbbi sorumluluk uyarısı ("Bu bir tahmindir, tanı koymaz; doktor kontrolü önerilir") ve kritik sınır uyarıları.
4. Sade Türkçe özet + tam arka planlı bireysel (lokal) SHAP etken analizi.
5. "Değerlerimi İyileştirirsem Ne Olur?" (What-If) yaşam tarzı risk azaltma simülatörü.
6. İsteğe bağlı Boy/Kilo (VKİ) ile klasik Framingham (2008) ofis skoru yan yana kıyası.
7. İndirilebilir kişisel değerlendirme özeti (.html), bilimsel doğrulama (DCA & alt grup adaleti) ve QR kod paylaşımı.
"""

from __future__ import annotations

from datetime import datetime
import json
import os
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from preprocessing import CORE_FEATURES, framingham_office_risk
from qr_utils import qr_png_bytes

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "final_model.joblib")
META_PATH = os.path.join(BASE_DIR, "models", "model_metadata.json")
AUDIT_PATH = os.path.join(BASE_DIR, "models", "clinical_evaluation_summary.json")
FIG_DIR = os.path.join(BASE_DIR, "figures")

FEATURE_LABELS_TR: dict[str, str] = {
    "male": "Cinsiyet",
    "age": "Yaş (yıl)",
    "cigsPerDay": "Günlük Sigara (adet)",
    "BPMeds": "Tansiyon İlacı Kullanımı",
    "prevalentStroke": "Geçirilmiş İnme Öyküsü",
    "totChol": "Toplam Kolesterol (mg/dL)",
    "sysBP": "Büyük Tansiyon (mmHg)",
    "glucose": "Açlık Kan Şekeri (mg/dL)",
}

EXAMPLE_PROFILES: dict[str, dict[str, Any]] = {
    "low": {
        "title": "Örnek 1: Düşük Risk",
        "sex": "Kadın",
        "age": 38,
        "sysBP": 114,
        "totChol": 188,
        "glucose": 82,
        "smoker": "Hayır",
        "cigsPerDay": 0,
        "BPMeds": "Hayır",
        "prevalentStroke": "Hayır",
        "height_cm": 166,
        "weight_kg": 61,
        "diabetes": "Hayır",
    },
    "moderate": {
        "title": "Örnek 2: Sigara İçen Orta Yaş",
        "sex": "Erkek",
        "age": 52,
        "sysBP": 144,
        "totChol": 248,
        "glucose": 96,
        "smoker": "Evet",
        "cigsPerDay": 25,
        "BPMeds": "Hayır",
        "prevalentStroke": "Hayır",
        "height_cm": 176,
        "weight_kg": 84,
        "diabetes": "Hayır",
    },
    "high": {
        "title": "Örnek 3: Yüksek Risk",
        "sex": "Erkek",
        "age": 63,
        "sysBP": 168,
        "totChol": 278,
        "glucose": 152,
        "smoker": "Evet",
        "cigsPerDay": 20,
        "BPMeds": "Evet",
        "prevalentStroke": "Hayır",
        "height_cm": 173,
        "weight_kg": 92,
        "diabetes": "Evet",
    },
}

FORM_KEYS = [
    "in_sex",
    "in_age",
    "in_sbp",
    "in_chol",
    "in_gluc",
    "in_smoker",
    "in_cigs",
    "in_bpmeds",
    "in_stroke",
    "in_height",
    "in_weight",
    "in_diab",
]


class _MetadataLogisticModel:
    """Farklı Python/scikit-learn sürümlerinde joblib yüklenemezse model_metadata.json'dan birebir tahmin üretir."""

    def __init__(self, meta: dict[str, Any]) -> None:
        self.features = list(meta["features"])
        self.means = np.array([float(meta["scaler_mean"][c]) for c in self.features], dtype=float)
        self.scales = np.array([float(meta["scaler_scale"][c]) for c in self.features], dtype=float)
        self.coefs = np.array([float(meta["lr_coef"][c]) for c in self.features], dtype=float)
        self.intercept = float(meta["lr_intercept"])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        vals = X[self.features].to_numpy(dtype=float)
        z = (vals - self.means) / self.scales
        logits = self.intercept + z @ self.coefs
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
        return np.column_stack([1.0 - probs, probs])


@st.cache_resource
def load_model_and_metadata() -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Eğitilmiş joblib boru hattını ve meta verileri önbelleğe alarak yükler."""
    with open(META_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    try:
        model = joblib.load(MODEL_PATH)
    except Exception:
        model = _MetadataLogisticModel(meta)
    audit: dict[str, Any] = {}
    if os.path.exists(AUDIT_PATH):
        with open(AUDIT_PATH, encoding="utf-8") as f:
            audit = json.load(f)
    return model, meta, audit


def predict_chd_risk(model: Any, features_dict: dict[str, float]) -> float:
    """8 çekirdek klinik değişkenden 10 yıllık KKH olasılığını [0, 1] hesaplar."""
    X_in = pd.DataFrame([{col: float(features_dict[col]) for col in CORE_FEATURES}])[CORE_FEATURES]
    return float(model.predict_proba(X_in)[0, 1])


def compute_local_shap(meta: dict[str, Any], model: Any, features_dict: dict[str, float]) -> pd.DataFrame:
    """Doğrusal lojistik regresyon için tam (exact) lokal SHAP değerlerini (log-odds) hesaplar."""
    if "scaler_mean" in meta and "lr_coef" in meta:
        means = meta["scaler_mean"]
        scales = meta["scaler_scale"]
        coefs = meta["lr_coef"]
        bg_means = meta.get("shap_bg_scaled_mean", {c: 0.0 for c in CORE_FEATURES})
    else:
        sc = model.named_steps["scaler"]
        clf = model.named_steps["clf"]
        means = dict(zip(CORE_FEATURES, sc.mean_))
        scales = dict(zip(CORE_FEATURES, sc.scale_))
        coefs = dict(zip(CORE_FEATURES, clf.coef_[0]))
        bg_means = {c: 0.0 for c in CORE_FEATURES}

    rows = []
    for col in CORE_FEATURES:
        val = float(features_dict[col])
        z_val = (val - float(means[col])) / float(scales[col])
        shap_log_odds = float(coefs[col]) * (z_val - float(bg_means[col]))
        if col == "male":
            disp_val = "Erkek" if val == 1 else "Kadın"
        elif col in ("BPMeds", "prevalentStroke"):
            disp_val = "Evet" if val == 1 else "Hayır"
        elif col in ("age", "cigsPerDay"):
            disp_val = f"{int(round(val))}"
        else:
            disp_val = f"{val:.0f}"

        rows.append(
            {
                "feature": col,
                "label": FEATURE_LABELS_TR[col],
                "display_value": disp_val,
                "label_with_val": f"{FEATURE_LABELS_TR[col]}: {disp_val}",
                "shap_value": shap_log_odds,
                "abs_shap": abs(shap_log_odds),
                "direction": "Riski Artırıyor" if shap_log_odds >= 0 else "Riski Azaltıyor",
            }
        )
    return pd.DataFrame(rows).sort_values("abs_shap", ascending=False).reset_index(drop=True)


def check_clinical_alerts(features_dict: dict[str, float]) -> list[tuple[str, str]]:
    """Klinik güvenlik sınırlarını denetler; (seviye, mesaj) çiftleri döndürür."""
    alerts: list[tuple[str, str]] = []
    sbp = float(features_dict["sysBP"])
    gluc = float(features_dict["glucose"])
    chol = float(features_dict["totChol"])
    cigs = float(features_dict["cigsPerDay"])
    stroke = int(features_dict["prevalentStroke"])

    if sbp >= 180:
        alerts.append(
            (
                "error",
                f"**Acil Tansiyon Uyarısı ({sbp:.0f} mmHg):** 180 mmHg ve üzeri büyük tansiyon değerleri "
                "çok yüksektir. Tahmini yüzdeden bağımsız olarak vakit kaybetmeden bir sağlık kuruluşuna veya doktorunuza başvurunuz.",
            )
        )
    elif sbp >= 140:
        alerts.append(
            (
                "warning",
                f"**Yüksek Tansiyon Sınırı ({sbp:.0f} mmHg):** Büyük tansiyonunuz 140 mmHg üzerindedir; "
                "düzenli ölçüm ve doktor kontrolü önerilir.",
            )
        )

    if stroke == 1:
        alerts.append(
            (
                "error",
                "**Geçirilmiş İnme Öyküsü:** Daha önce inme (felç) geçirmiş bireyler doğrudan yüksek risk grubundadır "
                "ve düzenli uzman doktor takibi gerektirir.",
            )
        )

    if gluc >= 200:
        alerts.append(
            (
                "error",
                f"**Çok Yüksek Kan Şekeri ({gluc:.0f} mg/dL):** 200 mg/dL ve üzeri kan şekeri belirgin yüksekliğe "
                "işaret eder; doktor kontrolü önerilir.",
            )
        )
    elif gluc >= 126:
        alerts.append(
            (
                "warning",
                f"**Yüksek Açlık Kan Şekeri ({gluc:.0f} mg/dL):** Açlıkta 126 mg/dL ve üzeri diyabet sınırıdır; "
                "doktorunuza danışmanız önerilir.",
            )
        )

    if chol >= 240:
        alerts.append(
            (
                "warning",
                f"**Yüksek Toplam Kolesterol ({chol:.0f} mg/dL):** 240 mg/dL ve üzeri değerlerde detaylı kolesterol "
                "(LDL/HDL) ölçümü için doktor kontrolü önerilir.",
            )
        )

    if cigs > 0:
        alerts.append(
            (
                "info",
                f"**Sigara Kullanımı (Günde {int(cigs)} adet):** Sigarayı bırakmak kalp krizi riskini en hızlı düşüren "
                "adımdır. Aşağıdaki **'Yaşam Tarzı Simülatörü'** sekmesinden sigarayı bıraktığınızda riskinizin ne kadar düşeceğini görebilirsiniz.",
            )
        )
    return alerts


def plot_risk_gauge(prob: float, threshold: float) -> plt.Figure:
    """Risk yüzdesini ve klinik karar eşiğini sade bir yatay ölçek üzerinde gösterir."""
    fig, ax = plt.subplots(figsize=(8.0, 1.55), dpi=140)
    max_pct = max(45.0, round(prob * 100.0 + 10.0, 0))
    thr_pct = threshold * 100.0
    prob_pct = prob * 100.0

    ax.barh([0], [thr_pct], color="#dcfce7", edgecolor="#86efac", height=0.50, label=f"Düşük/Orta Risk (< %{thr_pct:.1f})")
    ax.barh(
        [0],
        [max_pct - thr_pct],
        left=[thr_pct],
        color="#fee2e2",
        edgecolor="#fca5a5",
        height=0.50,
        label=f"Yüksek Risk (≥ %{thr_pct:.1f})",
    )

    bar_color = "#dc2626" if prob >= threshold else "#16a34a"
    ax.barh([0], [prob_pct], color=bar_color, height=0.24, alpha=0.95)
    ax.axvline(thr_pct, color="#991b1b", linestyle="--", linewidth=1.6)
    ax.text(
        thr_pct,
        0.34,
        f"Uyarı Sınırı: %{thr_pct:.1f}",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#991b1b",
    )
    ax.scatter([prob_pct], [0], color="#0f172a", zorder=5, s=50)
    ax.text(
        min(prob_pct + 0.8, max_pct - 3.5),
        -0.33,
        f"Sizin Tahmininiz: %{prob_pct:.1f}",
        ha="left" if prob_pct < max_pct * 0.72 else "right",
        va="top",
        fontsize=9.2,
        fontweight="bold",
        color="#0f172a",
    )

    ax.set_xlim(0, max_pct)
    ax.set_ylim(-0.55, 0.62)
    ax.set_yticks([])
    ax.set_xlabel("10 Yıllık Tahmini Kalp Hastalığı Riski (%)")
    ax.legend(loc="upper right", frameon=True, fontsize=8.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    plt.tight_layout()
    return fig


def plot_local_shap(shap_df: pd.DataFrame) -> plt.Figure:
    """Bireysel lokal SHAP katkılarını sade ve anlaşılır yatay çubuk grafiği olarak çizer."""
    df_plot = shap_df.iloc[::-1].copy()
    fig, ax = plt.subplots(figsize=(8.2, 4.0), dpi=140)
    colors = ["#dc2626" if v >= 0 else "#0284c7" for v in df_plot["shap_value"]]
    bars = ax.barh(df_plot["label_with_val"], df_plot["shap_value"], color=colors, alpha=0.9, height=0.58)
    ax.axvline(0.0, color="#334155", linewidth=1.2)
    ax.set_xlabel("Riski Düşüren Etki (Mavi)   ◀   0   ▶   Riski Artıran Etki (Kırmızı)")
    ax.set_title("Hangi Değeriniz Sonucu Ne Kadar Etkiledi? (Kişisel SHAP Analizi)")
    ax.grid(axis="x", linestyle=":", alpha=0.55)

    span = max(0.35, float(df_plot["abs_shap"].max()) * 1.28)
    ax.set_xlim(-span, span)
    for bar, val in zip(bars, df_plot["shap_value"]):
        offset = span * 0.025 if val >= 0 else -span * 0.025
        ha = "left" if val >= 0 else "right"
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.2f}",
            va="center",
            ha=ha,
            fontsize=8.6,
            fontweight="bold",
            color="#0f172a",
        )
    plt.tight_layout()
    return fig


def build_downloadable_html_report(
    features_dict: dict[str, float],
    prob: float,
    threshold: float,
    frs_prob: float | None,
    bmi_val: float | None,
    shap_df: pd.DataFrame,
    alerts: list[tuple[str, str]],
) -> str:
    """Kullanıcının indirip yazdırabileceği/doktoruyla paylaşabileceği HTML özet raporu üretir."""
    now_str = datetime.now().strftime("%d.%m.%Y %H:%M")
    status_label = "YÜKSEK RİSK (Doktor Kontrolü Önerilir)" if prob >= threshold else "DÜŞÜK / ORTA RİSK"
    status_color = "#b91c1c" if prob >= threshold else "#15803d"

    rows_html = ""
    for _, r in shap_df.iterrows():
        badge_color = "#fee2e2" if r["shap_value"] >= 0 else "#e0f2fe"
        rows_html += (
            f"<tr><td>{r['label']}</td><td><b>{r['display_value']}</b></td>"
            f"<td style='background:{badge_color};'>{r['shap_value']:+.3f} ({r['direction']})</td></tr>"
        )

    frs_line = (
        f"<p><b>Framingham 2008 Ofis Tabanlı 10 Yıllık Genel Damar Riski (VKİ={bmi_val:.1f} kg/m²):</b> %{frs_prob*100:.1f}</p>"
        if frs_prob is not None and bmi_val is not None
        else ""
    )

    alerts_html = "".join(f"<li>{msg.replace('**', '')}</li>" for _, msg in alerts) or "<li>Kritik uç değer saptanmadı.</li>"

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>10 Yıllık Kalp Riski Değerlendirme Özeti</title>
<style>
  body {{ font-family: Arial, sans-serif; color: #0f172a; max-width: 820px; margin: 24px auto; padding: 16px; line-height: 1.5; }}
  .disclaimer {{ background: #fef2f2; border-left: 5px solid #dc2626; padding: 12px 16px; margin-bottom: 18px; font-size: 14px; }}
  .card {{ background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px; padding: 16px; margin-bottom: 18px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; font-size: 14px; }}
  th {{ background: #e2e8f0; }}
</style>
</head>
<body>
  <h2>Kalp Hastalıkları Tespit Yapay Zeka Motoru — Kişisel Risk Özeti</h2>
  <p><small>Oluşturulma Tarihi: {now_str} | Model: Kalibre Lojistik Regresyon (8 Çekirdek Değişken)</small></p>
  <div class="disclaimer">
    <b>ÖNEMLİ TIBBİ UYARI:</b> Bu sonuç bir yapay zeka tahminidir; kesin tıbbi tanı koymaz ve doktor muayenesinin yerini tutmaz. Lütfen sağlık kararlarınız için doktor kontrolüne başvurunuz.
  </div>
  <div class="card">
    <h3>Tahmin Sonucu</h3>
    <p style="font-size: 20px;"><b>10 Yıllık Tahmini Koroner Kalp Hastalığı Riski: %{prob*100:.1f}</b></p>
    <p><b>Değerlendirme (Uyarı Sınırı %{threshold*100:.1f}):</b> <span style="color:{status_color}; font-weight:bold;">{status_label}</span></p>
    {frs_line}
  </div>
  <h3>Girilen Bilgiler ve Etki Sıralaması</h3>
  <table>
    <thead><tr><th>Bilgi</th><th>Girilen Değer</th><th>Modele Etkisi</th></tr></thead>
    <tbody>{rows_html}</tbody>
  </table>
  <h3>Önemli Notlar ve Uyarılar</h3>
  <ul>{alerts_html}</ul>
</body>
</html>"""


def _init_session_state() -> None:
    """İlk açılışta tüm form alanlarını boş (None) başlatır."""
    for key in FORM_KEYS:
        if key not in st.session_state:
            st.session_state[key] = None
    if "show_results" not in st.session_state:
        st.session_state["show_results"] = False


def _apply_example_profile(profile_key: str) -> None:
    """Seçilen örnek hasta değerlerini forma doldurur ve sonucu gösterir."""
    prof = EXAMPLE_PROFILES[profile_key]
    st.session_state["in_sex"] = prof["sex"]
    st.session_state["in_age"] = prof["age"]
    st.session_state["in_sbp"] = prof["sysBP"]
    st.session_state["in_chol"] = prof["totChol"]
    st.session_state["in_gluc"] = prof["glucose"]
    st.session_state["in_smoker"] = prof["smoker"]
    st.session_state["in_cigs"] = prof["cigsPerDay"] if prof["smoker"] == "Evet" else None
    st.session_state["in_bpmeds"] = prof["BPMeds"]
    st.session_state["in_stroke"] = prof["prevalentStroke"]
    st.session_state["in_height"] = prof["height_cm"]
    st.session_state["in_weight"] = prof["weight_kg"]
    st.session_state["in_diab"] = prof["diabetes"]
    st.session_state["show_results"] = True
    # Simülatör anahtarlarını yeni profile uyum sağlaması için sıfırla
    for sim_key in ("sim_cigs", "sim_sbp", "sim_chol", "sim_gluc"):
        st.session_state.pop(sim_key, None)


def _clear_form() -> None:
    """Tüm form alanlarını ilk açılıştaki boş haline döndürür."""
    for key in FORM_KEYS:
        st.session_state[key] = None
    st.session_state["show_results"] = False
    for sim_key in ("sim_cigs", "sim_sbp", "sim_chol", "sim_gluc"):
        st.session_state.pop(sim_key, None)


def _render_scientific_and_qr_section(meta: dict[str, Any], audit: dict[str, Any], key_suffix: str) -> None:
    """Bilimsel doğrulama metriklerini, DCA/kalibrasyon grafiklerini ve QR üreticisini çizer."""
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Çapraz Doğrulama (ROC-AUC)", f"{meta.get('rc_roc_auc', 0.7364):.3f}")
    b2.metric("Kalibrasyon Hatası (Brier)", f"{meta.get('test_brier', 0.1216):.3f}")
    b3.metric("Kadın / Erkek AUC Dengesi", "0.680 / 0.678")
    dca_avoided = meta.get("dca_at_threshold", {}).get("avoided_unnecessary_referrals_per_100", 23.7)
    b4.metric("Önlenen Gereksiz Sevk", f"{dca_avoided:.1f} / 100 kişi")

    if audit and "subgroups" in audit:
        st.markdown("**Cinsiyet ve Yaş Alt Gruplarında Doğruluk ve Kalibrasyon Tablosu (Test Kümesi, n = 848)**")
        st.dataframe(pd.DataFrame(audit["subgroups"]), width="stretch", hide_index=True)

    g_col1, g_col2 = st.columns(2)
    dca_img = os.path.join(FIG_DIR, "decision_curve_dca.png")
    sub_img = os.path.join(FIG_DIR, "subgroup_fairness.png")
    cal_img = os.path.join(FIG_DIR, "calibration_curve.png")
    roc_img = os.path.join(FIG_DIR, "roc_pr_curves.png")

    with g_col1:
        if os.path.exists(dca_img):
            st.image(dca_img, caption="Karar Eğrisi Analizi (Net Klinik Fayda)", width="stretch")
        if os.path.exists(cal_img):
            st.image(cal_img, caption="Olasılık Kalibrasyonu: SMOTE Etkisi", width="stretch")
    with g_col2:
        if os.path.exists(sub_img):
            st.image(sub_img, caption="Cinsiyet ve Yaş Alt Gruplarında Adalet Analizi", width="stretch")
        if os.path.exists(roc_img):
            st.image(roc_img, caption="Test Kümesi ROC ve Precision-Recall Eğrileri", width="stretch")

    st.divider()
    st.markdown("#### 📱 Sunum ve Poster İçin Canlı Erişim QR Kodu")
    qr_c1, qr_c2 = st.columns([2, 1])
    with qr_c1:
        deploy_url = st.text_input(
            "Canlı Uygulama Bağlantısı (URL):",
            value="https://kalp-risk-motoru.streamlit.app",
            key=f"deploy_url_{key_suffix}",
        )
        st.caption("Uygulamanın canlı adresini buraya yazarak telefonla okutulabilir QR kodu anında indirebilirsiniz.")
    with qr_c2:
        if deploy_url.strip():
            try:
                png_data = qr_png_bytes(deploy_url.strip(), box_size=7, border=3)
                st.image(png_data, caption="Mobil Erişim QR Kodu", width=170)
                st.download_button(
                    "📥 QR Kodu İndir (.png)",
                    data=png_data,
                    file_name="kalp_risk_qr.png",
                    mime="image/png",
                    key=f"dl_qr_{key_suffix}",
                )
            except ValueError as exc:
                st.warning(str(exc))


def main() -> None:
    st.set_page_config(
        page_title="10 Yıllık Kalp Riski Tahmin Aracı",
        page_icon="🫀",
        layout="centered",
    )
    _init_session_state()

    st.markdown(
        """
        <style>
        .block-container {
            max-width: 920px;
            padding-top: 1.8rem;
            padding-bottom: 3rem;
        }
        .disclaimer-box {
            background-color: #fffbeb;
            border: 1px solid #fde68a;
            border-left: 5px solid #f59e0b;
            padding: 0.85rem 1.1rem;
            border-radius: 0.6rem;
            margin-bottom: 1.2rem;
            color: #78350f;
            font-size: 0.94rem;
            line-height: 1.45;
        }
        .result-high {
            background-color: #fef2f2;
            border: 1.5px solid #fca5a5;
            border-left: 6px solid #dc2626;
            border-radius: 0.75rem;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
        }
        .result-low {
            background-color: #f0fdf4;
            border: 1.5px solid #86efac;
            border-left: 6px solid #16a34a;
            border-radius: 0.75rem;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    model, meta, audit = load_model_and_metadata()
    threshold = float(meta.get("threshold", 0.148))

    # --- SADE BAŞLIK VE DOKTOR UYARISI ---
    st.title("🫀 10 Yıllık Kalp Hastalığı Risk Tahmini")
    st.caption("Framingham Kalp Çalışması verisiyle eğitilmiş, sade ve açıklanabilir yapay zeka karar destek aracı")

    st.markdown(
        """
        <div class="disclaimer-box">
            <b>⚠️ Önemli Uyarı:</b> Bu sonuç bir <b>yapay zeka tahminidir</b>; kesin tıbbi tanı koymaz ve doktor muayenesinin yerini tutmaz.
            Sonuçlar yalnızca farkındalık amaçlıdır; sağlık durumunuz için <b>lütfen doktor kontrolüne başvurunuz</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- HIZLI ÖRNEK DOLDURMA ÇUBUĞU (İSTEĞE BAĞLI) ---
    st.caption("İsterseniz kendi değerlerinizi aşağıya girin veya hızlıca görmek için örnek bir profil seçin:")
    ex_c1, ex_c2, ex_c3, ex_c4 = st.columns([1.15, 1.35, 1.15, 0.95])
    ex_c1.button(
        "🟢 Düşük Risk Örneği",
        on_click=_apply_example_profile,
        args=("low",),
        width="stretch",
    )
    ex_c2.button(
        "🟡 Sigara İçen Örneği",
        on_click=_apply_example_profile,
        args=("moderate",),
        width="stretch",
    )
    ex_c3.button(
        "🔴 Yüksek Risk Örneği",
        on_click=_apply_example_profile,
        args=("high",),
        width="stretch",
    )
    ex_c4.button(
        "↺ Temizle",
        on_click=_clear_form,
        width="stretch",
    )

    # --- ADIM 1: SADE VE BOŞ BAŞLAYAN GİRİŞ FORMU ---
    with st.container(border=True):
        st.subheader("1. Sağlık Bilgilerinizi Girin")

        col_left, col_right = st.columns(2, gap="large")

        with col_left:
            sex = st.radio(
                "Cinsiyetiniz",
                options=["Kadın", "Erkek"],
                index=None,
                horizontal=True,
                key="in_sex",
            )
            age = st.number_input(
                "Yaşınız",
                min_value=20,
                max_value=95,
                value=None,
                step=1,
                placeholder="Örn: 45",
                key="in_age",
            )
            sys_bp = st.number_input(
                "Büyük Tansiyon (Sistolik, mmHg)",
                min_value=80,
                max_value=260,
                value=None,
                step=1,
                placeholder="Örn: 120 (Normal: <120)",
                key="in_sbp",
            )
            tot_chol = st.number_input(
                "Toplam Kolesterol (mg/dL)",
                min_value=100,
                max_value=500,
                value=None,
                step=1,
                placeholder="Örn: 195 (Normal: <200)",
                key="in_chol",
            )

        with col_right:
            glucose = st.number_input(
                "Açlık Kan Şekeri (mg/dL)",
                min_value=45,
                max_value=400,
                value=None,
                step=1,
                placeholder="Örn: 90 (Normal: 70–99)",
                key="in_gluc",
            )
            smoker = st.radio(
                "Sigara kullanıyor musunuz?",
                options=["Hayır", "Evet"],
                index=None,
                horizontal=True,
                key="in_smoker",
            )
            if smoker == "Evet":
                cigs_input = st.number_input(
                    "Günde ortalama kaç adet sigara?",
                    min_value=1,
                    max_value=60,
                    value=None,
                    step=1,
                    placeholder="Örn: 10",
                    key="in_cigs",
                )
            else:
                cigs_input = 0 if smoker == "Hayır" else None

            bp_meds_choice = st.radio(
                "Düzenli tansiyon ilacı kullanıyor musunuz?",
                options=["Hayır", "Evet"],
                index=None,
                horizontal=True,
                key="in_bpmeds",
            )
            stroke_choice = st.radio(
                "Daha önce inme (felç) geçirdiniz mi?",
                options=["Hayır", "Evet"],
                index=None,
                horizontal=True,
                key="in_stroke",
            )

        with st.expander("➕ İsteğe Bağlı: Klasik Framingham (2008) Risk Skoru ile Kıyasla (Boy ve Kilo)"):
            st.caption("Bu alanı boş bırakabilirsiniz. Doldurursanız yapay zeka sonucunuz klasik Framingham denklemiyle yan yana karşılaştırılır.")
            f_c1, f_c2, f_c3 = st.columns(3)
            with f_c1:
                height_cm = st.number_input(
                    "Boyunuz (cm)",
                    min_value=130,
                    max_value=220,
                    value=None,
                    step=1,
                    placeholder="Örn: 170",
                    key="in_height",
                )
            with f_c2:
                weight_kg = st.number_input(
                    "Kilonuz (kg)",
                    min_value=35,
                    max_value=200,
                    value=None,
                    step=1,
                    placeholder="Örn: 74",
                    key="in_weight",
                )
            with f_c3:
                diab_choice = st.radio(
                    "Şeker hastalığı (diyabet) tanısı?",
                    options=["Hayır", "Evet"],
                    index=None,
                    horizontal=True,
                    key="in_diab",
                )

        if st.button("🔍 Kalp Riskimi Hesapla", type="primary", width="stretch"):
            st.session_state["show_results"] = True
            for sim_key in ("sim_cigs", "sim_sbp", "sim_chol", "sim_gluc"):
                st.session_state.pop(sim_key, None)

    # --- EKSİK ALAN KONTROLÜ ---
    missing_fields: list[str] = []
    if sex is None:
        missing_fields.append("Cinsiyet")
    if age is None:
        missing_fields.append("Yaş")
    if sys_bp is None:
        missing_fields.append("Büyük Tansiyon")
    if tot_chol is None:
        missing_fields.append("Toplam Kolesterol")
    if glucose is None:
        missing_fields.append("Açlık Kan Şekeri")
    if smoker is None:
        missing_fields.append("Sigara Kullanımı")
    elif smoker == "Evet" and cigs_input is None:
        missing_fields.append("Günlük Sigara Adedi")
    if bp_meds_choice is None:
        missing_fields.append("Tansiyon İlacı Kullanımı")
    if stroke_choice is None:
        missing_fields.append("Geçirilmiş İnme Öyküsü")

    if not st.session_state["show_results"]:
        st.info("👆 Sonucunuzu görmek için yukarıdaki bilgileri doldurup **Kalp Riskimi Hesapla** butonuna basın.")
        with st.expander("🔬 Modelin Bilimsel Doğrulama Sonuçları ve Sunum QR Kodu"):
            _render_scientific_and_qr_section(meta, audit, key_suffix="idle")
        return

    if missing_fields:
        st.warning(
            "Hesaplama yapabilmek için lütfen şu boş alanları doldurun: **"
            + ", ".join(missing_fields)
            + "**"
        )
        with st.expander("🔬 Modelin Bilimsel Doğrulama Sonuçları ve Sunum QR Kodu"):
            _render_scientific_and_qr_section(meta, audit, key_suffix="missing")
        return

    # --- ADIM 2: HESAPLAMA VE SADE SONUÇ KARTI ---
    user_features: dict[str, float] = {
        "male": 1.0 if sex == "Erkek" else 0.0,
        "age": float(age),
        "cigsPerDay": float(cigs_input) if smoker == "Evet" else 0.0,
        "BPMeds": 1.0 if bp_meds_choice == "Evet" else 0.0,
        "prevalentStroke": 1.0 if stroke_choice == "Evet" else 0.0,
        "totChol": float(tot_chol),
        "sysBP": float(sys_bp),
        "glucose": float(glucose),
    }

    prob = predict_chd_risk(model, user_features)
    shap_df = compute_local_shap(meta, model, user_features)
    alerts = check_clinical_alerts(user_features)

    bmi_val: float | None = None
    frs_prob: float | None = None
    if height_cm is not None and weight_kg is not None:
        bmi_val = float(weight_kg) / ((float(height_cm) / 100.0) ** 2)
        diabetes_flag = (
            1.0
            if (diab_choice == "Evet" or (diab_choice is None and float(glucose) >= 126.0))
            else 0.0
        )
        frs_df = pd.DataFrame(
            [
                {
                    "age": float(age),
                    "BMI": bmi_val,
                    "sysBP": float(sys_bp),
                    "BPMeds": user_features["BPMeds"],
                    "currentSmoker": 1.0 if user_features["cigsPerDay"] > 0 else 0.0,
                    "diabetes": diabetes_flag,
                    "male": user_features["male"],
                }
            ]
        )
        frs_prob = float(framingham_office_risk(frs_df)[0])

    st.divider()
    st.subheader("2. Değerlendirme Sonucunuz")

    is_high = prob >= threshold
    approx_out_of_100 = max(1, int(round(prob * 100)))

    if is_high:
        st.markdown(
            f"""
            <div class="result-high">
                <div style="font-size:1.35rem; font-weight:700; color:#991b1b; margin-bottom:0.35rem;">
                    🔴 Yüksek Risk Grubu — Tahmini 10 Yıllık Risk: %{prob*100:.1f}
                </div>
                <div style="font-size:0.98rem; color:#450a0a;">
                    Benzer sağlık değerlerine sahip her <b>100 kişiden yaklaşık {approx_out_of_100} kişide</b> 10 yıl içinde koroner kalp hastalığı görülmektedir
                    (uyarı sınırı: <b>%{threshold*100:.1f}</b>). Bu sonuç bir ön tahmindir; kapsamlı değerlendirme için
                    <b>Kardiyoloji veya Aile Hekimliği doktor kontrolüne başvurmanız önerilir.</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="result-low">
                <div style="font-size:1.35rem; font-weight:700; color:#166534; margin-bottom:0.35rem;">
                    🟢 Düşük / Orta Risk Grubu — Tahmini 10 Yıllık Risk: %{prob*100:.1f}
                </div>
                <div style="font-size:0.98rem; color:#052e16;">
                    Benzer sağlık değerlerine sahip her <b>100 kişiden yaklaşık {approx_out_of_100} kişide</b> 10 yıl içinde koroner kalp hastalığı görülmektedir
                    (uyarı sınırı: <b>%{threshold*100:.1f}</b>). Mevcut sağlıklı alışkanlıklarınızı sürdürmeniz ve rutin doktor kontrollerinizi aksatmamanız önerilir.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if frs_prob is not None and bmi_val is not None:
        m1, m2, m3 = st.columns(3)
        m1.metric("Yapay Zeka 10 Yıllık Kalp Riski", f"%{prob * 100:.1f}")
        m2.metric("Karar Durumu", "Doktor Kontrolü Önerilir" if is_high else "Koruyucu Takip")
        m3.metric(
            f"Klasik Framingham 2008 (VKİ: {bmi_val:.1f})",
            f"%{frs_prob * 100:.1f}",
            help="Framingham 2008 ofis skoru kalp hastalığına ek olarak inme ve damar hastalıklarını da kapsayan genel riski hesaplar.",
        )
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Yapay Zeka 10 Yıllık Kalp Riski", f"%{prob * 100:.1f}")
        m2.metric(" Klinik Uyarı Sınırı", f"%{threshold * 100:.1f}")
        m3.metric("Öneri", "Doktor Kontrolü Önerilir" if is_high else "Rutin Sağlık Takibi")

    fig_gauge = plot_risk_gauge(prob, threshold)
    st.pyplot(fig_gauge, width="stretch")
    plt.close(fig_gauge)

    if alerts:
        for level, msg in alerts:
            if level == "error":
                st.error(msg)
            elif level == "warning":
                st.warning(msg)
            else:
                st.info(msg)

    html_report = build_downloadable_html_report(
        user_features, prob, threshold, frs_prob, bmi_val, shap_df, alerts
    )
    st.download_button(
        label="📥 Kişisel Sonuç Raporumu İndir (Doktorla Paylaşılabilir .html)",
        data=html_report.encode("utf-8"),
        file_name="kalp_risk_degerlendirme_ozeti.html",
        mime="text/html",
        width="stretch",
    )

    # --- ADIM 3: DETAY SEKMELERİ (ÖZELLİKLERİN TAMAMI KORUNARAK SADELEŞTİRİLDİ) ---
    st.write("")
    tab1, tab2, tab3 = st.tabs(
        [
            "📊 Bu Sonuç Neden Çıktı?",
            "🌱 Yaşam Tarzı Simülatörü",
            "🔬 Bilimsel Doğrulama & QR Kod",
        ]
    )

    with tab1:
        st.caption("Girdiğiniz değerlerin topluluk ortalamasına kıyasla riskinizi nasıl etkilediği aşağıda özetlenmiştir:")
        c_inc, c_dec = st.columns(2)
        inc_df = shap_df[shap_df["shap_value"] > 0.01]
        dec_df = shap_df[shap_df["shap_value"] < -0.01]
        with c_inc:
            st.markdown("##### 🔺 Riskinizi Artıran Değerleriniz")
            if len(inc_df) == 0:
                st.success("Ortalamaya göre riski belirgin artıran bir değeriniz görünmüyor.")
            else:
                for _, r in inc_df.iterrows():
                    st.markdown(f"- **{r['label']}:** `{r['display_value']}`")
        with c_dec:
            st.markdown("##### 🛡️ Riskinizi Düşüren Değerleriniz")
            if len(dec_df) == 0:
                st.info("Ortalamanın altında koruyucu etki yapan bir değer bulunmuyor.")
            else:
                for _, r in dec_df.iterrows():
                    st.markdown(f"- **{r['label']}:** `{r['display_value']}`")

        fig_shap = plot_local_shap(shap_df)
        st.pyplot(fig_shap, width="stretch")
        plt.close(fig_shap)

    with tab2:
        st.caption(
            "Sigara, tansiyon, kolesterol ve kan şekerinizi hedef seviyelere indirdiğinizde "
            "10 yıllık riskinizin ne kadar düşeceğini aşağıdan deneyebilirsiniz:"
        )
        cur_cigs = int(round(user_features["cigsPerDay"]))
        cur_sbp = int(round(user_features["sysBP"]))
        cur_chol = int(round(user_features["totChol"]))
        cur_gluc = int(round(user_features["glucose"]))

        sim_c1, sim_c2 = st.columns([1.05, 1.1], gap="large")
        with sim_c1:
            sim_cigs = float(
                st.slider(
                    f"Hedef Günlük Sigara (Şu an: {cur_cigs} adet)",
                    min_value=0,
                    max_value=60,
                    value=0,
                    step=1,
                    key="sim_cigs",
                )
            )
            sim_sbp = float(
                st.slider(
                    f"Hedef Büyük Tansiyon (Şu an: {cur_sbp} mmHg)",
                    min_value=90,
                    max_value=220,
                    value=min(cur_sbp, 120),
                    step=1,
                    key="sim_sbp",
                )
            )
            sim_chol = float(
                st.slider(
                    f"Hedef Toplam Kolesterol (Şu an: {cur_chol} mg/dL)",
                    min_value=120,
                    max_value=400,
                    value=min(cur_chol, 195),
                    step=1,
                    key="sim_chol",
                )
            )
            sim_gluc = float(
                st.slider(
                    f"Hedef Kan Şekeri (Şu an: {cur_gluc} mg/dL)",
                    min_value=60,
                    max_value=300,
                    value=min(cur_gluc, 90),
                    step=1,
                    key="sim_gluc",
                )
            )

        sim_features = dict(user_features)
        sim_features["cigsPerDay"] = sim_cigs
        sim_features["sysBP"] = sim_sbp
        sim_features["totChol"] = sim_chol
        sim_features["glucose"] = sim_gluc

        sim_prob = predict_chd_risk(model, sim_features)
        abs_diff_pct = (sim_prob - prob) * 100.0

        with sim_c2:
            s1, s2 = st.columns(2)
            s1.metric("Şu Anki Riskiniz", f"%{prob * 100:.1f}")
            s2.metric(
                "Hedef Değerlerle Riskiniz",
                f"%{sim_prob * 100:.1f}",
                delta=f"{abs_diff_pct:+.1f} puan",
                delta_color="inverse",
            )

            fig_sim, ax_sim = plt.subplots(figsize=(5.8, 3.0), dpi=140)
            bars_sim = ax_sim.bar(
                ["Şu Anki Durum", "Hedef Yaşam Tarzı"],
                [prob * 100.0, sim_prob * 100.0],
                color=["#dc2626" if prob >= threshold else "#2563eb", "#16a34a" if sim_prob < threshold else "#f59e0b"],
                width=0.42,
            )
            ax_sim.axhline(threshold * 100.0, color="#991b1b", linestyle="--", linewidth=1.5, label=f"Uyarı Sınırı (%{threshold*100:.1f})")
            ax_sim.set_ylabel("10 Yıllık Risk (%)")
            ax_sim.set_ylim(0, max(prob * 100.0, sim_prob * 100.0, threshold * 100.0) * 1.32)
            ax_sim.grid(axis="y", linestyle=":", alpha=0.6)
            ax_sim.legend(loc="upper right", fontsize=8.3)
            for b in bars_sim:
                h = b.get_height()
                ax_sim.text(b.get_x() + b.get_width() / 2, h + 0.5, f"%{h:.1f}", ha="center", fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig_sim, width="stretch")
            plt.close(fig_sim)

    with tab3:
        _render_scientific_and_qr_section(meta, audit, key_suffix="active")


if __name__ == "__main__":
    main()
