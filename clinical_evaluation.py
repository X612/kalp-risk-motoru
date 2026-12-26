"""Alt Grup Adalet/Kalibrasyon Denetimi ve TRIPOD+AI Karar Eğrisi Analizi (DCA) modülü.

Kaynaklar:
- Vickers, A. J., & Elkin, E. B. (2006). Decision curve analysis: a novel method for
  evaluating prediction models. Medical Decision Making, 26(6), 565-574.
- Collins, G. S. et al. (2024). TRIPOD+AI statement: updated guidance for reporting
  clinical prediction models that use regression or machine learning methods. BMJ, 385, e078378.
"""

from __future__ import annotations

import json
import os
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from preprocessing import (
    CORE_FEATURES,
    ClinicalImputer,
    ColumnSelector,
    framingham_office_risk,
)

RANDOM_STATE = 42


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 1000,
    seed: int = RANDOM_STATE,
) -> tuple[float, float]:
    """1.000 tekrarlı bootstrap ile %95 ROC-AUC güven aralığı hesaplar."""
    rng = np.random.RandomState(seed)
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    aucs: list[float] = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(yt), len(yt))
        if len(np.unique(yt[idx])) < 2:
            continue
        aucs.append(float(roc_auc_score(yt[idx], yp[idx])))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(lo), float(hi)


def compute_decision_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray,
) -> pd.DataFrame:
    """Vickers & Elkin (2006) Karar Eğrisi Analizi (Net Benefit & Kaçınılan Gereksiz Sevk)."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    n = float(len(yt))
    prevalence = float(yt.mean())

    rows: list[dict[str, float]] = []
    for pt in thresholds:
        pt_f = float(pt)
        odds = pt_f / (1.0 - pt_f)
        preds = (yp >= pt_f).astype(int)
        tp = float(((preds == 1) & (yt == 1)).sum())
        fp = float(((preds == 1) & (yt == 0)).sum())

        nb_model = (tp / n) - (fp / n) * odds
        nb_all = prevalence - (1.0 - prevalence) * odds
        nb_none = 0.0
        # 100 kişi başına önlenen gereksiz müdahale/sevk sayısı
        avoided_per_100 = max(0.0, ((nb_model - nb_all) / odds) * 100.0) if odds > 0 else 0.0

        rows.append(
            {
                "threshold": pt_f,
                "nb_model": nb_model,
                "nb_all": nb_all,
                "nb_none": nb_none,
                "avoided_per_100": avoided_per_100,
            }
        )
    return pd.DataFrame(rows)


def evaluate_subgroups(
    X_eval: pd.DataFrame,
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.148,
    n_boot: int = 1000,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Cinsiyet ve yaş alt gruplarında ayırt edicilik, kalibrasyon (E/O) ve eşik başarımı."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)

    subgroups: list[tuple[str, np.ndarray]] = [
        ("Tüm Test Kümesi", np.ones(len(X_eval), dtype=bool)),
        ("Kadın (male=0)", (X_eval["male"].to_numpy() == 0)),
        ("Erkek (male=1)", (X_eval["male"].to_numpy() == 1)),
        ("< 50 Yaş", (X_eval["age"].to_numpy() < 50)),
        ("≥ 50 Yaş", (X_eval["age"].to_numpy() >= 50)),
    ]

    records: list[dict[str, Any]] = []
    for label, mask in subgroups:
        yt_s = yt[mask]
        yp_s = yp[mask]
        n_s = int(len(yt_s))
        pos_s = int(yt_s.sum())
        obs_rate = float(yt_s.mean())
        pred_rate = float(yp_s.mean())
        eo_ratio = pred_rate / obs_rate if obs_rate > 0 else float("nan")

        auc = float(roc_auc_score(yt_s, yp_s))
        ci_lo, ci_hi = bootstrap_auc_ci(yt_s, yp_s, n_boot=n_boot, seed=seed)
        pr_auc = float(average_precision_score(yt_s, yp_s))
        brier = float(brier_score_loss(yt_s, yp_s))

        preds = (yp_s >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt_s, preds, labels=[0, 1]).ravel()
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

        records.append(
            {
                "Alt Grup": label,
                "n": n_s,
                "Pozitif": pos_s,
                "Gözlenen Risk (%)": round(obs_rate * 100.0, 2),
                "Tahmin Ort. Risk (%)": round(pred_rate * 100.0, 2),
                "E/O Oranı": round(eo_ratio, 3),
                "ROC-AUC": round(auc, 3),
                "%95 GA Alt": round(ci_lo, 3),
                "%95 GA Üst": round(ci_hi, 3),
                "PR-AUC": round(pr_auc, 3),
                "Brier": round(brier, 3),
                "Duyarlılık": round(recall, 3),
                "Özgüllük": round(specificity, 3),
            }
        )
    return pd.DataFrame(records)


def run_full_clinical_audit(
    csv_path: str = "framingham_heart_study.csv",
    fig_dir: str = "figures",
    model_dir: str = "models",
) -> dict[str, Any]:
    """Alt grup adalet analizi, DCA eğrileri ve SHAP parametrelerini üretir ve kaydeder."""
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    df = pd.read_csv(csv_path)
    X = df.drop(columns="TenYearCHD")
    y = df["TenYearCHD"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    final_model = Pipeline(
        [
            ("imp", ClinicalImputer()),
            ("sel", ColumnSelector(CORE_FEATURES)),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.05, max_iter=2000)),
        ]
    )
    baseline_model = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000)),
        ]
    )

    final_model.fit(X_train, y_train)
    baseline_model.fit(X_train, y_train)

    p_final_test = final_model.predict_proba(X_test)[:, 1]
    p_base_test = baseline_model.predict_proba(X_test)[:, 1]

    frs_imp = ClinicalImputer().fit(X_train)
    p_frs_test = framingham_office_risk(frs_imp.transform(X_test))

    threshold = 0.148

    # 1. Alt grup analizi
    sub_df = evaluate_subgroups(X_test, y_test, p_final_test, threshold=threshold)

    # Şekil: Alt Grup Adalet ve Kalibrasyon Grafiği
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=150)

    y_pos = np.arange(len(sub_df))
    aucs = sub_df["ROC-AUC"].to_numpy()
    err_low = aucs - sub_df["%95 GA Alt"].to_numpy()
    err_high = sub_df["%95 GA Üst"].to_numpy() - aucs
    colors = ["#1e3a8a", "#0f766e", "#2563eb", "#7c3aed", "#b45309"]

    axes[0].barh(
        y_pos,
        aucs,
        xerr=[err_low, err_high],
        color=colors,
        alpha=0.88,
        capsize=4,
        height=0.58,
    )
    axes[0].axvline(aucs[0], color="#dc2626", linestyle="--", linewidth=1.5, label=f"Genel Test AUC ({aucs[0]:.3f})")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(sub_df["Alt Grup"])
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.45, 0.90)
    axes[0].set_xlabel("ROC-AUC (%95 Bootstrap Güven Aralığı)")
    axes[0].set_title("A) Alt Gruplarda Ayırt Edicilik (ROC-AUC)")
    axes[0].grid(axis="x", linestyle=":", alpha=0.6)
    axes[0].legend(loc="lower right", fontsize=9)
    for i, v in enumerate(aucs):
        axes[0].text(v + 0.008, i - 0.14, f"{v:.3f}", fontsize=9, fontweight="bold", color="#111827")

    # Panel B: Gözlenen vs Tahmin Edilen Ortalama Risk (Kalibrasyon Uyumu)
    width = 0.36
    axes[1].bar(
        y_pos - width / 2,
        sub_df["Gözlenen Risk (%)"],
        width=width,
        color="#334155",
        label="Gözlenen Gerçek KKH Oranı (%)",
    )
    axes[1].bar(
        y_pos + width / 2,
        sub_df["Tahmin Ort. Risk (%)"],
        width=width,
        color="#0284c7",
        label="Model Ortalama Tahmin Riski (%)",
    )
    axes[1].set_xticks(y_pos)
    axes[1].set_xticklabels(sub_df["Alt Grup"], rotation=18, ha="right")
    axes[1].set_ylabel("10 Yıllık KKH Riski (%)")
    axes[1].set_ylim(0, max(sub_df["Gözlenen Risk (%)"].max(), sub_df["Tahmin Ort. Risk (%)"].max()) * 1.25)
    axes[1].set_title("B) Alt Grup Kalibrasyon Uyumu (Gözlenen vs. Tahmin)")
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)
    axes[1].legend(loc="upper left", fontsize=9)
    for i, eo in enumerate(sub_df["E/O Oranı"]):
        top_y = max(sub_df["Gözlenen Risk (%)"].iloc[i], sub_df["Tahmin Ort. Risk (%)"].iloc[i])
        axes[1].text(i, top_y + 0.7, f"E/O={eo:.2f}", ha="center", fontsize=8.5, fontweight="bold", color="#0f172a")

    plt.tight_layout()
    subgroup_fig_path = os.path.join(fig_dir, "subgroup_fairness.png")
    plt.savefig(subgroup_fig_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2. Karar Eğrisi Analizi (Decision Curve Analysis - DCA)
    thresholds = np.linspace(0.05, 0.40, 71)
    dca_final = compute_decision_curve(y_test.to_numpy(), p_final_test, thresholds)
    dca_base = compute_decision_curve(y_test.to_numpy(), p_base_test, thresholds)
    dca_frs = compute_decision_curve(y_test.to_numpy(), p_frs_test, thresholds)

    dca_at_thr = compute_decision_curve(y_test.to_numpy(), p_final_test, np.array([threshold])).iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=150)

    axes[0].plot(thresholds * 100, dca_final["nb_model"], color="#1d4ed8", linewidth=2.4, label="Final Model LR (8 çekirdek)")
    axes[0].plot(thresholds * 100, dca_base["nb_model"], color="#64748b", linestyle="--", linewidth=1.6, label="Baseline LR (15 değişken)")
    axes[0].plot(thresholds * 100, dca_frs["nb_model"], color="#059669", linestyle="-.", linewidth=1.8, label="Framingham 2008 (Ofis/BMI)")
    axes[0].plot(thresholds * 100, dca_final["nb_all"], color="#dc2626", linestyle=":", linewidth=1.8, label="Herkesi Sevk Et (Treat All)")
    axes[0].axhline(0.0, color="#111827", linewidth=1.2, label="Kimseyi Sevk Etme (Treat None)")
    axes[0].axvline(threshold * 100, color="#d97706", linestyle="--", linewidth=1.5, label=f"Seçilen Eşik (%{threshold*100:.1f})")

    axes[0].set_xlim(5, 40)
    axes[0].set_ylim(-0.03, 0.13)
    axes[0].set_xlabel("Karar Eşiği Olasılığı (%)")
    axes[0].set_ylabel("Net Klinik Fayda (Net Benefit)")
    axes[0].set_title("A) Karar Eğrisi Analizi (TRIPOD+AI Net Benefit)")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(loc="upper right", fontsize=8.5)

    axes[1].plot(thresholds * 100, dca_final["avoided_per_100"], color="#1d4ed8", linewidth=2.4, label="Final Model LR (8 çekirdek)")
    axes[1].plot(thresholds * 100, dca_base["avoided_per_100"], color="#64748b", linestyle="--", linewidth=1.6, label="Baseline LR (15 değişken)")
    axes[1].axvline(threshold * 100, color="#d97706", linestyle="--", linewidth=1.5, label=f"Seçilen Eşik (%{threshold*100:.1f} -> {dca_at_thr['avoided_per_100']:.1f}/100 kişi)")
    axes[1].set_xlim(5, 40)
    axes[1].set_ylim(0, 75)
    axes[1].set_xlabel("Karar Eşiği Olasılığı (%)")
    axes[1].set_ylabel("100 Kişi Başına Önlenen Gereksiz Sevk")
    axes[1].set_title("B) Kaçınılan Gereksiz İleri Tetkik / Sevk Sayısı")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(loc="lower right", fontsize=8.8)

    plt.tight_layout()
    dca_fig_path = os.path.join(fig_dir, "decision_curve_dca.png")
    plt.savefig(dca_fig_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 3. SHAP tam doğrusal parametrelerini meta veriye ekle (Streamlit'te sıfır gecikmeli tam SHAP için)
    sc: StandardScaler = final_model.named_steps["sc"]
    clf: LogisticRegression = final_model.named_steps["clf"]
    X_train_imp = final_model.named_steps["sel"].transform(final_model.named_steps["imp"].transform(X_train))
    X_train_scaled = sc.transform(X_train_imp)
    bg_scaled_mean = X_train_scaled.mean(axis=0).tolist()

    meta_path = os.path.join(model_dir, "model_metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    else:
        meta = {}

    meta["scaler_mean"] = {c: round(float(m), 6) for c, m in zip(CORE_FEATURES, sc.mean_)}
    meta["scaler_scale"] = {c: round(float(s), 6) for c, s in zip(CORE_FEATURES, sc.scale_)}
    meta["lr_coef"] = {c: round(float(w), 6) for c, w in zip(CORE_FEATURES, clf.coef_[0])}
    meta["lr_intercept"] = round(float(clf.intercept_[0]), 6)
    meta["shap_bg_scaled_mean"] = {c: round(float(m), 6) for c, m in zip(CORE_FEATURES, bg_scaled_mean)}
    meta["dca_at_threshold"] = {
        "threshold": threshold,
        "net_benefit_model": round(float(dca_at_thr["nb_model"]), 4),
        "net_benefit_treat_all": round(float(dca_at_thr["nb_all"]), 4),
        "net_benefit_gain_over_all": round(float(dca_at_thr["nb_model"] - dca_at_thr["nb_all"]), 4),
        "avoided_unnecessary_referrals_per_100": round(float(dca_at_thr["avoided_per_100"]), 2),
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    summary = {
        "subgroups": sub_df.to_dict(orient="records"),
        "dca_at_threshold": meta["dca_at_threshold"],
        "dca_positive_range_pct": [
            round(float(dca_final.loc[dca_final["nb_model"] > np.maximum(dca_final["nb_all"], 0.0), "threshold"].min() * 100), 1),
            round(float(dca_final.loc[dca_final["nb_model"] > np.maximum(dca_final["nb_all"], 0.0), "threshold"].max() * 100), 1),
        ],
    }
    summary_path = os.path.join(model_dir, "clinical_evaluation_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


if __name__ == "__main__":
    res = run_full_clinical_audit()
    print("=== ALT GRUP ADALET VE KALİBRASYON ANALİZİ ===")
    print(pd.DataFrame(res["subgroups"]).to_string(index=False))
    print("\n=== KARAR EĞRİSİ ANALİZİ (EŞİK = 0.148) ===")
    print(json.dumps(res["dca_at_threshold"], ensure_ascii=False, indent=2))
    print("Pozitif net fayda aralığı (%):", res["dca_positive_range_pct"])
