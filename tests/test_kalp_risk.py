"""Kalp Hastalıkları Tespit Yapay Zeka Motoru — Otomatik Yazılım ve Klinik Mantık Test Paketi.

Çalıştırmak için:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import math
import os
import sys
import unittest

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app import (
     build_downloadable_html_report,
    check_clinical_alerts,
    compute_local_shap,
    predict_chd_risk,
)
from clinical_evaluation import compute_decision_curve, evaluate_subgroups
from preprocessing import (
    CORE_FEATURES,
    ClinicalImputer,
    ColumnSelector,
    DropColumns,
    framingham_office_risk,
)
from qr_utils import generate_qr_matrix, qr_png_bytes


class TestClinicalPreprocessing(unittest.TestCase):
    """ClinicalImputer sızıntısızlık ve klinik alan bilgisi kurallarını doğrular."""

    def setUp(self) -> None:
        self.train_df = pd.DataFrame(
            {
                "male": [1, 0, 1, 0, 1, 0],
                "age": [45, 50, 55, 60, 42, 48],
                "currentSmoker": [1, 1, 1, 0, 0, 0],
                "cigsPerDay": [10.0, 20.0, 30.0, 0.0, 0.0, np.nan],
                "prevalentHyp": [1, 1, 1, 0, 0, 1],
                "BPMeds": [1.0, 1.0, 0.0, 0.0, np.nan, np.nan],
                "diabetes": [1, 1, 0, 0, 0, 1],
                "glucose": [140.0, 160.0, 75.0, 80.0, 85.0, np.nan],
                "totChol": [210.0, 230.0, 250.0, 200.0, 220.0, np.nan],
                "sysBP": [130.0, 145.0, 150.0, 120.0, 118.0, 142.0],
                "prevalentStroke": [0, 0, 0, 0, 0, 0],
            }
        )

    def test_conditional_smoker_and_diabetes_imputation(self) -> None:
        imp = ClinicalImputer().fit(self.train_df)
        test_cases = pd.DataFrame(
            {
                "male": [1, 0],
                "age": [52, 47],
                "currentSmoker": [1, 0],
                "cigsPerDay": [np.nan, np.nan],
                "prevalentHyp": [1, 0],
                "BPMeds": [np.nan, np.nan],
                "diabetes": [1, 0],
                "glucose": [np.nan, np.nan],
                "totChol": [np.nan, 205.0],
                "sysBP": [135.0, 115.0],
                "prevalentStroke": [0, 0],
            }
        )
        out = imp.transform(test_cases)
        # Aktif içicide medyan (20.0), içmeyende 0.0 olmalı
        self.assertAlmostEqual(float(out.loc[0, "cigsPerDay"]), 20.0)
        self.assertAlmostEqual(float(out.loc[1, "cigsPerDay"]), 0.0)
        # Hipertansifte mod (1.0), olmayanda 0.0 olmalı
        self.assertAlmostEqual(float(out.loc[0, "BPMeds"]), 1.0)
        self.assertAlmostEqual(float(out.loc[1, "BPMeds"]), 0.0)
        # Diyabetlide 150.0, diyabetsizde 80.0 olmalı
        self.assertAlmostEqual(float(out.loc[0, "glucose"]), 150.0)
        self.assertAlmostEqual(float(out.loc[1, "glucose"]), 80.0)

    def test_zero_data_leakage_from_test_set(self) -> None:
        imp = ClinicalImputer().fit(self.train_df)
        extreme_test = pd.DataFrame(
            {
                "male": [1, 1, 1],
                "age": [50, 50, 50],
                "currentSmoker": [1, 1, 1],
                "cigsPerDay": [9999.0, 9999.0, np.nan],
                "prevalentHyp": [0, 0, 0],
                "BPMeds": [0.0, 0.0, 0.0],
                "diabetes": [0, 0, 0],
                "glucose": [9999.0, 9999.0, np.nan],
                "totChol": [9999.0, 9999.0, np.nan],
                "sysBP": [120.0, 120.0, 120.0],
                "prevalentStroke": [0, 0, 0],
            }
        )
        out = imp.transform(extreme_test)
        # Test kümesindeki 9999 uç değerleri doldurma istatistiğini etkilememeli
        self.assertAlmostEqual(float(out.loc[2, "cigsPerDay"]), 20.0)
        self.assertAlmostEqual(float(out.loc[2, "glucose"]), 80.0)
        self.assertAlmostEqual(float(out.loc[2, "totChol"]), 220.0)

    def test_column_selector_and_drop_columns(self) -> None:
        sel = ColumnSelector(["age", "sysBP"]).fit(self.train_df)
        self.assertEqual(list(sel.transform(self.train_df).columns), ["age", "sysBP"])
        drp = DropColumns(["currentSmoker", "non_existent"]).fit(self.train_df)
        self.assertNotIn("currentSmoker", drp.transform(self.train_df).columns)


class TestFinalModelAndClinicalLogic(unittest.TestCase):
    """Eğitilmiş final modelin monotonluk, SHAP toplamsallığı ve kalibrasyon mantığını doğrular."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.model = joblib.load(os.path.join(ROOT_DIR, "models", "final_model.joblib"))
        with open(os.path.join(ROOT_DIR, "models", "model_metadata.json"), encoding="utf-8") as f:
            cls.meta = json.load(f)

    def test_metadata_and_feature_alignment(self) -> None:
        self.assertEqual(self.meta["features"], CORE_FEATURES)
        self.assertEqual(len(CORE_FEATURES), 8)
        self.assertGreater(self.meta["threshold"], 0.05)
        self.assertLess(self.meta["threshold"], 0.50)

    def test_clinical_monotonicity_all_eight_features(self) -> None:
        """Diğer tüm değişkenler sabitken risk faktörü artışı tahmini riski düşürmemelidir."""
        base_patient = {
            "male": 0.0,
            "age": 48.0,
            "cigsPerDay": 0.0,
            "BPMeds": 0.0,
            "prevalentStroke": 0.0,
            "totChol": 210.0,
            "sysBP": 122.0,
            "glucose": 85.0,
        }
        p_base = predict_chd_risk(self.model, base_patient)
        self.assertTrue(0.0 < p_base < 1.0)

        increments = {
            "male": 1.0,
            "age": 62.0,
            "cigsPerDay": 25.0,
            "BPMeds": 1.0,
            "prevalentStroke": 1.0,
            "totChol": 280.0,
            "sysBP": 165.0,
            "glucose": 160.0,
        }
        for feat, higher_val in increments.items():
            modified = dict(base_patient)
            modified[feat] = higher_val
            p_new = predict_chd_risk(self.model, modified)
            self.assertGreater(
                p_new,
                p_base,
                msg=f"Klinik monotonluk ihlali: {feat} artışı riski artırmadı ({p_base:.4f} -> {p_new:.4f})",
            )

    def test_local_shap_exact_logit_additivity(self) -> None:
        """Lokal SHAP değerlerinin toplamı + taban log-olasılık = model tam logit çıktısı olmalıdır."""
        sample = {
            "male": 1.0,
            "age": 58.0,
            "cigsPerDay": 20.0,
            "BPMeds": 1.0,
            "prevalentStroke": 0.0,
            "totChol": 255.0,
            "sysBP": 152.0,
            "glucose": 112.0,
        }
        prob = predict_chd_risk(self.model, sample)
        exact_logit = math.log(prob / (1.0 - prob))

        shap_df = compute_local_shap(self.meta, self.model, sample)
        bg_offset = sum(
            float(self.meta["lr_coef"][c]) * float(self.meta["shap_bg_scaled_mean"][c])
            for c in CORE_FEATURES
        )
        base_value = float(self.meta["lr_intercept"]) + bg_offset
        reconstructed_logit = base_value + float(shap_df["shap_value"].sum())
        self.assertAlmostEqual(exact_logit, reconstructed_logit, places=4)

    def test_framingham_2008_and_dca(self) -> None:
        df_frs = pd.DataFrame(
            [
                {"age": 40, "BMI": 22.5, "sysBP": 115, "BPMeds": 0, "currentSmoker": 0, "diabetes": 0, "male": 0},
                {"age": 65, "BMI": 31.0, "sysBP": 165, "BPMeds": 1, "currentSmoker": 1, "diabetes": 1, "male": 1},
            ]
        )
        risks = framingham_office_risk(df_frs)
        self.assertEqual(len(risks), 2)
        self.assertTrue(0.0 < risks[0] < risks[1] < 1.0)

        y_true = np.array([0, 0, 0, 0, 1, 0, 1, 0, 0, 1])
        y_prob = np.array([0.05, 0.08, 0.11, 0.12, 0.35, 0.16, 0.42, 0.09, 0.07, 0.28])
        dca = compute_decision_curve(y_true, y_prob, np.array([0.15]))
        self.assertGreater(float(dca["nb_model"].iloc[0]), float(dca["nb_all"].iloc[0]))

    def test_clinical_safety_alerts_and_qr_and_html(self) -> None:
        crisis_patient = {
            "male": 1.0,
            "age": 60.0,
            "cigsPerDay": 15.0,
            "BPMeds": 1.0,
            "prevalentStroke": 1.0,
            "totChol": 260.0,
            "sysBP": 188.0,
            "glucose": 220.0,
        }
        alerts = check_clinical_alerts(crisis_patient)
        error_msgs = [m for lvl, m in alerts if lvl == "error"]
        self.assertGreaterEqual(len(error_msgs), 3)

        mat = generate_qr_matrix("https://kalp-risk-motoru.streamlit.app")
        self.assertGreaterEqual(len(mat), 25)
        png = qr_png_bytes("https://kalp-risk-motoru.streamlit.app")
        self.assertTrue(png.startswith(b"\x89PNG"))

        shap_df = compute_local_shap(self.meta, self.model, crisis_patient)
        html = build_downloadable_html_report(crisis_patient, 0.42, 0.148, 0.48, 27.5, shap_df, alerts)
        self.assertIn("ÖNEMLİ TIBBİ UYARI", html)
        self.assertIn("%42.0", html)


class TestStreamlitAppIntegration(unittest.TestCase):
    """Streamlit web arayüzünün boş başlangıç durumunu ve hesaplama akışını doğrular."""

    def test_streamlit_app_renders_without_exception(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(os.path.join(ROOT_DIR, "app.py"), default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, msg=f"İlk açılış hatası: {at.exception}")
        # İlk açılışta hiçbir kişisel alan ön-dolu olmamalıdır
        self.assertIsNone(at.session_state["in_sex"])
        self.assertIsNone(at.session_state["in_age"])
        self.assertFalse(at.session_state["show_results"])

        # Örnek profil tıklandığında tüm sonuçlar, simülatör ve metrikler hatasız yüklenmelidir
        at.button[1].click().run()
        self.assertEqual(len(at.exception), 0, msg=f"Hesaplama sonrası hata: {at.exception}")
        self.assertTrue(at.session_state["show_results"])
        self.assertGreaterEqual(len(at.metric), 8)


if __name__ == "__main__":
    unittest.main()
