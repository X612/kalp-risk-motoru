"""Sızıntısız klinik ön işleme, özellik seçimi ve Framingham ofis tabanlı risk skoru modülü.

Bu modül hem kalp-risk.ipynb defterinde hem de ileride geliştirilecek Streamlit
arayüzünde joblib ile kaydedilen model boru hattını sorunsuz yüklemek için kullanılır.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


CORE_FEATURES: list[str] = [
    "male",
    "age",
    "cigsPerDay",
    "BPMeds",
    "prevalentStroke",
    "totChol",
    "sysBP",
    "glucose",
]


class ClinicalImputer(BaseEstimator, TransformerMixin):
    """Framingham veri seti için alan bilgisine dayalı, sızıntısız eksik veri doldurucu.

    - cigsPerDay: Aktif sigara içenlerde (currentSmoker == 1) içicilerin medyanı,
      içmeyenlerde (currentSmoker == 0) 0.0 ile doldurulur.
    - BPMeds: Hipertansiyonu olmayanlarda (prevalentHyp == 0) 0.0, olanlarda eğitim
      kümesi hipertansif mod değeri ile doldurulur.
    - glucose: Diyabet durumuna (diabetes == 0/1) göre koşullu medyan ile doldurulur.
    - Kalan sütunlar: Eğitim kümesi medyanı ile doldurulur.
    """

    def fit(self, X: pd.DataFrame, y=None) -> "ClinicalImputer":
        df = pd.DataFrame(X).copy()
        self.columns_: list[str] = list(df.columns)

        smokers = df.loc[df["currentSmoker"] == 1, "cigsPerDay"].dropna()
        self.smoker_cigs_median_: float = float(smokers.median()) if len(smokers) else 0.0

        hyp = df.loc[df["prevalentHyp"] == 1, "BPMeds"].dropna()
        self.hyp_bpmeds_mode_: float = float(hyp.mode().iloc[0]) if len(hyp) else 0.0

        self.gluc_med_d0_: float = float(df.loc[df["diabetes"] == 0, "glucose"].median())
        self.gluc_med_d1_: float = float(df.loc[df["diabetes"] == 1, "glucose"].median())

        self.medians_: dict[str, float] = {
            c: float(df[c].median()) for c in self.columns_
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(X, columns=self.columns_).copy()

        df.loc[(df["currentSmoker"] == 1) & df["cigsPerDay"].isna(), "cigsPerDay"] = (
            self.smoker_cigs_median_
        )
        df.loc[(df["currentSmoker"] == 0) & df["cigsPerDay"].isna(), "cigsPerDay"] = 0.0

        df.loc[(df["prevalentHyp"] == 0) & df["BPMeds"].isna(), "BPMeds"] = 0.0
        df.loc[(df["prevalentHyp"] == 1) & df["BPMeds"].isna(), "BPMeds"] = (
            self.hyp_bpmeds_mode_
        )

        df.loc[(df["diabetes"] == 0) & df["glucose"].isna(), "glucose"] = self.gluc_med_d0_
        df.loc[(df["diabetes"] == 1) & df["glucose"].isna(), "glucose"] = self.gluc_med_d1_

        for col in self.columns_:
            if df[col].isna().any():
                df[col] = df[col].fillna(self.medians_[col])
        return df


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Belirtilen sütun alt kümesini seçer (Pipeline içinde güvenli sütun seçimi)."""

    def __init__(self, columns: list[str] | tuple[str, ...] | None = None):
        self.columns = columns

    def fit(self, X: pd.DataFrame, y=None) -> "ColumnSelector":
        if self.columns is None:
            self.selected_columns_ = list(X.columns)
        else:
            self.selected_columns_ = [c for c in self.columns if c in X.columns]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.selected_columns_].copy()


class DropColumns(BaseEstimator, TransformerMixin):
    """Belirtilen sütunları güvenli biçimde çıkarır."""

    def __init__(self, columns: list[str] | tuple[str, ...] = ()):
        self.columns = columns

    def fit(self, X: pd.DataFrame, y=None) -> "DropColumns":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        to_drop = [c for c in self.columns if c in X.columns]
        return X.drop(columns=to_drop).copy()


def framingham_office_risk(df_in: pd.DataFrame) -> np.ndarray:
    """D'Agostino vd. (2008) ofis tabanlı (BMI, HDL gerektirmeyen) 10 yıllık CVD riski.

    Kaynak: D'Agostino RB et al., General Cardiovascular Risk Profile for Use in Primary Care:
    The Framingham Heart Study, Circulation 2008;117(6):743-753.

    Not: Bu denklem 10 yıllık genel kardiyovasküler hastalık (CVD) riskini tahmin eder;
    TenYearCHD hedefinden biraz daha geniş bir sonlanım tanımladığı için özellikle ayırt
    edicilik (ROC-AUC) kıyaslaması için uygundur.
    """
    age = np.clip(df_in["age"].to_numpy(dtype=float), 1.0, None)
    bmi = np.clip(df_in["BMI"].to_numpy(dtype=float), 1.0, None)
    sbp = np.clip(df_in["sysBP"].to_numpy(dtype=float), 1.0, None)
    bp_meds = df_in["BPMeds"].to_numpy(dtype=float)
    smoker = df_in["currentSmoker"].to_numpy(dtype=float)
    diabetes = df_in["diabetes"].to_numpy(dtype=float)
    male = df_in["male"].to_numpy(dtype=float)

    ln_age = np.log(age)
    ln_bmi = np.log(bmi)
    ln_sbp = np.log(sbp)

    # Erkek katsayıları (S0=0.88431, offset=23.9388)
    xb_m = (
        3.11296 * ln_age
        + 0.79277 * ln_bmi
        + np.where(bp_meds == 1, 1.92672, 1.85508) * ln_sbp
        + 0.70953 * smoker
        + 0.53160 * diabetes
    )
    risk_m = 1.0 - np.power(0.88431, np.exp(xb_m - 23.9388))

    # Kadın katsayıları (S0=0.94833, offset=26.0145)
    xb_f = (
        2.72107 * ln_age
        + 0.51125 * ln_bmi
        + np.where(bp_meds == 1, 2.88267, 2.81291) * ln_sbp
        + 0.61868 * smoker
        + 0.77763 * diabetes
    )
    risk_f = 1.0 - np.power(0.94833, np.exp(xb_f - 26.0145))

    return np.where(male == 1, risk_m, risk_f)
