"""
TATO v2 Online Surrogate Predictors.
Predicts remaining time, remaining energy, and thermal horizon risk during active training.
Compliant with TATO v2 Section 6.
"""
import os
import joblib
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler


class OnlinePredictorSuite:
    """Surrogate models predicting remaining budget and upcoming thermal horizon events."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.model_remaining_time = RandomForestRegressor(n_estimators=40, max_depth=4, random_state=42)
        self.model_remaining_energy = RandomForestRegressor(n_estimators=40, max_depth=4, random_state=42)
        self.model_horizon_thermal_risk = RandomForestClassifier(n_estimators=40, max_depth=4, random_state=42)
        self.feature_cols: List[str] = []
        self.is_fitted = False

    def fit(self, df: pd.DataFrame, feature_cols: Optional[List[str]] = None):
        """Fits online surrogates on epoch-level snapshot data."""
        if feature_cols is None:
            self.feature_cols = [
                c for c in df.columns
                if (c.startswith(("config_", "hardware_", "dataset_", "pre_run_", "observed_"))
                    and not c.endswith("_id")
                    and df[c].dtype != "object")
            ]
        else:
            self.feature_cols = feature_cols

        X = df[self.feature_cols].values
        self.scaler.fit(X)
        X_scaled = self.scaler.transform(X)

        y_rem_time = df["remaining_time_to_target_s"].fillna(0.0).values
        y_rem_energy = df["remaining_energy_to_target_wh"].fillna(0.0).values
        y_thermal_event = df["thermal_event_next_horizon"].fillna(0).values.astype(int)

        self.model_remaining_time.fit(X_scaled, y_rem_time)
        self.model_remaining_energy.fit(X_scaled, y_rem_energy)
        self.model_horizon_thermal_risk.fit(X_scaled, y_thermal_event)

        self.is_fitted = True

    def predict(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        """Predicts remaining metrics and upcoming thermal event probability."""
        if not self.is_fitted:
            raise RuntimeError("OnlinePredictorSuite is not fitted yet.")

        # Ensure all required feature columns exist (fill missing with 0.0)
        df_copy = feature_df.copy()
        for col in self.feature_cols:
            if col not in df_copy.columns:
                df_copy[col] = 0.0

        X = df_copy[self.feature_cols].values
        X_scaled = self.scaler.transform(X)

        rem_time_s = np.maximum(0.0, self.model_remaining_time.predict(X_scaled))
        rem_energy_wh = np.maximum(0.0, self.model_remaining_energy.predict(X_scaled))

        if hasattr(self.model_horizon_thermal_risk, "predict_proba"):
            probs = self.model_horizon_thermal_risk.predict_proba(X_scaled)
            p_thermal = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]
        else:
            p_thermal = self.model_horizon_thermal_risk.predict(X_scaled)

        return pd.DataFrame({
            "predicted_remaining_time_min": np.round(rem_time_s / 60.0, 2),
            "predicted_remaining_energy_wh": np.round(rem_energy_wh, 2),
            "thermal_event_next_horizon_prob": np.round(np.clip(p_thermal, 0.0, 1.0), 3)
        })

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath: str) -> "OnlinePredictorSuite":
        return joblib.load(filepath)
