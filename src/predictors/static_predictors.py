"""
TATO v2 Static Surrogate Predictors.
Implements the 5 surrogate models:
1. Target Reachability Classifier (P(Q >= Q*))
2. Energy-to-Target Regressor (Wh)
3. Time-to-Target Regressor (s)
4. Throttling Risk Classifier (P(Throttling))
5. Peak GPU Temperature Regressor (°C)
Compliant with TATO v2 Section 5.
"""
import os
import joblib
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.gaussian_process import GaussianProcessRegressor, GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor, LGBMClassifier

from ..features.validator import validate_static_feature_names


class StaticPredictorSuite:
    """
    Unified container holding all 5 static surrogate predictors.
    Includes feature scaling and model persistence.
    """

    def __init__(self, model_type: str = "rf"):
        """
        model_type: 'rf' (Random Forest), 'ridge', 'gpr', or 'lgbm'
        """
        self.model_type = model_type.lower()
        self.scaler = StandardScaler()
        self.feature_cols: List[str] = []

        # Initialize models according to type
        if self.model_type == "rf":
            self.model_target_reached = RandomForestClassifier(n_estimators=50, max_depth=4, random_state=42)
            self.model_energy = RandomForestRegressor(n_estimators=50, max_depth=4, random_state=42)
            self.model_time = RandomForestRegressor(n_estimators=50, max_depth=4, random_state=42)
            self.model_throttle = RandomForestClassifier(n_estimators=50, max_depth=4, random_state=42)
            self.model_peak_temp = RandomForestRegressor(n_estimators=50, max_depth=4, random_state=42)

        elif self.model_type == "lgbm":
            # Strict constrained hyperparameters from Section 5.4
            self.model_target_reached = LGBMClassifier(
                n_estimators=50, max_depth=3, num_leaves=7, min_child_samples=5,
                learning_rate=0.05, verbose=-1, random_state=42
            )
            self.model_energy = LGBMRegressor(
                n_estimators=50, max_depth=3, num_leaves=7, min_child_samples=5,
                learning_rate=0.05, verbose=-1, random_state=42
            )
            self.model_time = LGBMRegressor(
                n_estimators=50, max_depth=3, num_leaves=7, min_child_samples=5,
                learning_rate=0.05, verbose=-1, random_state=42
            )
            self.model_throttle = LGBMClassifier(
                n_estimators=50, max_depth=3, num_leaves=7, min_child_samples=5,
                learning_rate=0.05, verbose=-1, random_state=42
            )
            self.model_peak_temp = LGBMRegressor(
                n_estimators=50, max_depth=3, num_leaves=7, min_child_samples=5,
                learning_rate=0.05, verbose=-1, random_state=42
            )

        elif self.model_type == "gpr":
            kernel = C(1.0, (1e-3, 1e3)) * RBF(10.0, (1e-2, 1e2))
            self.model_target_reached = GaussianProcessClassifier(kernel=kernel, random_state=42)
            self.model_energy = GaussianProcessRegressor(kernel=kernel, alpha=1e-2, random_state=42)
            self.model_time = GaussianProcessRegressor(kernel=kernel, alpha=1e-2, random_state=42)
            self.model_throttle = GaussianProcessClassifier(kernel=kernel, random_state=42)
            self.model_peak_temp = GaussianProcessRegressor(kernel=kernel, alpha=1e-2, random_state=42)

        else:  # ridge / linear
            self.model_target_reached = LogisticRegression(C=1.0, random_state=42)
            self.model_energy = Ridge(alpha=1.0)
            self.model_time = Ridge(alpha=1.0)
            self.model_throttle = LogisticRegression(C=1.0, random_state=42)
            self.model_peak_temp = Ridge(alpha=1.0)

        self._target_constant_prob: Optional[float] = None
        self._throttle_constant_prob: Optional[float] = None
        self.is_fitted = False

    @staticmethod
    def _positive_class_prob(model: Any, X_scaled: np.ndarray) -> np.ndarray:
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_scaled)
            classes = list(getattr(model, "classes_", []))
            if 1 in classes:
                return probs[:, classes.index(1)]
            return np.zeros(len(X_scaled), dtype=float)
        return np.asarray(model.predict(X_scaled), dtype=float)

    def fit(self, df: pd.DataFrame, feature_cols: Optional[List[str]] = None):
        """Fits all 5 surrogate models on the profiling dataset."""
        if feature_cols is None:
            self.feature_cols = [
                c for c in df.columns
                if c.startswith(("config_", "hardware_", "dataset_", "pre_run_"))
                and not c.endswith("_id")
                and df[c].dtype != "object"
            ]
        else:
            self.feature_cols = feature_cols

        # Anti-leakage assertion
        validate_static_feature_names(self.feature_cols)

        X_all = df[self.feature_cols].values
        self.scaler.fit(X_all)
        X_scaled = self.scaler.transform(X_all)

        # 1. Target Reachability (guard single-class subsets safely)
        y_reached = df["target_reached"].values.astype(int)
        if len(np.unique(y_reached)) < 2:
            self._target_constant_prob = float(y_reached[0]) if len(y_reached) > 0 else 0.0
        else:
            self._target_constant_prob = None
            self.model_target_reached.fit(X_scaled, y_reached)

        # 2 & 3: Energy and Time only on runs that reached target! (Section 13.2)
        success_mask = (y_reached == 1) & df["target_energy_to_target_wh"].notna()
        if np.sum(success_mask) >= 3:
            X_success = X_scaled[success_mask]
            y_energy = df.loc[success_mask, "target_energy_to_target_wh"].values.astype(float)
            y_time = df.loc[success_mask, "target_time_to_target_s"].values.astype(float)

            self.model_energy.fit(X_success, y_energy)
            self.model_time.fit(X_success, y_time)
        else:
            # Fallback if too few reached
            self.model_energy.fit(X_scaled, np.zeros(len(X_scaled)))
            self.model_time.fit(X_scaled, np.zeros(len(X_scaled)))

        # 4. Throttling risk (guard single-class subsets safely)
        y_throttle = df["throttled"].values.astype(int)
        if len(np.unique(y_throttle)) < 2:
            self._throttle_constant_prob = float(y_throttle[0]) if len(y_throttle) > 0 else 0.0
        else:
            self._throttle_constant_prob = None
            self.model_throttle.fit(X_scaled, y_throttle)

        # 5. Peak GPU Temperature
        y_peak_temp = df["full_run_gpu_temp_max_c"].values.astype(float)
        self.model_peak_temp.fit(X_scaled, y_peak_temp)

        self.is_fitted = True

    def predict(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        """
        Runs batch predictions across candidates.
        Returns a DataFrame with columns:
        [target_probability, predicted_energy_to_target_wh, predicted_time_to_target_min,
         throttle_probability, predicted_peak_gpu_temp_c]
        """
        if not self.is_fitted:
            raise RuntimeError("StaticPredictorSuite is not fitted yet.")

        # Ensure columns match
        X = feature_df[self.feature_cols].values
        X_scaled = self.scaler.transform(X)

        # Target probability
        if getattr(self, "_target_constant_prob", None) is not None:
            p_target = np.full(len(X_scaled), float(self._target_constant_prob), dtype=float)
        else:
            p_target = self._positive_class_prob(self.model_target_reached, X_scaled)

        # Energy & Time
        pred_energy = self.model_energy.predict(X_scaled)
        pred_time_s = self.model_time.predict(X_scaled)
        pred_time_min = np.maximum(0.1, pred_time_s / 60.0)

        # Throttling probability
        if getattr(self, "_throttle_constant_prob", None) is not None:
            p_throttle = np.full(len(X_scaled), float(self._throttle_constant_prob), dtype=float)
        else:
            p_throttle = self._positive_class_prob(self.model_throttle, X_scaled)

        # Peak GPU temp
        pred_peak_temp = self.model_peak_temp.predict(X_scaled)

        results = pd.DataFrame({
            "target_probability": np.clip(p_target, 0.0, 1.0),
            "predicted_energy_to_target_wh": np.maximum(0.1, pred_energy),
            "predicted_time_to_target_min": pred_time_min,
            "throttle_probability": np.clip(p_throttle, 0.0, 1.0),
            "predicted_peak_gpu_temp_c": pred_peak_temp
        })
        return results

    def save(self, filepath: str):
        """Serializes predictor suite to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath: str) -> "StaticPredictorSuite":
        """Loads serialized predictor suite from disk."""
        return joblib.load(filepath)
