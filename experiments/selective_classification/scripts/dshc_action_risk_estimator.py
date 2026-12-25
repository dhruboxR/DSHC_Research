import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


MODEL_REGISTER = {
    "AR01": ("E03", "FINE"),
    "AR02": ("E03", "PARENT"),
    "AR03": ("E04", "FINE"),
    "AR04": ("E04", "PARENT")
}


class ActionRiskEstimator:

    def __init__(
        self,
        model_id,
        feature_columns,
        outer_fold,
        alpha=1.0,
        minimum_records=50,
        minimum_components=10
    ):

        if model_id not in MODEL_REGISTER:
            raise ValueError("Unknown action-risk model")

        self.model_id = model_id

        self.feature_set, self.action = (
            MODEL_REGISTER[model_id]
        )

        self.feature_columns = list(feature_columns)
        self.outer_fold = int(outer_fold)

        if not self.feature_columns:
            raise ValueError("Empty feature specification")

        if len(set(self.feature_columns)) != len(
            self.feature_columns
        ):
            raise ValueError("Duplicate features")

        if any(
            name.startswith("gold_")
            or name.startswith("realized_")
            for name in self.feature_columns
        ):
            raise ValueError("Prohibited operational feature")

        if alpha != 1.0:
            raise ValueError("Unapproved Ridge alpha")

        self.alpha = float(alpha)

        self.minimum_records = int(minimum_records)

        self.minimum_components = int(
            minimum_components
        )

        if (
            self.minimum_records < 1
            or self.minimum_components < 1
        ):
            raise ValueError("Invalid support requirements")

        self.scaler = None
        self.model = None
        self.constant_risk = None

        self.fitted = False
        self.fit_attempted = False
        self.fit_status = "NOT_FITTED"

        self.profile = None

    def _features(self, frame):

        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Expected pandas DataFrame")

        if frame.columns.tolist() != self.feature_columns:
            raise ValueError("Feature schema mismatch")

        x = frame.to_numpy(dtype=float)

        if len(x) == 0:
            raise ValueError("Empty feature matrix")

        if not np.isfinite(x).all():
            raise ValueError("Nonfinite feature values")

        return x

    def _eligibility(self, eligibility, n):

        mask = np.asarray(eligibility)

        if mask.ndim != 1 or len(mask) != n:
            raise ValueError("Eligibility shape mismatch")

        if not np.isin(mask, [True, False]).all():
            raise ValueError("Nonbinary eligibility")

        return mask.astype(bool)

    def fit(
        self,
        features,
        losses,
        eligibility,
        leakage_groups,
        role,
        outer_fold
    ):

        # Actual development fitting remains disabled.
        # Later integration requires a separately approved
        # authorization interface.

        if role != "synthetic":
            raise PermissionError(
                "Only synthetic fitting is authorized"
            )

        if int(outer_fold) != self.outer_fold:
            raise PermissionError("Outer-fold mismatch")

        if self.fit_attempted:
            raise RuntimeError("Repeated fitting prohibited")

        x = self._features(features)
        mask = self._eligibility(eligibility, len(x))

        y = np.asarray(losses, dtype=float)
        groups = np.asarray(leakage_groups)

        if y.shape != (len(x),):
            raise ValueError("Loss shape mismatch")

        if groups.shape != (len(x),):
            raise ValueError("Group shape mismatch")

        if not np.isfinite(y[mask]).all():
            raise ValueError("Eligible losses must be finite")

        if not (
            (y[mask] >= 0) & (y[mask] <= 1)
        ).all():
            raise ValueError("Loss outside [0, 1]")

        if not np.isnan(y[~mask]).all():
            raise ValueError(
                "Ineligible losses must be NaN"
            )

        if pd.isna(groups[mask]).any():
            raise ValueError("Missing leakage component")

        if any(
            not str(g).strip() for g in groups[mask]
        ):
            raise ValueError("Blank leakage component")

        fit_x = x[mask]
        fit_y = y[mask]

        components = int(
            len(np.unique(groups[mask]))
        )

        self.fit_attempted = True

        self.profile = {
            "population_records": len(x),
            "eligible_records": len(fit_y),
            "eligible_components": components,
            "features": x.shape[1]
        }

        if (
            len(fit_y) < self.minimum_records
            or components < self.minimum_components
        ):

            self.fit_status = "INFEASIBLE_INSUFFICIENT_SUPPORT"
            return self

        self.profile["mean_training_loss"] = float(
            fit_y.mean()
        )

        self.profile["constant_features"] = int(
            (np.ptp(fit_x, axis=0) == 0).sum()
        )

        # Constant supervision uses the observed mean.

        if np.ptp(fit_y) == 0:

            self.constant_risk = float(fit_y.mean())

            self.fitted = True
            self.fit_status = "FITTED_CONSTANT_MEAN"

            return self

        self.scaler = StandardScaler()

        z = self.scaler.fit_transform(fit_x)

        self.model = Ridge(
            alpha=self.alpha,
            fit_intercept=True,
            solver="auto"
        )

        self.model.fit(z, fit_y)

        if not np.isfinite(self.model.coef_).all():
            raise RuntimeError("Nonfinite coefficients")

        if not np.isfinite(self.model.intercept_):
            raise RuntimeError("Nonfinite intercept")

        self.fitted = True
        self.fit_status = "FITTED_RIDGE"

        return self

    def predict(
        self,
        features,
        eligibility,
        role,
        outer_fold
    ):

        if role != "synthetic":
            raise PermissionError(
                "Only synthetic prediction authorized"
            )

        if int(outer_fold) != self.outer_fold:
            raise PermissionError("Outer-fold mismatch")

        if not self.fitted:
            raise RuntimeError("Estimator is not fitted")

        x = self._features(features)
        mask = self._eligibility(eligibility, len(x))

        risk = np.full(len(x), np.nan, dtype=float)

        if not mask.any():
            return risk

        if self.constant_risk is not None:

            risk[mask] = self.constant_risk

        else:

            z = self.scaler.transform(x[mask])

            raw = self.model.predict(z)

            if not np.isfinite(raw).all():
                raise RuntimeError("Nonfinite action risks")

            risk[mask] = np.clip(raw, 0.0, 1.0)

        return risk
