import warnings

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning


class ErrorEstimator:

    def __init__(
        self,
        estimator_id,
        feature_columns,
        outer_fold,
        oracle_only=False
    ):

        self.estimator_id = estimator_id
        self.feature_columns = list(feature_columns)
        self.outer_fold = int(outer_fold)
        self.oracle_only = bool(oracle_only)

        if not self.feature_columns:
            raise ValueError("Empty feature specification")

        if len(set(self.feature_columns)) != len(
            self.feature_columns
        ):
            raise ValueError("Duplicate feature names")

        if estimator_id == "E07" and not oracle_only:
            raise ValueError("E07 requires oracle-only mode")

        if not oracle_only and any(
            name.startswith("gold_")
            for name in self.feature_columns
        ):
            raise ValueError("Gold operational input prohibited")

        self.scaler = None
        self.model = None
        self.fitted = False
        self.fit_status = "NOT_FITTED"
        self.profile = None

    def _validate_features(self, features):

        if not isinstance(features, pd.DataFrame):
            raise TypeError("Expected pandas DataFrame")

        if features.columns.tolist() != self.feature_columns:
            raise ValueError("Feature schema or order mismatch")

        x = features.to_numpy(dtype=float)

        if len(x) == 0:
            raise ValueError("Empty feature matrix")

        if not np.isfinite(x).all():
            raise ValueError("Nonfinite feature values")

        return x

    def fit(
        self,
        features,
        outcome,
        role,
        outer_fold
    ):

        if role not in [
            "synthetic",
            "development_oof"
        ]:
            raise PermissionError("Unauthorized fitting role")

        if int(outer_fold) != self.outer_fold:
            raise PermissionError("Outer-fold mismatch")

        if self.fitted:
            raise RuntimeError("Refitting prohibited")

        x = self._validate_features(features)
        y = np.asarray(outcome)

        if y.ndim != 1 or len(y) != len(x):
            raise ValueError("Supervision shape mismatch")

        if not np.isin(y, [0, 1]).all():
            raise ValueError("Nonbinary supervision")

        self.profile = {
            "records": len(y),
            "error_records": int(y.sum()),
            "correct_records": int((y == 0).sum()),
            "features": x.shape[1],
            "constant_features": int(
                (np.ptp(x, axis=0) == 0).sum()
            ),
            "training_error_prevalence": float(y.mean())
        }

        if len(np.unique(y)) < 2:

            self.fit_status = "INFEASIBLE_SINGLE_CLASS"
            return self

        self.scaler = StandardScaler()

        z = self.scaler.fit_transform(x)

        self.model = LogisticRegression(
            C=1.0,
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=2000,
            class_weight=None,
            random_state=42
        )

        with warnings.catch_warnings(record=True) as captured:

            warnings.simplefilter("always")
            self.model.fit(z, y)

        if any(
            issubclass(w.category, ConvergenceWarning)
            for w in captured
        ):

            self.fit_status = "INFEASIBLE_NONCONVERGENCE"
            return self

        if not np.isfinite(self.model.coef_).all():
            raise RuntimeError("Nonfinite model coefficients")

        if not np.isfinite(self.model.intercept_).all():
            raise RuntimeError("Nonfinite intercept")

        self.fitted = True
        self.fit_status = "FITTED"

        self.profile["iterations"] = int(
            self.model.n_iter_[0]
        )

        return self

    def predict_proba(
        self,
        features,
        role,
        outer_fold
    ):

        if role not in [
            "synthetic",
            "development_fit_diagnostic"
        ]:
            raise PermissionError("Unauthorized prediction role")

        if int(outer_fold) != self.outer_fold:
            raise PermissionError("Outer-fold mismatch")

        if not self.fitted:
            raise RuntimeError("Estimator is not fitted")

        x = self._validate_features(features)

        z = self.scaler.transform(x)

        probability = self.model.predict_proba(z)[:, 1]

        if not np.isfinite(probability).all():
            raise RuntimeError("Nonfinite probabilities")

        if not ((probability >= 0) &
                (probability <= 1)).all():
            raise RuntimeError("Invalid probability range")

        return probability
