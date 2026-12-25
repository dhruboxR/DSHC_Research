import warnings

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

from dshc_training_preprocessing import (
    TrainingOnlyTransformer,
    training_target_profile,
    batch_context,
    EXPECTED_VALIDATION_ROLES
)


class DefectBaseline:

    REPRESENTATIONS = {
        "D00": None,
        "D01": "linguistic",
        "D02": "tfidf"
    }

    def __init__(self, model_id, target, C=None):

        if model_id not in self.REPRESENTATIONS:
            raise ValueError("Unknown model.")

        if model_id != "D00" and (
            C is None or C <= 0
        ):
            raise ValueError("Invalid regularization parameter.")

        self.model_id = model_id
        self.target = target
        self.C = C

        self._fitted = False
        self.transformer = None
        self.estimator = None
        self.convergence_warnings = 0

    def fit(self, batch):

        batch.require_fit()

        if batch.task != "defect":
            raise ValueError("Defect task required.")

        if self._fitted:
            raise RuntimeError("Model already fitted.")

        if self.target not in batch.targets.columns:
            raise ValueError("Unknown defect target.")

        profile = training_target_profile(batch)

        self.profile = profile.set_index(
            "target"
        ).loc[self.target].to_dict()

        self.prevalence = float(
            self.profile["training_prevalence"]
        )

        self.trainable = bool(
            self.profile["trainable"]
        )

        self.context = batch_context(batch)
        self.fit_role = batch.role

        self.fit_metadata = {
            column: set(batch.metadata[column])
            for column in [
                "requirementID",
                "projectID",
                "leakage_group"
            ]
        }

        y = batch.targets[
            self.target
        ].to_numpy(dtype=int)

        if self.model_id != "D00" and self.trainable:

            self.transformer = TrainingOnlyTransformer(
                self.REPRESENTATIONS[self.model_id]
            )

            x = self.transformer.fit_transform(batch)

            self.estimator = LogisticRegression(
                C=self.C,
                solver="lbfgs",
                l1_ratio=0.0,
                max_iter=2000,
                class_weight=None,
                random_state=42
            )

            with warnings.catch_warnings(record=True) as caught:

                warnings.simplefilter(
                    "always", ConvergenceWarning
                )

                self.estimator.fit(x, y)

            self.convergence_warnings = sum(
                issubclass(item.category, ConvergenceWarning)
                for item in caught
            )

            if list(self.estimator.classes_) != [0, 1]:

                raise RuntimeError(
                    "Unexpected binary class ordering."
                )

        self._fitted = True

        return self

    def predict_proba(self, batch):

        if not self._fitted:
            raise RuntimeError("Model not fitted.")

        if batch_context(batch) != self.context:

            raise PermissionError(
                "Prediction partition context mismatch."
            )

        expected_role = EXPECTED_VALIDATION_ROLES.get(
            self.fit_role
        )

        if batch.role != expected_role:
            raise PermissionError("Prediction role prohibited.")

        for column, training_values in self.fit_metadata.items():

            if not training_values.isdisjoint(
                batch.metadata[column]
            ):
                raise PermissionError(f"Overlap: {column}")

        if self.estimator is None:

            return np.full(
                batch.size,
                self.prevalence,
                dtype=float
            )

        x = self.transformer.transform(batch)

        return self.estimator.predict_proba(x)[:, 1]

    def predict(self, batch):

        return (
            self.predict_proba(batch) >= 0.5
        ).astype(int)
