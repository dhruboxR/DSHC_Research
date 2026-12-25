import numpy as np
import warnings

from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

from dshc_training_preprocessing import (
    TrainingOnlyTransformer,
    training_target_profile,
    restore_full_probabilities,
    threshold_probabilities,
    batch_context
)


class LogisticClassificationBaseline:

    def __init__(self, C=1.0, threshold=0.5):

        if C <= 0:
            raise ValueError("Invalid C.")

        self.C = float(C)
        self.threshold = threshold
        self._fitted = False

    def fit(self, batch):

        batch.require_fit()

        if batch.task != "classification":
            raise ValueError("Classification task required.")

        if self._fitted:
            raise RuntimeError("Model already fitted.")

        self.profile = training_target_profile(batch)
        self.context = batch_context(batch)

        self.target_columns = list(batch.targets.columns)

        self.transformer = TrainingOnlyTransformer("tfidf")

        x = self.transformer.fit_transform(batch)
        y = batch.targets.to_numpy(dtype=int)

        self.trainable = self.profile[
            "trainable"
        ].to_numpy(dtype=bool)

        self.models = {}
        self.convergence_warnings = []

        for j in np.flatnonzero(self.trainable):

            estimator = LogisticRegression(
                C=self.C,
                solver="lbfgs",
                l1_ratio=0.0,
                max_iter=2000,
                class_weight=None,
                random_state=42
            )

            with warnings.catch_warnings(record=True) as captured:

                warnings.simplefilter(
                    "always", ConvergenceWarning
                )

                estimator.fit(x, y[:, j])

            for warning in captured:

                if issubclass(
                    warning.category, ConvergenceWarning
                ):

                    self.convergence_warnings.append(
                        self.target_columns[j]
                    )

            if list(estimator.classes_) != [0, 1]:

                raise RuntimeError(
                    "Unexpected binary class ordering."
                )

            self.models[int(j)] = estimator

        self._fitted = True

        return self

    def predict_proba(self, batch):

        if not self._fitted:
            raise RuntimeError("Model not fitted.")

        if batch.role == self.transformer._fit_role:
            raise PermissionError(
                "Held-out prediction batch required."
            )

        if list(batch.targets.columns) != self.target_columns:
            raise ValueError("Target dimension mismatch.")

        x = self.transformer.transform(batch)

        probabilities = np.empty(
            (batch.size, int(self.trainable.sum())),
            dtype=float
        )

        for column, j in enumerate(
            np.flatnonzero(self.trainable)
        ):

            probabilities[:, column] = (
                self.models[int(j)]
                .predict_proba(x)[:, 1]
            )

        return restore_full_probabilities(
            probabilities,
            self.profile,
            batch.size
        )

    def predict(self, batch):

        return threshold_probabilities(
            self.predict_proba(batch),
            self.threshold
        )
