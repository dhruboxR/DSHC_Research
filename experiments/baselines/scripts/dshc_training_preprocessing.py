import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler


TFIDF_CONFIG = {
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_features": 20000,
    "sublinear_tf": True,
    "norm": "l2",
    "stop_words": None,
    "lowercase": True,
    "dtype": np.float64
}


def validate_targets(targets):

    if not isinstance(targets, pd.DataFrame):
        raise TypeError("Targets must be a DataFrame.")

    if targets.empty:
        raise ValueError("Empty target matrix.")

    if not targets.columns.is_unique:
        raise ValueError("Duplicate target columns.")

    if not targets.isin([0, 1]).all().all():
        raise ValueError("Nonbinary targets.")

    return targets.to_numpy(dtype=int)


def training_target_profile(batch):

    batch.require_fit()

    y = validate_targets(batch.targets)

    n = len(y)

    positive = y.sum(axis=0)
    negative = n - positive

    trainable = (positive > 0) & (negative > 0)

    prevalence = positive / n

    status = np.where(
        positive == 0,
        "ABSENT_POSITIVE",
        np.where(
            negative == 0,
            "ABSENT_NEGATIVE",
            "TRAINABLE"
        )
    )

    fallback = np.where(
        trainable,
        np.nan,
        prevalence
    )

    return pd.DataFrame({
        "target": batch.targets.columns,
        "training_records": n,
        "positive_records": positive,
        "negative_records": negative,
        "training_prevalence": prevalence,
        "target_status": status,
        "trainable": trainable,
        "fallback_probability": fallback
    })


def prevalence_probabilities(profile, n_records):

    if n_records < 1:
        raise ValueError("Invalid prediction size.")

    prevalence = profile[
        "training_prevalence"
    ].to_numpy(dtype=float)

    return np.tile(
        prevalence,
        (n_records, 1)
    )


def restore_full_probabilities(
    trainable_probabilities,
    profile,
    n_records
):

    if n_records < 1:
        raise ValueError("Invalid prediction size.")

    trainable = profile[
        "trainable"
    ].to_numpy(dtype=bool)

    probabilities = np.asarray(
        trainable_probabilities,
        dtype=float
    )

    expected_shape = (
        n_records,
        int(trainable.sum())
    )

    if probabilities.shape != expected_shape:
        raise ValueError(
            "Trainable probability shape mismatch."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError("Nonfinite model probabilities.")

    if np.any(probabilities < 0) or np.any(
        probabilities > 1
    ):
        raise ValueError("Invalid probability range.")

    output = prevalence_probabilities(
        profile,
        n_records
    )

    output[:, trainable] = probabilities

    return output


def threshold_probabilities(
    probabilities,
    threshold=0.5
):

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    if probabilities.ndim != 2:
        raise ValueError("Expected probability matrix.")

    if not 0 < threshold < 1:
        raise ValueError("Invalid threshold.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Nonfinite probabilities.")

    if np.any(probabilities < 0) or np.any(
        probabilities > 1
    ):
        raise ValueError("Invalid probability range.")

    return (
        probabilities >= threshold
    ).astype(int)


def batch_context(batch):

    return (
        batch.population,
        batch.task,
        batch.outer_fold,
        batch.stage,
        batch.crossfit_fold,
        batch.tuning_fold
    )


EXPECTED_VALIDATION_ROLES = {
    "crossfit_fit": "crossfit_holdout",
    "tuning_fit": "tuning_validation",
    "refit_tuning_fit": "refit_tuning_validation"
}


class TrainingOnlyTransformer:

    def __init__(self, representation):

        if representation not in (
            "tfidf",
            "linguistic"
        ):
            raise ValueError("Unknown representation.")

        self.representation = representation

        self._fitted = False

        self.estimator = None

    def fit(self, batch):

        batch.require_fit()

        if self._fitted:
            raise RuntimeError(
                "Create a new transformer for each fit."
            )

        self._context = batch_context(batch)

        self._fit_role = batch.role

        self._fit_ids = set(
            batch.metadata["requirementID"]
        )

        self._fit_projects = set(
            batch.metadata["projectID"]
        )

        self._fit_groups = set(
            batch.metadata["leakage_group"]
        )

        self._fit_order = tuple(
            batch.metadata["requirementID"]
        )

        if self.representation == "tfidf":

            self.estimator = TfidfVectorizer(
                **TFIDF_CONFIG
            )

            self.estimator.fit(
                batch.text.tolist()
            )

        else:

            self._feature_columns = list(
                batch.linguistic_features.columns
            )

            self.estimator = StandardScaler()

            self.estimator.fit(
                batch.linguistic_features
            )

        self._fitted = True

        return self

    def _validate_transform_batch(self, batch):

        if not self._fitted:
            raise RuntimeError("Transformer not fitted.")

        if batch_context(batch) != self._context:
            raise PermissionError(
                "Batch does not match fitted partition."
            )

        ids = set(batch.metadata["requirementID"])

        if batch.role == self._fit_role:

            if tuple(
                batch.metadata["requirementID"]
            ) != self._fit_order:
                raise PermissionError(
                    "Training batch identity mismatch."
                )

            return

        expected_role = EXPECTED_VALIDATION_ROLES.get(
            self._fit_role
        )

        if batch.role != expected_role:
            raise PermissionError(
                "Unexpected transformation role."
            )

        projects = set(
            batch.metadata["projectID"]
        )

        groups = set(
            batch.metadata["leakage_group"]
        )

        if not ids.isdisjoint(self._fit_ids):
            raise PermissionError("Requirement overlap.")

        if not projects.isdisjoint(self._fit_projects):
            raise PermissionError("Project overlap.")

        if not groups.isdisjoint(self._fit_groups):
            raise PermissionError("Component overlap.")

    def transform(self, batch):

        self._validate_transform_batch(batch)

        if self.representation == "tfidf":

            return self.estimator.transform(
                batch.text.tolist()
            )

        if list(
            batch.linguistic_features.columns
        ) != self._feature_columns:
            raise ValueError("Feature order mismatch.")

        return self.estimator.transform(
            batch.linguistic_features
        )

    def fit_transform(self, batch):

        self.fit(batch)

        return self.transform(batch)

    @property
    def feature_count(self):

        if not self._fitted:
            raise RuntimeError("Transformer not fitted.")

        if self.representation == "tfidf":

            return len(self.estimator.vocabulary_)

        return len(self._feature_columns)
