import numpy as np

from dshc_training_preprocessing import (
    training_target_profile,
    prevalence_probabilities,
    threshold_probabilities,
    batch_context,
    EXPECTED_VALIDATION_ROLES
)


class ClassificationPrevalenceBaseline:

    def __init__(self, threshold=0.5):

        if not 0 < threshold < 1:
            raise ValueError("Invalid threshold.")

        self.threshold = threshold
        self._fitted = False

    def fit(self, batch):

        batch.require_fit()

        if batch.task != "classification":
            raise ValueError("Expected classification task.")

        if self._fitted:
            raise RuntimeError("Baseline already fitted.")

        self.profile = training_target_profile(batch)

        self.target_columns = list(batch.targets.columns)

        self.context = batch_context(batch)

        self.fit_role = batch.role

        self.fit_ids = set(
            batch.metadata["requirementID"]
        )

        self.fit_projects = set(
            batch.metadata["projectID"]
        )

        self.fit_groups = set(
            batch.metadata["leakage_group"]
        )

        self._fitted = True

        return self

    def predict_proba(self, batch):

        if not self._fitted:
            raise RuntimeError("Baseline not fitted.")

        if batch_context(batch) != self.context:
            raise PermissionError("Partition context mismatch.")

        expected_role = EXPECTED_VALIDATION_ROLES.get(
            self.fit_role
        )

        if batch.role != expected_role:
            raise PermissionError("Prediction role not allowed.")

        if not self.fit_ids.isdisjoint(
            batch.metadata["requirementID"]
        ):
            raise PermissionError("Requirement overlap.")

        if not self.fit_projects.isdisjoint(
            batch.metadata["projectID"]
        ):
            raise PermissionError("Project overlap.")

        if not self.fit_groups.isdisjoint(
            batch.metadata["leakage_group"]
        ):
            raise PermissionError("Component overlap.")

        if list(batch.targets.columns) != self.target_columns:
            raise ValueError("Target dimension mismatch.")

        return prevalence_probabilities(
            self.profile,
            batch.size
        )

    def predict(self, batch):

        return threshold_probabilities(
            self.predict_proba(batch),
            self.threshold
        )
