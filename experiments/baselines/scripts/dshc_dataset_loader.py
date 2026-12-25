from pathlib import Path
from dataclasses import dataclass

import hashlib
import json

import pandas as pd


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

WORK = ROOT / "experiments/baselines"

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

PREP = "dataset/preparation/outputs"

EXPECTED_INVENTORY_HASH = (
    "997450fc6371ff41f943bcbb92c83179e"
    "4f4b807f105fc480d20169e9e5e38e9"
)

POPULATION_FILES = {
    "primary": "04_primary_population_retained.csv",
    "alternative_defect": "02_defect_population_candidate.csv",
    "pilot_inclusive": "02_pilot_inclusive_population_candidate.csv"
}

DEFECT_TARGETS = [
    "non_conformance",
    "non_singularity",
    "ambiguity_cue_present"
]

STAGES = {
    "outer": {
        "file": "05_outer_partition_assignments.csv",
        "roles": ["train"]
    },

    "crossfit": {
        "file": "06_crossfit_assignments.csv",
        "roles": ["crossfit_fit", "crossfit_holdout"]
    },

    "nested_tuning": {
        "file": "06_nested_base_tuning_assignments.csv",
        "roles": ["tuning_fit", "tuning_validation"]
    },

    "final_refit_tuning": {
        "file": "06_final_refit_tuning_assignments.csv",
        "roles": [
            "refit_tuning_fit",
            "refit_tuning_validation"
        ]
    }
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class DatasetBatch:

    metadata: pd.DataFrame
    text: pd.Series
    targets: pd.DataFrame
    linguistic_features: pd.DataFrame

    population: str
    task: str
    stage: str
    role: str
    outer_fold: int
    crossfit_fold: int | None
    tuning_fold: int | None

    @property
    def size(self):
        return len(self.metadata)

    @property
    def fit_allowed(self):
        return self.role in {
            "train",
            "crossfit_fit",
            "tuning_fit",
            "refit_tuning_fit"
        }

    def require_fit(self):

        if not self.fit_allowed:
            raise PermissionError(
                "Model fitting prohibited on this batch."
            )


class FrozenDatasetLoader:

    def __init__(self):

        self._release_path = (
            FREEZE / "DSHC_v1_release_manifest.json"
        )

        release = json.loads(
            self._release_path.read_text()
        )

        assert release["release_id"] == "DSHC_v1"
        assert release["dataset_frozen"] is True

        digest = hashlib.sha256(
            json.dumps(
                release["artifacts"],
                sort_keys=True,
                ensure_ascii=False
            ).encode("utf-8")
        ).hexdigest()

        if digest != EXPECTED_INVENTORY_HASH:
            raise RuntimeError("Frozen inventory changed.")

        self._inventory = {
            item["path"]: item["sha256"]
            for item in release["artifacts"]
        }

        self._authorization_path = (
            WORK /
            "configs/00_experimental_authorization.json"
        )

        initialization = json.loads(
            (
                WORK /
                "outputs/validated/"
                "00_baseline_workspace_initialization_manifest.json"
            ).read_text()
        )

        self._authorization_hash = next(
            item["sha256"]
            for item in initialization["exported_artifacts"]
            if item["path"] ==
            "experiments/baselines/configs/"
            "00_experimental_authorization.json"
        )

        self._assert_authorized()

        self.taxonomy = self._read_json(
            "03_hierarchical_taxonomy.json"
        )

        self.classification_columns = (
            self.taxonomy["parent_target_columns"]
            + self.taxonomy["child_target_columns"]
        )

        self.feature_columns = self._read_json(
            "07_text_feature_definition.json"
        )["feature_columns"]

        self._outer = self._read_csv(
            "splits",
            STAGES["outer"]["file"]
        )

    def _assert_authorized(self):

        if sha256(self._authorization_path) != (
            self._authorization_hash
        ):
            raise PermissionError(
                "Authorization configuration changed."
            )

        authorization = json.loads(
            self._authorization_path.read_text()
        )

        if authorization[
            "development_only_validation_allowed"
        ] is not True:
            raise PermissionError(
                "Development access not authorized."
            )

        if authorization["outer_test_prediction_allowed"]:
            raise PermissionError(
                "Unexpected outer test authorization."
            )

    def _verified_path(self, relative):

        if relative not in self._inventory:
            raise RuntimeError(
                f"Unregistered frozen artifact: {relative}"
            )

        path = FREEZE / relative

        if sha256(path) != self._inventory[relative]:
            raise RuntimeError(
                f"Frozen artifact changed: {relative}"
            )

        return path

    def _read_json(self, filename):

        path = self._verified_path(
            f"{PREP}/validated/{filename}"
        )

        return json.loads(path.read_text())

    def _read_csv(self, directory, filename):

        path = self._verified_path(
            f"{PREP}/{directory}/{filename}"
        )

        return pd.read_csv(
            path,
            dtype=str,
            encoding="utf-8",
            keep_default_na=False,
            na_filter=False
        )

    def load(
        self,
        outer_fold,
        stage,
        role,
        population="primary",
        task="classification",
        crossfit_fold=None,
        tuning_fold=None
    ):

        self._assert_authorized()

        if outer_fold not in (1, 2, 3):
            raise ValueError("Invalid outer fold.")

        if stage not in STAGES:
            raise ValueError("Unknown experimental stage.")

        if role not in STAGES[stage]["roles"]:
            raise PermissionError(
                f"Role not authorized: {stage}/{role}"
            )

        if population not in POPULATION_FILES:
            raise ValueError("Unknown population.")

        if task not in ("classification", "defect"):
            raise ValueError("Unknown prediction task.")

        if (
            task == "classification"
            and population == "alternative_defect"
        ):
            raise ValueError(
                "Alternative defect population "
                "is not a classification population."
            )

        requires_crossfit = stage in {
            "crossfit", "nested_tuning"
        }

        requires_tuning = stage in {
            "nested_tuning", "final_refit_tuning"
        }

        if requires_crossfit:

            if crossfit_fold not in (1, 2, 3):
                raise ValueError("Invalid crossfit fold.")

        elif crossfit_fold is not None:
            raise ValueError("Unexpected crossfit fold.")

        if requires_tuning:

            if tuning_fold not in (1, 2, 3):
                raise ValueError("Invalid tuning fold.")

        elif tuning_fold is not None:
            raise ValueError("Unexpected tuning fold.")

        development = self._outer.loc[
            self._outer["fold"].eq(str(outer_fold))
            & self._outer["partition"].eq("train")
        ].copy()

        if stage == "outer":

            selected = development.copy()

        else:

            assignments = self._read_csv(
                "splits",
                STAGES[stage]["file"]
            )

            mask = (
                assignments["outer_fold"].eq(
                    str(outer_fold)
                )
                & assignments["role"].eq(role)
            )

            if requires_crossfit:

                mask &= assignments[
                    "crossfit_fold"
                ].eq(str(crossfit_fold))

            if requires_tuning:

                mask &= assignments[
                    "tuning_fold"
                ].eq(str(tuning_fold))

            selected = assignments.loc[mask].copy()

        if not selected["requirementID"].is_unique:
            raise RuntimeError(
                "Duplicate partition identifiers."
            )

        allowed_ids = set(development["requirementID"])

        if not set(selected["requirementID"]) <= allowed_ids:
            raise PermissionError(
                "Partition crosses development boundary."
            )

        if stage == "nested_tuning":

            crossfit = self._read_csv(
                "splits",
                STAGES["crossfit"]["file"]
            )

            corresponding_fit = crossfit.loc[
                crossfit["outer_fold"].eq(str(outer_fold))
                & crossfit["crossfit_fold"].eq(
                    str(crossfit_fold)
                )
                & crossfit["role"].eq("crossfit_fit")
            ]

            if not set(selected["requirementID"]) <= set(
                corresponding_fit["requirementID"]
            ):
                raise PermissionError(
                    "Nested tuning crosses crossfit-fit boundary."
                )

        # Read source data and immediately restrict it
        # to the requested population and allowed partition.

        source = self._read_csv(
            "validated",
            POPULATION_FILES[population]
        )

        metadata = selected[
            ["requirementID", "projectID", "leakage_group"]
        ].copy()

        metadata = metadata.loc[
            metadata["requirementID"].isin(
                source["requirementID"]
            )
        ]

        metadata = metadata.sort_values(
            "requirementID"
        ).reset_index(drop=True)

        if metadata.empty:
            raise RuntimeError("Empty requested population.")

        ids = metadata["requirementID"].tolist()

        source = source.set_index(
            "requirementID"
        ).loc[ids]

        if source["projectID"].tolist() != (
            metadata["projectID"].tolist()
        ):
            raise RuntimeError("Project alignment failure.")

        text = source["requirementText"].reset_index(
            drop=True
        )

        if task == "classification":

            columns = self.classification_columns

            target_file = (
                f"03_{population}_hierarchical_targets.csv"
            )

        else:

            columns = DEFECT_TARGETS

            target_file = (
                f"03_{population}_provisional_defect_targets.csv"
            )

        target_data = self._read_csv(
            "validated",
            target_file
        ).set_index("requirementID").loc[ids]

        if target_data["projectID"].tolist() != (
            metadata["projectID"].tolist()
        ):
            raise RuntimeError("Target project mismatch.")

        targets = target_data[columns].reset_index(
            drop=True
        ).astype(int)

        features = self._read_csv(
            "validated",
            f"07_{population}_text_control_features.csv"
        ).set_index("requirementID").loc[ids]

        features = features[
            self.feature_columns
        ].reset_index(drop=True).astype(float)

        return DatasetBatch(
            metadata=metadata,
            text=text,
            targets=targets,
            linguistic_features=features,
            population=population,
            task=task,
            stage=stage,
            role=role,
            outer_fold=outer_fold,
            crossfit_fold=crossfit_fold,
            tuning_fold=tuning_fold
        )
