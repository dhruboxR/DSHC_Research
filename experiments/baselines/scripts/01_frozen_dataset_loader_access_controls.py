from pathlib import Path
from datetime import datetime

import hashlib
import json
import py_compile

import pandas as pd
import numpy as np

# ============================================================
# DSHC RESEARCH
# PHASE 4 | BASELINE IMPLEMENTATION
# 01 | FROZEN DATASET LOADER AND PARTITION ACCESS CONTROLS
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

WORK = ROOT / "experiments/baselines"

SCRIPT_DIR = WORK / "scripts"
OUT = WORK / "outputs"

TABLE_DIR = OUT / "tables"
REPORT_DIR = OUT / "reports"
VALIDATED_DIR = OUT / "validated"

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

REPORT = []
TESTS = []
SAVED = []


def log(message=""):
    print(message)
    REPORT.append(str(message))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8"
    )
    SAVED.append(path)


def save_csv(path, data):
    pd.DataFrame(data).to_csv(path, index=False)
    SAVED.append(path)


def check(name, condition):

    passed = bool(condition)

    TESTS.append({
        "test": name,
        "status": "PASS" if passed else "FAIL"
    })

    log(f"{name:65s}: {'PASS' if passed else 'FAIL'}")

    assert passed, name


def rejected(function, exception=PermissionError):

    try:
        function()
    except exception:
        return True

    return False


log("=" * 80)
log("DSHC RESEARCH")
log("PHASE 4 | BASELINE IMPLEMENTATION")
log("01 | FROZEN DATASET LOADER AND ACCESS CONTROLS")
log("=" * 80)
log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

log("\n1. INHERITED ARTIFACT VERIFICATION")
log("-" * 80)

initialization = read_json(
    VALIDATED_DIR /
    "00_baseline_workspace_initialization_manifest.json"
)

release_path = FREEZE / "DSHC_v1_release_manifest.json"

release = read_json(release_path)

check(
    "Phase 4 initialization validated",
    initialization["all_validation_checks_passed"]
)

check(
    "Frozen release manifest unchanged",
    sha256(release_path)
    == initialization["frozen_release_manifest_sha256"]
)

check(
    "Frozen inventory checksum aligned",
    release["inventory_sha256"]
    == initialization["frozen_inventory_sha256"]
)

for artifact in initialization["exported_artifacts"]:

    path = ROOT / artifact["path"]

    assert sha256(path) == artifact["sha256"], path

log("Script 00 artifact integrity: PASS")

for artifact in release["artifacts"]:

    path = FREEZE / artifact["path"]

    assert sha256(path) == artifact["sha256"], path

log(f"Frozen artifacts verified: {len(release['artifacts'])}")

# ============================================================
# 2. CREATE REUSABLE DATASET LOADER
# ============================================================

log("\n2. CREATE REUSABLE DATASET LOADER")
log("-" * 80)

module_path = SCRIPT_DIR / "dshc_dataset_loader.py"

module_code = r'''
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
'''

module_path.write_text(
    module_code.strip() + "\n",
    encoding="utf-8"
)

py_compile.compile(str(module_path), doraise=True)

SAVED.append(module_path)

log(f"Created module: {module_path.name}")

# ============================================================
# 3. INITIALIZE AND VALIDATE LOADER
# ============================================================

log("\n3. DATASET LOADER VALIDATION")
log("-" * 80)

from dshc_dataset_loader import FrozenDatasetLoader

loader = FrozenDatasetLoader()

profiles = []

EXPECTED_DEVELOPMENT = {
    1: 860,
    2: 934,
    3: 779
}


def validate_batch(batch):

    assert batch.size > 0

    assert batch.metadata["requirementID"].is_unique

    assert len(batch.text) == batch.size
    assert len(batch.targets) == batch.size
    assert len(batch.linguistic_features) == batch.size

    assert batch.targets.isin([0, 1]).all().all()

    assert np.isfinite(
        batch.linguistic_features.to_numpy()
    ).all()

    assert batch.linguistic_features.shape[1] == 29

    assert batch.text.str.strip().ne("").all()

    assert batch.targets.shape[1] == (
        49 if batch.task == "classification" else 3
    )

    profiles.append({
        "population": batch.population,
        "task": batch.task,
        "outer_fold": batch.outer_fold,
        "stage": batch.stage,
        "role": batch.role,
        "crossfit_fold": batch.crossfit_fold,
        "tuning_fold": batch.tuning_fold,
        "records": batch.size,
        "projects": batch.metadata["projectID"].nunique(),
        "components": batch.metadata["leakage_group"].nunique(),
        "fit_allowed": batch.fit_allowed
    })


def validate_pair(fit, validation):

    validate_batch(fit)
    validate_batch(validation)

    fit.require_fit()

    assert rejected(validation.require_fit)

    for column in [
        "requirementID",
        "projectID",
        "leakage_group"
    ]:

        assert set(
            fit.metadata[column]
        ).isdisjoint(
            validation.metadata[column]
        ), column


# ============================================================
# 4. OUTER DEVELOPMENT ACCESS
# ============================================================

log("\n4. OUTER DEVELOPMENT ACCESS")
log("-" * 80)

population_tasks = [
    ("primary", "classification"),
    ("primary", "defect"),
    ("alternative_defect", "defect"),
    ("pilot_inclusive", "classification"),
    ("pilot_inclusive", "defect")
]

for fold in [1, 2, 3]:

    for population, task in population_tasks:

        batch = loader.load(
            outer_fold=fold,
            stage="outer",
            role="train",
            population=population,
            task=task
        )

        validate_batch(batch)

        batch.require_fit()

        if population == "primary":

            assert batch.size == EXPECTED_DEVELOPMENT[fold]

    check(
        f"Fold {fold}: all population/task combinations",
        True
    )

# ============================================================
# 5. CROSS-FITTING AND NESTED PARTITIONS
# ============================================================

log("\n5. CROSS-FITTING AND NESTED PARTITIONS")
log("-" * 80)

oof_records = []

for fold in [1, 2, 3]:

    development = loader.load(
        outer_fold=fold,
        stage="outer",
        role="train"
    )

    development_ids = set(
        development.metadata["requirementID"]
    )

    holdout_ids = []

    for crossfit_fold in [1, 2, 3]:

        fit = loader.load(
            outer_fold=fold,
            stage="crossfit",
            role="crossfit_fit",
            crossfit_fold=crossfit_fold
        )

        holdout = loader.load(
            outer_fold=fold,
            stage="crossfit",
            role="crossfit_holdout",
            crossfit_fold=crossfit_fold
        )

        validate_pair(fit, holdout)

        fit_ids = set(fit.metadata["requirementID"])

        current_holdout = set(
            holdout.metadata["requirementID"]
        )

        assert fit_ids | current_holdout == development_ids

        holdout_ids.extend(current_holdout)

        for requirement_id in current_holdout:

            oof_records.append({
                "outer_fold": str(fold),
                "crossfit_fold": str(crossfit_fold),
                "requirementID": requirement_id
            })

        for tuning_fold in [1, 2, 3]:

            nested_fit = loader.load(
                outer_fold=fold,
                stage="nested_tuning",
                role="tuning_fit",
                crossfit_fold=crossfit_fold,
                tuning_fold=tuning_fold
            )

            nested_validation = loader.load(
                outer_fold=fold,
                stage="nested_tuning",
                role="tuning_validation",
                crossfit_fold=crossfit_fold,
                tuning_fold=tuning_fold
            )

            validate_pair(
                nested_fit,
                nested_validation
            )

            nested_ids = (
                set(nested_fit.metadata["requirementID"])
                | set(
                    nested_validation.metadata["requirementID"]
                )
            )

            assert nested_ids == fit_ids

    check(
        f"Fold {fold}: complete crossfit coverage",
        set(holdout_ids) == development_ids
        and len(holdout_ids) == len(development_ids)
    )

    check(
        f"Fold {fold}: nested tuning isolation",
        True
    )

    for tuning_fold in [1, 2, 3]:

        refit = loader.load(
            outer_fold=fold,
            stage="final_refit_tuning",
            role="refit_tuning_fit",
            tuning_fold=tuning_fold
        )

        validation = loader.load(
            outer_fold=fold,
            stage="final_refit_tuning",
            role="refit_tuning_validation",
            tuning_fold=tuning_fold
        )

        validate_pair(refit, validation)

        assert (
            set(refit.metadata["requirementID"])
            | set(validation.metadata["requirementID"])
        ) == development_ids

    check(
        f"Fold {fold}: final refit tuning isolation",
        True
    )

# ============================================================
# 6. SENSITIVITY POPULATION ACCESS VALIDATION
# ============================================================

log("\n6. SENSITIVITY POPULATION ACCESS VALIDATION")
log("-" * 80)

for fold in [1, 2, 3]:

    for population, task in population_tasks[1:]:

        for crossfit_fold in [1, 2, 3]:

            fit = loader.load(
                outer_fold=fold,
                stage="crossfit",
                role="crossfit_fit",
                crossfit_fold=crossfit_fold,
                population=population,
                task=task
            )

            holdout = loader.load(
                outer_fold=fold,
                stage="crossfit",
                role="crossfit_holdout",
                crossfit_fold=crossfit_fold,
                population=population,
                task=task
            )

            validate_pair(fit, holdout)

    check(
        f"Fold {fold}: additional population crossfit isolation",
        True
    )

# ============================================================
# 7. OOF SLOT RECONCILIATION
# ============================================================

log("\n7. OOF SLOT RECONCILIATION")
log("-" * 80)

actual_oof = pd.DataFrame(oof_records)

expected_oof = pd.read_csv(
    FREEZE /
    "dataset/preparation/outputs/splits/"
    "06_primary_oof_prediction_slots.csv",
    dtype=str,
    keep_default_na=False
)

columns = [
    "outer_fold",
    "crossfit_fold",
    "requirementID"
]

check(
    "Primary OOF slot count",
    len(actual_oof) == 2573
)

check(
    "Primary OOF slots unique within outer folds",
    not actual_oof.duplicated(
        ["outer_fold", "requirementID"]
    ).any()
)

check(
    "Loader OOF slots match frozen specification",
    set(map(tuple, actual_oof[columns].to_numpy()))
    == set(map(tuple, expected_oof[columns].to_numpy()))
)

# ============================================================
# 8. ACCESS CONTROL TESTS
# ============================================================

log("\n8. ACCESS CONTROL TESTS")
log("-" * 80)

for fold in [1, 2, 3]:

    check(
        f"Fold {fold}: outer test access denied",
        rejected(
            lambda: loader.load(
                outer_fold=fold,
                stage="outer",
                role="test"
            )
        )
    )

    check(
        f"Fold {fold}: reserved calibration access denied",
        rejected(
            lambda: loader.load(
                outer_fold=fold,
                stage="outer",
                role="calibration"
            )
        )
    )

check(
    "Invalid outer fold rejected",
    rejected(
        lambda: loader.load(
            outer_fold=4,
            stage="outer",
            role="train"
        ),
        ValueError
    )
)

check(
    "Alternative defect population classification rejected",
    rejected(
        lambda: loader.load(
            outer_fold=1,
            stage="outer",
            role="train",
            population="alternative_defect",
            task="classification"
        ),
        ValueError
    )
)

check(
    "Missing crossfit identifier rejected",
    rejected(
        lambda: loader.load(
            outer_fold=1,
            stage="crossfit",
            role="crossfit_fit"
        ),
        ValueError
    )
)

check(
    "Missing nested tuning identifier rejected",
    rejected(
        lambda: loader.load(
            outer_fold=1,
            stage="nested_tuning",
            role="tuning_fit",
            crossfit_fold=1
        ),
        ValueError
    )
)

validation_batch = loader.load(
    outer_fold=1,
    stage="crossfit",
    role="crossfit_holdout",
    crossfit_fold=1
)

check(
    "Crossfit holdout fitting permission denied",
    rejected(validation_batch.require_fit)
)

check(
    "Operational text input contains no annotation columns",
    isinstance(validation_batch.text, pd.Series)
    and validation_batch.text.name == "requirementText"
)

check(
    "Linguistic feature allowlist preserved",
    list(validation_batch.linguistic_features.columns)
    == loader.feature_columns
)

check(
    "Raw gold annotation fields excluded from features",
    not {
        "isConforming",
        "isAtomic",
        "isAmbiguous",
        "characteristic",
        "subCharacteristic",
        "requirementType",
        "constraintCategory",
        "pilotFlag",
        "projectID",
        "requirementID"
    }.intersection(
        validation_batch.linguistic_features.columns
    )
)

# ============================================================
# 9. LOADER ACCESS CONTRACT
# ============================================================

log("\n9. LOADER ACCESS CONTRACT")
log("-" * 80)

contract = {
    "research_name": "DSHC",
    "phase": 4,

    "frozen_release": "DSHC_v1",

    "data_loader_module": str(
        module_path.relative_to(ROOT)
    ),

    "supported_populations": [
        "primary",
        "alternative_defect",
        "pilot_inclusive"
    ],

    "supported_tasks": [
        "classification",
        "defect"
    ],

    "classification_dimensions": 49,
    "defect_dimensions": 3,
    "linguistic_dimensions": 29,

    "allowed_training_roles": [
        "train",
        "crossfit_fit",
        "tuning_fit",
        "refit_tuning_fit"
    ],

    "allowed_development_prediction_roles": [
        "crossfit_holdout",
        "tuning_validation",
        "refit_tuning_validation"
    ],

    "reserved_calibration_access": False,
    "outer_test_access": False,

    "gold_targets_separated_from_text_inputs": True,
    "metadata_separated_from_operational_features": True,

    "fit_permission_check_required": True,

    "frozen_files_modified": False,

    "security_boundary": (
        "Application-level experimental guardrails; "
        "not operating-system access isolation."
    ),

    "holdout_targets_available_for_development_evaluation": True,

    "crossfit_holdout_for_hyperparameter_selection": False,

    "crossfit_holdout_for_model_fitting": False,

    "full_transformer_execution_authorized": False
}

save_json(
    WORK / "configs/01_dataset_loader_contract.json",
    contract
)

# ============================================================
# 10. FINAL ARTIFACT PRESERVATION
# ============================================================

log("\n10. FINAL ARTIFACT PRESERVATION")
log("-" * 80)

for artifact in release["artifacts"]:

    path = FREEZE / artifact["path"]

    assert sha256(path) == artifact["sha256"], path

check(
    "All 422 frozen artifacts remain unchanged",
    len(release["artifacts"]) == 422
)

check(
    "Frozen release manifest preserved",
    sha256(release_path)
    == initialization["frozen_release_manifest_sha256"]
)

# ============================================================
# 11. SAVE OUTPUTS
# ============================================================

log("\n11. SAVE VALIDATION ARTIFACTS")
log("-" * 80)

save_csv(
    TABLE_DIR / "01_dataset_loader_batch_profiles.csv",
    profiles
)

save_csv(
    TABLE_DIR / "01_access_control_validation_tests.csv",
    TESTS
)

save_csv(
    TABLE_DIR / "01_verified_primary_oof_slots.csv",
    actual_oof.sort_values(columns)
)

manifest = {
    "research_name": "DSHC",
    "phase": 4,
    "script": "01",

    "created_at": datetime.now().isoformat(),

    "frozen_release": "DSHC_v1",

    "source_dataset_sha256": (
        initialization["source_dataset_sha256"]
    ),

    "frozen_inventory_sha256": (
        release["inventory_sha256"]
    ),

    "frozen_artifacts_verified": 422,

    "validated_batch_profiles": len(profiles),
    "validation_checks": len(TESTS),

    "all_validation_checks_passed": all(
        item["status"] == "PASS"
        for item in TESTS
    ),

    "primary_oof_slots_verified": len(actual_oof),

    "dataset_loader_implemented": True,
    "dataset_loader_validated": True,
    "partition_access_controls_implemented": True,

    "classification_dimensions": 49,
    "defect_dimensions": 3,
    "linguistic_dimensions": 29,

    "reserved_calibration_access_authorized": False,
    "outer_test_execution_authorized": False,

    "training_permission_guard_implemented": True,

    "frozen_artifacts_modified": False,
    "traditional_baselines_implemented": False,

    "model_training_performed": False,
    "actual_oof_predictions_generated": False,
    "empirical_hypotheses_tested": False,

    "exported_artifacts": [
        {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]
}

save_json(
    VALIDATED_DIR /
    "01_frozen_dataset_loader_manifest.json",
    manifest
)

# ============================================================
# 12. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("01 | FINAL DATASET LOADER SUMMARY")
log("=" * 80)

log("Frozen artifacts verified       : 422")
log(f"Validated batch profiles        : {len(profiles)}")
log(f"Validation checks               : {len(TESTS)}")
log("Failed checks                   : 0")
log("Supported populations           : 3")
log("Classification dimensions       : 49")
log("Defect dimensions               : 3")
log("Linguistic dimensions           : 29")
log(f"Verified primary OOF slots       : {len(actual_oof)}")

log("\nRESEARCH STATUS")

log("Frozen dataset loader           : IMPLEMENTED")
log("Dataset loader validation       : PASS")
log("Development partition access    : AUTHORIZED")
log("Nested partition isolation      : PASS")
log("OOF slot reconciliation         : PASS")
log("Reserved calibration access     : BLOCKED")
log("Outer test access               : BLOCKED")
log("Operational gold label leakage  : NOT DETECTED IN LOADER")
log("Frozen artifact modification    : NO")
log("Model training                  : NO")
log("Actual OOF predictions          : NO")

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED:
    log(str(path.relative_to(ROOT)))

report_path = (
    REPORT_DIR /
    "01_frozen_dataset_loader_access_controls_report.txt"
)

log(str(report_path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("01 | FROZEN DATASET LOADER VALIDATION COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
