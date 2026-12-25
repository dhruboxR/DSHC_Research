from pathlib import Path
from datetime import datetime

import hashlib
import json
import py_compile
import gc

import pandas as pd
import numpy as np

from dshc_dataset_loader import FrozenDatasetLoader

# ============================================================
# DSHC RESEARCH
# PHASE 4 | BASELINE IMPLEMENTATION
# 02 | TRAINING-ONLY TARGET AND FEATURE TRANSFORMATIONS
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

WORK = ROOT / "experiments/baselines"
OUT = WORK / "outputs"

SCRIPT_DIR = WORK / "scripts"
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
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    SAVED.append(path)


def save_csv(path, data):

    pd.DataFrame(data).to_csv(
        path,
        index=False
    )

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
log("02 | TRAINING-ONLY TARGET AND FEATURE TRANSFORMATIONS")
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

loader_manifest = read_json(
    VALIDATED_DIR /
    "01_frozen_dataset_loader_manifest.json"
)

release_path = FREEZE / "DSHC_v1_release_manifest.json"

release = read_json(release_path)

check(
    "Phase 4 initialization passed",
    initialization["all_validation_checks_passed"]
)

check(
    "Dataset loader validation passed",
    loader_manifest["all_validation_checks_passed"]
)

check(
    "Dataset loader implemented",
    loader_manifest["dataset_loader_implemented"]
)

check(
    "Frozen release manifest preserved",
    sha256(release_path)
    == initialization["frozen_release_manifest_sha256"]
)

verified = set()

for manifest in [initialization, loader_manifest]:

    for artifact in manifest["exported_artifacts"]:

        path = ROOT / artifact["path"]

        assert sha256(path) == artifact["sha256"], path

        verified.add(artifact["path"])

log(f"Verified inherited artifacts: {len(verified)}")

for artifact in release["artifacts"]:

    path = FREEZE / artifact["path"]

    assert sha256(path) == artifact["sha256"], path

log(f"Verified frozen artifacts: {len(release['artifacts'])}")

# ============================================================
# 2. CREATE REUSABLE PREPROCESSING MODULE
# ============================================================

log("\n2. CREATE REUSABLE PREPROCESSING MODULE")
log("-" * 80)

module_path = SCRIPT_DIR / "dshc_training_preprocessing.py"

module_code = r'''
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
'''

module_path.write_text(
    module_code.strip() + "\n",
    encoding="utf-8"
)

py_compile.compile(
    str(module_path),
    doraise=True
)

SAVED.append(module_path)

log(f"Created module: {module_path.name}")

from dshc_training_preprocessing import (
    TFIDF_CONFIG,
    training_target_profile,
    prevalence_probabilities,
    restore_full_probabilities,
    threshold_probabilities,
    TrainingOnlyTransformer
)

loader = FrozenDatasetLoader()

# ============================================================
# 3. TRAINING-ONLY TARGET SUPPORT AUDIT
# ============================================================

log("\n3. TRAINING-ONLY TARGET SUPPORT AUDIT")
log("-" * 80)

support_records = []
support_summary = []

population_tasks = [
    ("primary", "classification"),
    ("primary", "defect"),
    ("alternative_defect", "defect"),
    ("pilot_inclusive", "classification"),
    ("pilot_inclusive", "defect")
]

training_designs = []

for fold in [1, 2, 3]:

    training_designs.append({
        "outer_fold": fold,
        "stage": "outer",
        "role": "train"
    })

    for crossfit_fold in [1, 2, 3]:

        training_designs.append({
            "outer_fold": fold,
            "stage": "crossfit",
            "role": "crossfit_fit",
            "crossfit_fold": crossfit_fold
        })

        for tuning_fold in [1, 2, 3]:

            training_designs.append({
                "outer_fold": fold,
                "stage": "nested_tuning",
                "role": "tuning_fit",
                "crossfit_fold": crossfit_fold,
                "tuning_fold": tuning_fold
            })

    for tuning_fold in [1, 2, 3]:

        training_designs.append({
            "outer_fold": fold,
            "stage": "final_refit_tuning",
            "role": "refit_tuning_fit",
            "tuning_fold": tuning_fold
        })

for design in training_designs:

    for population, task in population_tasks:

        batch = loader.load(
            **design,
            population=population,
            task=task
        )

        profile = training_target_profile(batch)

        for row in profile.to_dict("records"):

            support_records.append({
                **design,
                "population": population,
                "task": task,
                **row
            })

        support_summary.append({
            **design,
            "population": population,
            "task": task,
            "records": batch.size,
            "target_dimensions": len(profile),
            "trainable_targets": int(
                profile["trainable"].sum()
            ),
            "absent_positive_targets": int(
                profile["target_status"]
                .eq("ABSENT_POSITIVE").sum()
            ),
            "absent_negative_targets": int(
                profile["target_status"]
                .eq("ABSENT_NEGATIVE").sum()
            )
        })

support_df = pd.DataFrame(support_records)
summary_df = pd.DataFrame(support_summary)

check(
    "All 48 training designs audited",
    len(training_designs) == 48
)

check(
    "All 240 population/task training profiles audited",
    len(summary_df) == 240
)

check(
    "Target support accounting reconciled",
    (
        support_df["positive_records"]
        + support_df["negative_records"]
        == support_df["training_records"]
    ).all()
)

check(
    "Prevalence remains within probability range",
    support_df["training_prevalence"]
    .between(0, 1).all()
)

check(
    "Constant targets receive deterministic fallback",
    support_df.loc[
        ~support_df["trainable"],
        "fallback_probability"
    ].isin([0.0, 1.0]).all()
)

check(
    "Trainable targets have no fixed fallback",
    support_df.loc[
        support_df["trainable"],
        "fallback_probability"
    ].isna().all()
)

log("\nTraining target support summary:")

log(
    summary_df.groupby(
        ["population", "task"]
    )[
        [
            "absent_positive_targets",
            "absent_negative_targets"
        ]
    ].sum().to_string()
)

# ============================================================
# 4. PRIMARY OUTER DEVELOPMENT TARGET SUPPORT
# ============================================================

log("\n4. PRIMARY OUTER DEVELOPMENT TARGET SUPPORT")
log("-" * 80)

primary_outer = summary_df.loc[
    summary_df["population"].eq("primary")
    & summary_df["stage"].eq("outer")
]

log(
    primary_outer[
        [
            "outer_fold",
            "task",
            "records",
            "target_dimensions",
            "trainable_targets",
            "absent_positive_targets",
            "absent_negative_targets"
        ]
    ].to_string(index=False)
)

# ============================================================
# 5. SYNTHETIC TARGET HANDLING TESTS
# ============================================================

log("\n5. SYNTHETIC TARGET HANDLING TESTS")
log("-" * 80)


class SyntheticBatch:

    def __init__(self, targets, fit_allowed=True):

        self.targets = targets
        self.fit_allowed = fit_allowed

    def require_fit(self):

        if not self.fit_allowed:
            raise PermissionError("Fitting prohibited.")


synthetic = SyntheticBatch(
    pd.DataFrame({
        "all_negative": [0, 0, 0, 0],
        "all_positive": [1, 1, 1, 1],
        "trainable": [0, 1, 0, 1]
    })
)

profile = training_target_profile(synthetic)

check(
    "All-negative target detected",
    profile.iloc[0]["target_status"]
    == "ABSENT_POSITIVE"
)

check(
    "All-positive target detected",
    profile.iloc[1]["target_status"]
    == "ABSENT_NEGATIVE"
)

check(
    "Trainable target detected",
    bool(profile.iloc[2]["trainable"])
)

prevalence = prevalence_probabilities(
    profile,
    2
)

check(
    "Training-only prevalence reconstruction",
    np.allclose(
        prevalence,
        [[0, 1, 0.5], [0, 1, 0.5]]
    )
)

restored = restore_full_probabilities(
    [[0.2], [0.8]],
    profile,
    2
)

check(
    "Full probability dimensions restored",
    restored.shape == (2, 3)
)

check(
    "Absent-positive probability fixed at zero",
    np.all(restored[:, 0] == 0)
)

check(
    "Absent-negative probability fixed at one",
    np.all(restored[:, 1] == 1)
)

check(
    "Trainable probabilities preserved",
    np.allclose(
        restored[:, 2],
        [0.2, 0.8]
    )
)

check(
    "Thresholded predictions correct",
    np.array_equal(
        threshold_probabilities(restored),
        [[0, 1, 0], [0, 1, 1]]
    )
)

check(
    "Exact threshold follows greater-or-equal rule",
    threshold_probabilities(
        [[0.5]]
    )[0, 0] == 1
)

constant_profile = training_target_profile(
    SyntheticBatch(
        pd.DataFrame({
            "negative": [0, 0],
            "positive": [1, 1]
        })
    )
)

check(
    "All-constant target matrix handled",
    np.array_equal(
        restore_full_probabilities(
            np.empty((2, 0)),
            constant_profile,
            2
        ),
        [[0, 1], [0, 1]]
    )
)

check(
    "Invalid probability values rejected",
    rejected(
        lambda: restore_full_probabilities(
            [[-0.2], [1.5]],
            profile,
            2
        ),
        ValueError
    )
)

# ============================================================
# 6. FEATURE TRANSFORMATION VALIDATION
# ============================================================

log("\n6. FEATURE TRANSFORMATION VALIDATION")
log("-" * 80)

feature_profiles = []

for fold in [1, 2, 3]:

    fit = loader.load(
        outer_fold=fold,
        stage="crossfit",
        role="crossfit_fit",
        crossfit_fold=1
    )

    holdout = loader.load(
        outer_fold=fold,
        stage="crossfit",
        role="crossfit_holdout",
        crossfit_fold=1
    )

    for representation in ["tfidf", "linguistic"]:

        transformer = TrainingOnlyTransformer(
            representation
        )

        x_train = transformer.fit_transform(fit)

        if representation == "tfidf":

            state_before = (
                dict(transformer.estimator.vocabulary_),
                transformer.estimator.idf_.copy()
            )

        else:

            state_before = (
                transformer.estimator.mean_.copy(),
                transformer.estimator.scale_.copy()
            )

        x_holdout = transformer.transform(holdout)

        check(
            f"Fold {fold}: {representation} training alignment",
            x_train.shape[0] == fit.size
        )

        check(
            f"Fold {fold}: {representation} holdout alignment",
            x_holdout.shape[0] == holdout.size
        )

        check(
            f"Fold {fold}: {representation} feature alignment",
            x_train.shape[1]
            == x_holdout.shape[1]
            == transformer.feature_count
        )

        if representation == "tfidf":

            unchanged = (
                state_before[0]
                == transformer.estimator.vocabulary_
                and np.array_equal(
                    state_before[1],
                    transformer.estimator.idf_
                )
            )

            finite = (
                np.isfinite(x_train.data).all()
                and np.isfinite(x_holdout.data).all()
            )

            check(
                f"Fold {fold}: TF-IDF vocabulary limit",
                transformer.feature_count <= 20000
            )

        else:

            unchanged = (
                np.array_equal(
                    state_before[0],
                    transformer.estimator.mean_
                )
                and np.array_equal(
                    state_before[1],
                    transformer.estimator.scale_
                )
            )

            finite = (
                np.isfinite(x_train).all()
                and np.isfinite(x_holdout).all()
            )

            check(
                f"Fold {fold}: linguistic dimensions preserved",
                transformer.feature_count == 29
            )

            check(
                f"Fold {fold}: training features centered",
                np.allclose(
                    x_train.mean(axis=0),
                    0.0,
                    atol=1e-8
                )
            )

        check(
            f"Fold {fold}: {representation} fitted state preserved",
            unchanged
        )

        check(
            f"Fold {fold}: {representation} finite features",
            finite
        )

        feature_profiles.append({
            "outer_fold": fold,
            "crossfit_fold": 1,
            "representation": representation,
            "training_records": fit.size,
            "holdout_records": holdout.size,
            "feature_dimensions": transformer.feature_count,
            "training_only_fit": True,
            "holdout_fit_performed": False
        })

        del transformer, x_train, x_holdout
        gc.collect()

log("\nFeature transformation profiles:")

log(
    pd.DataFrame(feature_profiles)
    .to_string(index=False)
)

# ============================================================
# 7. VALIDATION LEAKAGE GUARD TESTS
# ============================================================

log("\n7. VALIDATION LEAKAGE GUARD TESTS")
log("-" * 80)

fit = loader.load(
    outer_fold=1,
    stage="crossfit",
    role="crossfit_fit",
    crossfit_fold=1
)

holdout = loader.load(
    outer_fold=1,
    stage="crossfit",
    role="crossfit_holdout",
    crossfit_fold=1
)

check(
    "Holdout target prevalence fitting denied",
    rejected(
        lambda: training_target_profile(holdout)
    )
)

check(
    "Holdout TF-IDF fitting denied",
    rejected(
        lambda: TrainingOnlyTransformer(
            "tfidf"
        ).fit(holdout)
    )
)

check(
    "Holdout linguistic scaling fitting denied",
    rejected(
        lambda: TrainingOnlyTransformer(
            "linguistic"
        ).fit(holdout)
    )
)

transformer = TrainingOnlyTransformer(
    "tfidf"
).fit(fit)

other_fold = loader.load(
    outer_fold=2,
    stage="crossfit",
    role="crossfit_holdout",
    crossfit_fold=1
)

check(
    "Cross-outer-fold transformation denied",
    rejected(
        lambda: transformer.transform(other_fold)
    )
)

other_crossfit = loader.load(
    outer_fold=1,
    stage="crossfit",
    role="crossfit_holdout",
    crossfit_fold=2
)

check(
    "Cross-crossfit-fold transformation denied",
    rejected(
        lambda: transformer.transform(other_crossfit)
    )
)

check(
    "Accidental transformer refitting denied",
    rejected(
        lambda: transformer.fit(fit),
        RuntimeError
    )
)

nested_validation = loader.load(
    outer_fold=1,
    stage="nested_tuning",
    role="tuning_validation",
    crossfit_fold=1,
    tuning_fold=1
)

check(
    "Nested validation TF-IDF fitting denied",
    rejected(
        lambda: TrainingOnlyTransformer(
            "tfidf"
        ).fit(nested_validation)
    )
)

del transformer
gc.collect()

# ============================================================
# 8. NESTED TRANSFORMATION INTEGRATION
# ============================================================

log("\n8. NESTED TRANSFORMATION INTEGRATION")
log("-" * 80)

nested_fit = loader.load(
    outer_fold=1,
    stage="nested_tuning",
    role="tuning_fit",
    crossfit_fold=1,
    tuning_fold=1
)

nested_validation = loader.load(
    outer_fold=1,
    stage="nested_tuning",
    role="tuning_validation",
    crossfit_fold=1,
    tuning_fold=1
)

nested_transformer = TrainingOnlyTransformer(
    "tfidf"
)

x_fit = nested_transformer.fit_transform(
    nested_fit
)

x_validation = nested_transformer.transform(
    nested_validation
)

check(
    "Nested training and validation features aligned",
    x_fit.shape[1] == x_validation.shape[1]
)

check(
    "Nested transformation uses only nested fit records",
    nested_transformer._fit_ids
    == set(
        nested_fit.metadata["requirementID"]
    )
)

check(
    "Nested transformer cannot access crossfit holdout",
    rejected(
        lambda: nested_transformer.transform(holdout)
    )
)

del nested_transformer, x_fit, x_validation
gc.collect()

# ============================================================
# 9. PREPROCESSING CONFIGURATION
# ============================================================

log("\n9. PREPROCESSING CONFIGURATION")
log("-" * 80)

configuration = {
    "research_name": "DSHC",
    "phase": 4,

    "classification_target_dimensions": 49,
    "defect_target_dimensions": 3,
    "linguistic_feature_dimensions": 29,

    "target_support_policy": {
        "both_classes": "TRAINABLE",
        "all_negative": "FIXED_PROBABILITY_ZERO",
        "all_positive": "FIXED_PROBABILITY_ONE",
        "remove_unsupported_evaluation_targets": False,
        "supervised_loss_for_constant_targets": False
    },

    "tfidf": {
        "ngram_range": [1, 2],
        "min_df": 2,
        "max_features": 20000,
        "sublinear_tf": True,
        "norm": "l2",
        "stop_words": None,
        "lowercase": True,
        "dtype": "float64"
    },

    "linguistic_scaling": {
        "method": "StandardScaler",
        "fit_scope": "CURRENT_TRAINING_PARTITION"
    },

    "classification_threshold": 0.5,
    "defect_threshold": 0.5,

    "threshold_rule": "GREATER_THAN_OR_EQUAL",

    "preprocessing_refit_per_training_partition": True,
    "validation_preprocessing_fit_allowed": False,
    "cross_partition_transform_allowed": False,

    "gold_labels_as_operational_features": False,

    "reserved_calibration_access": False,
    "outer_test_access": False,

    "classifier_training_performed": False,
    "transformer_models_loaded": False
}

save_json(
    WORK /
    "configs/02_training_preprocessing_configuration.json",
    configuration
)

# ============================================================
# 10. FROZEN ARTIFACT PRESERVATION
# ============================================================

log("\n10. FROZEN ARTIFACT PRESERVATION")
log("-" * 80)

for artifact in release["artifacts"]:

    path = FREEZE / artifact["path"]

    assert sha256(path) == artifact["sha256"], path

check(
    "All 422 frozen artifacts remain unchanged",
    len(release["artifacts"]) == 422
)

check(
    "Frozen release manifest unchanged",
    sha256(release_path)
    == initialization["frozen_release_manifest_sha256"]
)

# ============================================================
# 11. SAVE VALIDATION ARTIFACTS
# ============================================================

log("\n11. SAVE VALIDATION ARTIFACTS")
log("-" * 80)

tables = {
    "02_training_target_support.csv":
        support_df,

    "02_training_target_support_summary.csv":
        summary_df,

    "02_feature_transformation_profiles.csv":
        feature_profiles,

    "02_preprocessing_validation_tests.csv":
        TESTS
}

for filename, data in tables.items():

    save_csv(TABLE_DIR / filename, data)

manifest = {
    "research_name": "DSHC",
    "phase": 4,
    "script": "02",

    "created_at": datetime.now().isoformat(),

    "source_dataset_sha256": (
        initialization["source_dataset_sha256"]
    ),

    "frozen_inventory_sha256": (
        release["inventory_sha256"]
    ),

    "frozen_artifacts_verified": 422,

    "training_designs_audited": len(
        training_designs
    ),

    "training_population_task_profiles": len(
        summary_df
    ),

    "target_support_records": len(support_df),

    "feature_transformation_profiles": len(
        feature_profiles
    ),

    "validation_checks": len(TESTS),

    "all_validation_checks_passed": all(
        item["status"] == "PASS"
        for item in TESTS
    ),

    "training_target_policy_implemented": True,
    "prevalence_utility_implemented": True,
    "tfidf_transformation_implemented": True,
    "linguistic_scaling_implemented": True,
    "preprocessing_leakage_guards_validated": True,

    "classification_dimensions": 49,
    "defect_dimensions": 3,
    "linguistic_dimensions": 29,

    "frozen_artifacts_modified": False,

    "preprocessing_transformers_fitted": True,
    "classifier_training_performed": False,
    "defect_model_training_performed": False,
    "model_training_performed": False,
    "actual_oof_predictions_generated": False,

    "reserved_calibration_access_authorized": False,
    "outer_test_execution_authorized": False,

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
    "02_training_preprocessing_manifest.json",
    manifest
)

# ============================================================
# 12. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("02 | FINAL TRAINING PREPROCESSING SUMMARY")
log("=" * 80)

log(f"Training designs audited       : {len(training_designs)}")
log(f"Population/task profiles       : {len(summary_df)}")
log(f"Target support records         : {len(support_df)}")
log(f"Feature transformation profiles: {len(feature_profiles)}")
log(f"Validation checks              : {len(TESTS)}")
log("Failed validation checks       : 0")
log("Frozen artifacts verified      : 422")

log("\nRESEARCH STATUS")

log("Training-only target handling   : IMPLEMENTED")
log("Prevalence probability utility  : IMPLEMENTED")
log("Constant target fallback        : VALIDATED")
log("TF-IDF transformation           : VALIDATED")
log("Linguistic feature scaling      : VALIDATED")
log("Preprocessing leakage guards    : PASS")
log("Reserved calibration access     : BLOCKED")
log("Outer test access               : BLOCKED")
log("Frozen artifacts modified       : NO")
log("Predictive model training       : NO")
log("Actual OOF predictions          : NO")

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED:
    log(str(path.relative_to(ROOT)))

report_path = (
    REPORT_DIR /
    "02_training_only_target_feature_transformations_report.txt"
)

log(str(report_path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("02 | TRAINING PREPROCESSING VALIDATION COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
