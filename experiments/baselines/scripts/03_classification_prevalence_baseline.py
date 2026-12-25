from pathlib import Path
from datetime import datetime

import hashlib
import json
import sys
import py_compile

import numpy as np
import pandas as pd

from sklearn.metrics import f1_score

from dshc_dataset_loader import FrozenDatasetLoader

from dshc_training_preprocessing import (
    training_target_profile,
    prevalence_probabilities,
    threshold_probabilities
)

# ============================================================
# DSHC RESEARCH
# PHASE 4 | BASELINE IMPLEMENTATION
# 03 | B01 CLASSIFICATION PREVALENCE BASELINE
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

WORK = ROOT / "experiments/baselines"
OUT = WORK / "outputs"

SCRIPT_DIR = WORK / "scripts"
TABLE_DIR = OUT / "tables"
REPORT_DIR = OUT / "reports"
VALIDATED_DIR = OUT / "validated"
PREDICTION_DIR = OUT / "predictions"
METRIC_DIR = OUT / "metrics"

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

REPORT = []
TESTS = []
SAVED = []

THRESHOLD = 0.5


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


log("=" * 80)
log("DSHC RESEARCH")
log("PHASE 4 | BASELINE IMPLEMENTATION")
log("03 | B01 CLASSIFICATION PREVALENCE BASELINE")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

log("\n1. INHERITED ARTIFACT VERIFICATION")
log("-" * 80)

manifest_files = [
    "00_baseline_workspace_initialization_manifest.json",
    "01_frozen_dataset_loader_manifest.json",
    "02_training_preprocessing_manifest.json"
]

manifests = [
    read_json(VALIDATED_DIR / filename)
    for filename in manifest_files
]

verified = set()

for manifest in manifests:

    check(
        f"Script {manifest['script']} validation passed",
        manifest["all_validation_checks_passed"]
    )

    for artifact in manifest["exported_artifacts"]:

        path = ROOT / artifact["path"]

        assert sha256(path) == artifact["sha256"], path

        verified.add(artifact["path"])

release_path = FREEZE / "DSHC_v1_release_manifest.json"

release = read_json(release_path)

check(
    "Frozen release manifest unchanged",
    sha256(release_path)
    == manifests[0]["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:

    path = FREEZE / artifact["path"]

    assert sha256(path) == artifact["sha256"], path

log(f"Verified inherited artifacts: {len(verified)}")
log(f"Verified frozen artifacts: {len(release['artifacts'])}")

loader = FrozenDatasetLoader()

PARENT_COLUMNS = loader.taxonomy["parent_target_columns"]
CHILD_COLUMNS = loader.taxonomy["child_target_columns"]

TARGET_COLUMNS = PARENT_COLUMNS + CHILD_COLUMNS

INCIDENCE = np.asarray(
    loader.taxonomy["incidence_matrix"],
    dtype=int
)

# ============================================================
# 2. CREATE REUSABLE B01 BASELINE
# ============================================================

log("\n2. CREATE REUSABLE B01 BASELINE")
log("-" * 80)

module_path = SCRIPT_DIR / "dshc_prevalence_baseline.py"

module_code = r'''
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
'''

module_path.write_text(
    module_code.strip() + "\n",
    encoding="utf-8"
)

py_compile.compile(str(module_path), doraise=True)

SAVED.append(module_path)

from dshc_prevalence_baseline import (
    ClassificationPrevalenceBaseline
)

log(f"Created: {module_path.name}")

# ============================================================
# 3. DEVELOPMENT-ONLY METRIC UTILITIES
# ============================================================

log("\n3. DEVELOPMENT METRIC UTILITIES")
log("-" * 80)


def evaluate(y, probabilities):

    predicted = threshold_probabilities(
        probabilities,
        THRESHOLD
    )

    gp = y[:, :9]
    gc = y[:, 9:]

    pp = predicted[:, :9]
    pc = predicted[:, 9:]

    closed_pp = np.maximum(
        pp,
        (pc @ INCIDENCE.T > 0).astype(int)
    )

    hierarchical_gold = np.concatenate(
        [gp, gc], axis=1
    )

    hierarchical_pred = np.concatenate(
        [closed_pp, pc], axis=1
    )

    return {
        "records": len(y),

        "parent_micro_f1": float(
            f1_score(
                gp, pp,
                average="micro",
                zero_division=0
            )
        ),

        "parent_macro_f1": float(
            f1_score(
                gp, pp,
                average="macro",
                zero_division=0
            )
        ),

        "child_micro_f1": float(
            f1_score(
                gc, pc,
                average="micro",
                zero_division=0
            )
        ),

        "child_macro_f1": float(
            f1_score(
                gc, pc,
                average="macro",
                zero_division=0
            )
        ),

        "hierarchical_micro_f1": float(
            f1_score(
                hierarchical_gold,
                hierarchical_pred,
                average="micro",
                zero_division=0
            )
        ),

        "child_exact_set_accuracy": float(
            np.all(gc == pc, axis=1).mean()
        ),

        "child_exact_set_error_rate": float(
            np.any(gc != pc, axis=1).mean()
        ),

        "child_hamming_loss": float(
            np.mean(gc != pc)
        ),

        "child_brier_score": float(
            np.mean(
                (gc - probabilities[:, 9:]) ** 2
            )
        ),

        "mean_predicted_child_cardinality": float(
            pc.sum(axis=1).mean()
        ),

        "empty_child_predictions": int(
            (pc.sum(axis=1) == 0).sum()
        ),

        "empty_child_prediction_rate": float(
            (pc.sum(axis=1) == 0).mean()
        ),

        "raw_hierarchy_violation_records": int(
            np.any(
                (pc @ INCIDENCE.T > 0) & (pp == 0),
                axis=1
            ).sum()
        )
    }


# ============================================================
# 4. GENERATE DEVELOPMENT OOF PREDICTIONS
# ============================================================

log("\n4. GENERATE DEVELOPMENT OOF PREDICTIONS")
log("-" * 80)

predictions = []
gold_records = []
support_records = []
metric_records = []

for outer_fold in [1, 2, 3]:

    fold_gold = []
    fold_probabilities = []

    for crossfit_fold in [1, 2, 3]:

        fit = loader.load(
            outer_fold=outer_fold,
            stage="crossfit",
            role="crossfit_fit",
            crossfit_fold=crossfit_fold
        )

        holdout = loader.load(
            outer_fold=outer_fold,
            stage="crossfit",
            role="crossfit_holdout",
            crossfit_fold=crossfit_fold
        )

        model = ClassificationPrevalenceBaseline(
            threshold=THRESHOLD
        )

        model.fit(fit)

        probabilities = model.predict_proba(holdout)

        predicted = model.predict(holdout)

        y = holdout.targets.to_numpy(dtype=int)

        expected_prevalence = (
            fit.targets.to_numpy(dtype=int).mean(axis=0)
        )

        prefix = f"Outer {outer_fold}, crossfit {crossfit_fold}"

        check(
            f"{prefix}: probability dimensions",
            probabilities.shape == (holdout.size, 49)
        )

        check(
            f"{prefix}: training prevalence reconciled",
            np.allclose(
                probabilities,
                np.tile(
                    expected_prevalence,
                    (holdout.size, 1)
                )
            )
        )

        check(
            f"{prefix}: probabilities valid",
            np.isfinite(probabilities).all()
            and np.all(probabilities >= 0)
            and np.all(probabilities <= 1)
        )

        trainable = model.profile[
            "trainable"
        ].to_numpy(dtype=int)

        check(
            f"{prefix}: constant target fallback",
            np.allclose(
                probabilities[:, trainable == 0],
                expected_prevalence[trainable == 0]
            )
        )

        context = {
            "model_id": "B01",
            "population": "primary",
            "outer_fold": outer_fold,
            "crossfit_fold": crossfit_fold
        }

        for record in model.profile.to_dict("records"):

            support_records.append({
                **context,
                **record
            })

        for index, metadata in enumerate(
            holdout.metadata.to_dict("records")
        ):

            row = {
                **context,
                **metadata
            }

            gold = {
                **context,
                **metadata
            }

            for j, target in enumerate(TARGET_COLUMNS):

                row[f"prob__{target}"] = float(
                    probabilities[index, j]
                )

                row[f"pred__{target}"] = int(
                    predicted[index, j]
                )

                row[f"trainable__{target}"] = int(
                    trainable[j]
                )

                row[f"prevalence__{target}"] = float(
                    expected_prevalence[j]
                )

                gold[target] = int(y[index, j])

            predictions.append(row)
            gold_records.append(gold)

        metrics = evaluate(y, probabilities)

        metric_records.append({
            **context,
            "evaluation_scope": "crossfit_holdout",
            "training_records": fit.size,
            **metrics
        })

        fold_gold.append(y)
        fold_probabilities.append(probabilities)

        log(
            f"{prefix} | "
            f"Fit={fit.size} | "
            f"Holdout={holdout.size} | "
            f"Child micro-F1={metrics['child_micro_f1']:.4f} | "
            f"Empty child rate="
            f"{metrics['empty_child_prediction_rate']:.4f}"
        )

    fold_metrics = evaluate(
        np.concatenate(fold_gold, axis=0),
        np.concatenate(fold_probabilities, axis=0)
    )

    metric_records.append({
        "model_id": "B01",
        "population": "primary",
        "outer_fold": outer_fold,
        "crossfit_fold": None,
        "evaluation_scope": "outer_development_oof",
        "training_records": None,
        **fold_metrics
    })

prediction_df = pd.DataFrame(predictions)
gold_df = pd.DataFrame(gold_records)
metric_df = pd.DataFrame(metric_records)

# ============================================================
# 5. OOF PREDICTION INTEGRITY
# ============================================================

log("\n5. OOF PREDICTION INTEGRITY")
log("-" * 80)

expected = pd.read_csv(
    FREEZE /
    "dataset/preparation/outputs/splits/"
    "06_primary_oof_prediction_slots.csv",
    dtype=str,
    keep_default_na=False
)

key_columns = [
    "outer_fold",
    "crossfit_fold",
    "requirementID"
]

check(
    "Expected OOF prediction count",
    len(prediction_df) == 2573
)

check(
    "Unique OOF predictions within outer folds",
    not prediction_df.duplicated(
        ["outer_fold", "requirementID"]
    ).any()
)

check(
    "OOF predictions match frozen slots",
    set(
        map(
            tuple,
            prediction_df[key_columns]
            .astype(str).to_numpy()
        )
    )
    == set(
        map(
            tuple,
            expected[key_columns].to_numpy()
        )
    )
)

check(
    "Gold targets and predictions aligned",
    prediction_df[key_columns].equals(
        gold_df[key_columns]
    )
)

check(
    "Gold target columns excluded from prediction file",
    not set(TARGET_COLUMNS).intersection(
        prediction_df.columns
    )
)

check(
    "All prediction dimensions preserved",
    len([
        column
        for column in prediction_df.columns
        if column.startswith("prob__")
    ]) == 49
)

# ============================================================
# 6. ACCESS AND LEAKAGE GUARD TESTS
# ============================================================

log("\n6. ACCESS AND LEAKAGE GUARD TESTS")
log("-" * 80)


def rejected(function, exception):

    try:
        function()
    except exception:
        return True

    return False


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
    "Holdout prevalence fitting denied",
    rejected(
        lambda: ClassificationPrevalenceBaseline()
        .fit(holdout),
        PermissionError
    )
)

model = ClassificationPrevalenceBaseline().fit(fit)

check(
    "Accidental refitting denied",
    rejected(
        lambda: model.fit(fit),
        RuntimeError
    )
)

other_fold = loader.load(
    outer_fold=2,
    stage="crossfit",
    role="crossfit_holdout",
    crossfit_fold=1
)

check(
    "Cross-fold prediction denied",
    rejected(
        lambda: model.predict_proba(other_fold),
        PermissionError
    )
)

check(
    "Outer test access denied",
    rejected(
        lambda: loader.load(
            outer_fold=1,
            stage="outer",
            role="test"
        ),
        PermissionError
    )
)

check(
    "Reserved calibration access denied",
    rejected(
        lambda: loader.load(
            outer_fold=1,
            stage="outer",
            role="calibration"
        ),
        PermissionError
    )
)

# Verify predictions do not depend on holdout text
# or holdout target values.

from dataclasses import replace

altered_holdout = replace(
    holdout,
    text=pd.Series(
        ["synthetic placeholder"] * holdout.size
    ),
    targets=1 - holdout.targets
)

check(
    "Predictions independent of holdout text and targets",
    np.array_equal(
        model.predict_proba(holdout),
        model.predict_proba(altered_holdout)
    )
)

# ============================================================
# 7. DEVELOPMENT RESULTS
# ============================================================

log("\n7. DEVELOPMENT RESULTS")
log("-" * 80)

fold_results = metric_df.loc[
    metric_df["evaluation_scope"].eq(
        "outer_development_oof"
    )
]

display_columns = [
    "outer_fold",
    "records",
    "parent_micro_f1",
    "child_micro_f1",
    "child_macro_f1",
    "hierarchical_micro_f1",
    "child_exact_set_error_rate",
    "empty_child_prediction_rate",
    "child_brier_score"
]

log(
    fold_results[display_columns]
    .round(4)
    .to_string(index=False)
)

log(
    "\nThese are development OOF results, "
    "not independent outer test results."
)

log(
    "The same requirement can appear in development "
    "OOF predictions under different outer folds."
)

# ============================================================
# 8. REPRODUCIBLE BASELINE CONFIGURATION
# ============================================================

configuration = {
    "model_id": "B01",
    "name": "Classification prevalence baseline",
    "population": "primary",
    "threshold": THRESHOLD,
    "probability_estimator": "Training label prevalence",
    "text_features_used": False,
    "gold_holdout_values_used_for_prediction": False,
    "hyperparameter_search": False,
    "classification_dimensions": 49,
    "constant_target_policy": "Training prevalence",
    "empty_child_predictions_retained": True,
    "outer_test_access": False,
    "calibration_access": False,
    "evaluation_scope": "Development OOF only"
}

save_json(
    WORK / "configs/03_B01_prevalence_configuration.json",
    configuration
)

# ============================================================
# 9. FROZEN DATASET PRESERVATION
# ============================================================

log("\n8. FROZEN DATASET PRESERVATION")
log("-" * 80)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check(
    "All 422 frozen artifacts preserved",
    len(release["artifacts"]) == 422
)

check(
    "Frozen release manifest preserved",
    sha256(release_path)
    == manifests[0]["frozen_release_manifest_sha256"]
)

# ============================================================
# 10. SAVE BASELINE ARTIFACTS
# ============================================================

save_csv(
    PREDICTION_DIR /
    "03_B01_primary_development_oof_predictions.csv",
    prediction_df
)

save_csv(
    METRIC_DIR /
    "03_B01_primary_development_oof_gold.csv",
    gold_df
)

save_csv(
    METRIC_DIR /
    "03_B01_primary_development_metrics.csv",
    metric_df
)

save_csv(
    TABLE_DIR /
    "03_B01_training_label_prevalence.csv",
    support_records
)

save_csv(
    TABLE_DIR /
    "03_B01_validation_tests.csv",
    TESTS
)

manifest = {
    "research_name": "DSHC",
    "phase": 4,
    "script": "03",
    "model_id": "B01",

    "created_at": datetime.now().isoformat(),

    "source_dataset_sha256": (
        manifests[0]["source_dataset_sha256"]
    ),

    "frozen_inventory_sha256": (
        release["inventory_sha256"]
    ),

    "frozen_artifacts_verified": 422,

    "verified_inherited_artifacts": len(verified),

    "baseline_implemented": True,

    "development_prevalence_estimators_fitted": 9,

    "classification_dimensions": 49,

    "development_oof_predictions": len(prediction_df),

    "development_metric_records": len(metric_df),

    "actual_oof_predictions_generated": True,

    "validation_checks": len(TESTS),

    "all_validation_checks_passed": all(
        row["status"] == "PASS"
        for row in TESTS
    ),

    "text_based_model_training_performed": False,

    "transformer_training_performed": False,

    "outer_test_execution_authorized": False,

    "outer_test_predictions_generated": False,

    "calibration_predictions_generated": False,

    "empirical_hypotheses_tested": False,

    "frozen_artifacts_modified": False,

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
    "03_B01_prevalence_baseline_manifest.json",
    manifest
)

# ============================================================
# 11. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("03 | FINAL B01 PREVALENCE BASELINE SUMMARY")
log("=" * 80)

log("Baseline model                 : B01")
log("Development estimators fitted : 9")
log(f"OOF predictions generated     : {len(prediction_df)}")
log("Classification dimensions     : 49")
log(f"Metric records                : {len(metric_df)}")
log(f"Validation checks             : {len(TESTS)}")
log("Failed validation checks      : 0")
log("Frozen artifacts verified     : 422")

log("\nRESEARCH STATUS")

log("B01 implementation             : COMPLETED")
log("Development OOF predictions    : GENERATED")
log("Development evaluation         : COMPLETED")
log("Prevalence estimator fitting   : COMPLETED")
log("Text-based classifier training : NO")
log("Transformer training           : NO")
log("Reserved calibration access    : BLOCKED")
log("Outer test access              : BLOCKED")
log("Frozen artifacts modified      : NO")
log("Research hypotheses tested     : NO")

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED:
    log(str(path.relative_to(ROOT)))

report_path = (
    REPORT_DIR /
    "03_classification_prevalence_baseline_report.txt"
)

log(str(report_path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("03 | B01 PREVALENCE BASELINE COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
