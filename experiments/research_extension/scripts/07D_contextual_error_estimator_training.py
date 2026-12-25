from pathlib import Path
from datetime import datetime, timezone

import hashlib
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
import joblib

from sklearn.exceptions import ConvergenceWarning

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path.cwd()

WORK = ROOT / "experiments/research_extension"

ERROR = ROOT / "experiments/error_prediction"

ROBUST = ROOT / "experiments/robustness"

V = WORK / "outputs/validated"

TABLES = WORK / "outputs/tables"

MODELS = (
    WORK / "models/contextual_error_estimators"
)

CONFIGURATIONS = [
    "X06_U05",
    "X06_B05",
    "X06_UT",
    "X06_BT"
]

FOLDS = [1, 2, 3]

ESTIMATORS = ["E03", "E04"]

EXPECTED_TRAIN = {
    1: 860,
    2: 934,
    3: 779
}

OUTCOME = "child_exact_set_error"

DEFECT = (
    "predicted_non_conformance_probability"
)

CHECKS = []

SOURCES = {}

SAVED = []

START = time.perf_counter()

FIT_COUNT = 0


# ============================================================
# 2. CHECKSUM ANCHORS
# ============================================================

ANCHORS = {

    V / "07C_contextual_feature_matrix_lock.json":

        "53c4dd41f0e1807562bfb7fdc26a824"
        "74de0efe17149ed87f0ec92f6ff06dd79",

    V / "07C_contextual_operational_features_manifest.json":

        "c3acfca1a929a27d36448ce139e2ac13"
        "5b1a65a59e40d1e0b8f577f7b86c2e80",

    V / "07B_contextual_development_crossfitting_manifest.json":

        "cf5875f01e36163e9498de48a3101fe"
        "9f30146f219e6909e080c0a2fd0b9d3b9",

    V / "07A_traditional_downstream_manifest.json":

        "07cf8ad2850cf93109aefbaf22143b18"
        "45c0387dcf5032b921e50b3f330605c9",

    ROBUST / "outputs/validated/"
    "07A_robustness_error_estimator_manifest.json":

        "d163a311296950797e1cfc201bf9c5856"
        "1996718a12ee7e52ee23b32e20e6a0b"
}

EXPECTED_UTILITY = (
    "aae193a91d3b2dcaa3be79b2a9865fec"
    "758e57af7a288d76139cb9b2dc70fd4d"
)


# ============================================================
# 3. VALIDATION UTILITIES
# ============================================================

def check(name, condition):

    CHECKS.append({

        "check": name,

        "passed": bool(condition)
    })

    if not condition:
        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for chunk in iter(

            lambda: handle.read(1024 * 1024),

            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def relative(path):

    path = Path(path).resolve()

    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def register(path):

    path = Path(path).resolve()

    check(
        f"Source exists: {relative(path)}",

        path.is_file()
    )

    SOURCES[relative(path)] = sha256(path)

    return path


def read_json(path):

    return json.loads(

        Path(path).read_text()
    )


def read_csv(path):

    return pd.read_csv(

        path,

        dtype={

            "requirementID": str,

            "projectID": str,

            "leakage_group": str
        },

        keep_default_na=False
    )


def inventory_from(document):

    inventory = {}

    def add(path, digest):

        path = Path(path).resolve()

        if path in inventory:

            check(
                f"Consistent inventory: {path.name}",

                inventory[path] == digest
            )

        inventory[path] = digest

    def walk(value):

        if isinstance(value, dict):

            if (
                isinstance(value.get("path"), str)

                and isinstance(value.get("sha256"), str)
            ):

                add(

                    value["path"],

                    value["sha256"]
                )

            for key, item in value.items():

                if (
                    isinstance(item, str)

                    and len(item) == 64

                    and key.startswith(
                        ("experiments/", "dataset/", "/")
                    )
                ):

                    add(key, item)

                elif isinstance(item, (dict, list)):

                    walk(item)

        elif isinstance(value, list):

            for item in value:
                walk(item)

    walk(document)

    return inventory


def verified_source(path, inventories):

    path = Path(path).resolve()

    expected = {

        inventory[path]

        for inventory in inventories

        if path in inventory
    }

    check(
        f"Unique registered checksum: {relative(path)}",

        len(expected) == 1
    )

    register(path)

    check(
        f"Source integrity: {relative(path)}",

        SOURCES[relative(path)] == next(iter(expected))
    )

    return path


def save_csv(path, frame):

    frame.to_csv(

        path,

        index=False,

        mode="x"
    )

    SAVED.append(path)


def save_json(path, document):

    with path.open("x") as handle:

        json.dump(

            document,

            handle,

            indent=2
        )

        handle.write("\n")

    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("07D | MATCHED CONTEXTUAL ERROR ESTIMATOR TRAINING")
print("=" * 72)


# ============================================================
# 4. OUTPUT PROTECTION
# ============================================================

for directory in [V, TABLES, MODELS]:

    directory.mkdir(

        parents=True,

        exist_ok=True
    )

    check(
        f"No existing 07D outputs: {directory.name}",

        not any(directory.rglob("07D_*"))
    )


# ============================================================
# 5. VERIFY INHERITED ARTIFACTS
# ============================================================

documents = {}

inventories = {}

for path, expected in ANCHORS.items():

    register(path)

    check(
        f"Original checksum: {path.name}",

        SOURCES[relative(path)] == expected
    )

    document = read_json(path)

    documents[path.name] = document

    inventories[path.name] = inventory_from(
        document
    )

feature_lock = documents[
    "07C_contextual_feature_matrix_lock.json"
]

feature_inventory = inventories[
    "07C_contextual_feature_matrix_lock.json"
]

feature_manifest_inventory = inventories[
    "07C_contextual_operational_features_manifest.json"
]

phase8_inventory = inventories[
    "07A_robustness_error_estimator_manifest.json"
]

check(
    "Development contextual feature matrices locked",

    feature_lock["status"]

    == "CONTEXTUAL_DEVELOPMENT_FEATURES_LOCKED"
)

check(
    "Complete matched feature matrices",

    feature_lock["feature_matrices"] == 24

    and feature_lock["feature_records"] == 20584
)

check(
    "Development OOF classification features",

    feature_lock["classification_score_source"]

    == "DEVELOPMENT_OOF"
)

check(
    "Development OOF defect features",

    feature_lock["defect_score_source"]

    == "DEVELOPMENT_OOF"
)

check(
    "No gold operational features",

    feature_lock["classification_gold_used_as_feature"]

    is False

    and feature_lock["defect_gold_used_as_feature"]

    is False
)

print("\nContextual feature lock integrity: PASS")


# ============================================================
# 6. ORIGINAL ERROR ESTIMATOR IMPLEMENTATION
# ============================================================

utility_path = register(

    ERROR / "scripts/dshc_error_estimator.py"
)

check(
    "Original error estimator source checksum",

    sha256(utility_path) == EXPECTED_UTILITY
)

sys.path.insert(

    0,

    str(ERROR / "scripts")
)

from dshc_error_estimator import ErrorEstimator

print("Original ErrorEstimator implementation: VERIFIED")


# ============================================================
# 7. LOCKED FEATURE REGISTER AND SCHEMAS
# ============================================================

registry = read_csv(

    verified_source(

        TABLES / "07C_contextual_feature_register.csv",

        [
            feature_inventory,

            feature_manifest_inventory
        ]
    )
)

schema = read_json(

    verified_source(

        V / "07C_contextual_feature_schemas.json",

        [
            feature_inventory,

            feature_manifest_inventory
        ]
    )
)

COLUMNS = {

    estimator: list(schema[estimator])

    for estimator in ESTIMATORS
}

META = list(
    schema["metadata_columns"]
)

check(
    "24 registered feature matrices",

    len(registry) == 24
)

check(
    "Original E03 feature dimensions",

    len(COLUMNS["E03"]) == 155
)

check(
    "Original E04 feature dimensions",

    len(COLUMNS["E04"]) == 156
)

check(
    "Matched feature schemas",

    COLUMNS["E03"] == COLUMNS["E04"][:-1]
)

check(
    "Defect probability appended once",

    COLUMNS["E04"][-1] == DEFECT
)

check(
    "Downstream outcome excluded from features",

    OUTCOME not in COLUMNS["E03"]

    and OUTCOME not in COLUMNS["E04"]
)

print("Matched feature schemas: PASS")


# ============================================================
# 8. RECOVER ORIGINAL ESTIMATOR HYPERPARAMETERS
# ============================================================

original_parameters = {}

for fold in FOLDS:

    for estimator_id in ESTIMATORS:

        path = (

            ROBUST / "models/error_estimators/B02"

            / estimator_id

            / f"07A_{estimator_id}_outer_{fold:02d}.joblib"
        )

        path = verified_source(

            path,

            [phase8_inventory]
        )

        original = joblib.load(path)

        check(
            "Original estimator identity",

            original.estimator_id == estimator_id

            and original.outer_fold == fold

            and original.fitted
        )

        check(
            "Original feature ordering",

            original.feature_columns

            == COLUMNS[estimator_id]
        )

        original_parameters[
            (fold, estimator_id)
        ] = original.model.get_params()

        del original

print("Original estimator hyperparameters: RECOVERED")


# ============================================================
# 9. LOAD MATCHED DEVELOPMENT FEATURE MATRICES
# ============================================================

jobs = {}

for configuration in CONFIGURATIONS:

    for fold in FOLDS:

        for estimator_id in ESTIMATORS:

            row = registry.loc[

                registry["configuration"].eq(
                    configuration
                )

                & registry["outer_fold"].eq(fold)

                & registry["estimator"].eq(
                    estimator_id
                )
            ]

            check(
                "Unique registered training job",

                len(row) == 1
            )

            row = row.iloc[0]

            path = verified_source(

                row["feature_path"],

                [
                    feature_inventory,

                    feature_manifest_inventory
                ]
            )

            check(
                "Feature register checksum",

                sha256(path) == row["feature_sha256"]
            )

            frame = read_csv(path)

            check(
                "Expected outer-development records",

                len(frame) == EXPECTED_TRAIN[fold]
            )

            check(
                "Correct contextual configuration",

                frame["configuration"].eq(
                    configuration
                ).all()
            )

            check(
                "Correct outer fold",

                frame["outer_fold"].eq(fold).all()
            )

            check(
                "Development OOF training scope",

                frame["role"].eq(
                    "development_oof"
                ).all()
            )

            check(
                "All three crossfit partitions present",

                set(frame["crossfit_fold"]) == {1, 2, 3}
            )

            check(
                "One development prediction per requirement",

                frame["requirementID"].is_unique
            )

            x = frame[
                COLUMNS[estimator_id]
            ].astype(float)

            y = frame[OUTCOME].to_numpy(
                dtype=int
            )

            check(
                "Exact canonical feature ordering",

                list(x.columns)
                == COLUMNS[estimator_id]
            )

            check(
                "Finite operational features",

                np.isfinite(x.to_numpy()).all()
            )

            check(
                "Both downstream outcome classes available",

                set(np.unique(y)) == {0, 1}
            )

            check(
                "Locked error count reproduced",

                int(y.sum()) == int(row["error_records"])
            )

            jobs[

                (configuration, fold, estimator_id)

            ] = {

                "metadata": frame[META].copy(),

                "features": x,

                "outcome": y
            }

        first = jobs[
            (configuration, fold, "E03")
        ]

        second = jobs[
            (configuration, fold, "E04")
        ]

        check(
            "Matched E03/E04 training identities",

            first["metadata"].equals(
                second["metadata"]
            )
        )

        check(
            "Matched E03/E04 outcomes",

            np.array_equal(

                first["outcome"],

                second["outcome"]
            )
        )

        check(
            "Matched conventional training features",

            first["features"].equals(

                second["features"][
                    COLUMNS["E03"]
                ]
            )
        )

check(
    "Exactly 24 approved training jobs",

    len(jobs) == 24
)

print("\nPREFLIGHT PASSED")
print("Contextual error estimator fits:", len(jobs))


# ============================================================
# 10. TRAIN ORIGINAL MATCHED ESTIMATOR IMPLEMENTATION
# ============================================================

fitted = {}

profiles = []

coefficients = []

diagnostics = []

for configuration in CONFIGURATIONS:

    for fold in FOLDS:

        for estimator_id in ESTIMATORS:

            identity = (

                configuration,

                fold,

                estimator_id
            )

            job = jobs[identity]

            x = job["features"]

            y = job["outcome"]

            estimator = ErrorEstimator(

                estimator_id=estimator_id,

                feature_columns=COLUMNS[estimator_id],

                outer_fold=fold
            )

            check(
                "Model fit budget available",

                FIT_COUNT < 24
            )

            FIT_COUNT += 1

            fit_start = time.perf_counter()

            with warnings.catch_warnings(

                record=True

            ) as captured:

                warnings.simplefilter(
                    "always"
                )

                estimator.fit(

                    x,

                    y,

                    role="development_oof",

                    outer_fold=fold
                )

            fit_seconds = (

                time.perf_counter() - fit_start
            )

            convergence_warnings = sum(

                issubclass(

                    warning.category,

                    ConvergenceWarning
                )

                for warning in captured
            )

            check(
                "Contextual error estimator fitted",

                estimator.fitted
            )

            check(
                "Exact original estimator hyperparameters",

                estimator.model.get_params()

                == original_parameters[
                    (fold, estimator_id)
                ]
            )

            check(
                "Binary downstream class ordering",

                list(estimator.model.classes_) == [0, 1]
            )

            check(
                "No convergence warnings",

                convergence_warnings == 0
            )

            check(
                "Finite fitted coefficients",

                np.isfinite(

                    estimator.model.coef_

                ).all()
            )

            p = estimator.predict_proba(

                x,

                role="development_fit_diagnostic",

                outer_fold=fold
            )

            check(
                "Valid diagnostic scores",

                p.shape == (len(y),)

                and np.isfinite(p).all()

                and ((p >= 0) & (p <= 1)).all()
            )

            profile = {

                "configuration": configuration,

                "outer_fold": fold,

                "estimator": estimator_id,

                "records": len(y),

                "error_records": int(y.sum()),

                "correct_records": int((y == 0).sum()),

                "training_error_prevalence": float(y.mean()),

                "features": x.shape[1],

                "constant_features": int(

                    (estimator.scaler.var_ == 0).sum()
                ),

                "iterations": int(

                    estimator.model.n_iter_[0]
                ),

                "fit_seconds": fit_seconds,

                "convergence_warnings": convergence_warnings,

                "fit_diagnostic_average_precision": float(

                    average_precision_score(y, p)
                ),

                "fit_diagnostic_auroc": float(

                    roc_auc_score(y, p)
                ),

                "fit_diagnostic_brier": float(

                    brier_score_loss(y, p)
                ),

                "fit_diagnostic_log_loss": float(

                    log_loss(y, p, labels=[0, 1])
                ),

                "independent_evaluation": False,

                "score_role": "IN_SAMPLE_TRAINING_DIAGNOSTIC_ONLY"
            }

            profiles.append(profile)

            for j, feature in enumerate(

                estimator.feature_columns
            ):

                coefficients.append({

                    "configuration": configuration,

                    "outer_fold": fold,

                    "estimator": estimator_id,

                    "feature": feature,

                    "standardized_coefficient": float(

                        estimator.model.coef_[0, j]
                    )
                })

            frame = job["metadata"].copy()

            frame["estimator"] = estimator_id

            frame[OUTCOME] = y

            frame["error_probability"] = p

            frame["score_role"] = (

                "IN_SAMPLE_TRAINING_DIAGNOSTIC_ONLY"
            )

            frame["independent_evaluation"] = False

            frame["operational_policy_eligible"] = False

            diagnostics.append(frame)

            fitted[identity] = {

                "model": estimator,

                "diagnostic_probability": p
            }

            print(

                f"{configuration} / Fold {fold} / "

                f"{estimator_id} | "

                f"Records={len(y)} | "

                f"Features={x.shape[1]} | "

                f"Fit={fit_seconds:.3f}s | PASS"
            )


# ============================================================
# 11. MATCHED ESTIMATOR VALIDATION
# ============================================================

matched_profiles = []

for configuration in CONFIGURATIONS:

    for fold in FOLDS:

        e03 = fitted[

            (configuration, fold, "E03")

        ]["model"]

        e04 = fitted[

            (configuration, fold, "E04")

        ]["model"]

        for attribute in [

            "mean_",

            "scale_",

            "var_"
        ]:

            check(
                f"Matched feature scaling: {attribute}",

                np.allclose(

                    getattr(e03.scaler, attribute),

                    getattr(e04.scaler, attribute)[:-1],

                    atol=1e-12,

                    rtol=0
                )
            )

        p03 = fitted[

            (configuration, fold, "E03")

        ]["diagnostic_probability"]

        p04 = fitted[

            (configuration, fold, "E04")

        ]["diagnostic_probability"]

        matched_profiles.append({

            "configuration": configuration,

            "outer_fold": fold,

            "records": len(p03),

            "shared_feature_scaling_identical": True,

            "defect_standardized_coefficient": float(

                e04.model.coef_[0, -1]
            ),

            "mean_absolute_score_change": float(

                np.abs(p04 - p03).mean()
            ),

            "independent_evaluation": False
        })

check(
    "24 contextual estimators fitted",

    FIT_COUNT == 24

    and len(fitted) == 24
)

check(
    "12 matched estimator comparisons",

    len(matched_profiles) == 12
)

print("\nAll matched contextual estimators validated.")


# ============================================================
# 12. SERIALIZE ORIGINAL ESTIMATOR INTERFACE
# ============================================================

model_register = []

for identity, item in fitted.items():

    configuration, fold, estimator_id = identity

    estimator = item["model"]

    directory = (

        MODELS

        / configuration

        / estimator_id
    )

    directory.mkdir(

        parents=True,

        exist_ok=True
    )

    path = directory / (

        f"07D_{estimator_id}_outer_{fold:02d}.joblib"
    )

    with path.open("xb") as handle:

        joblib.dump(

            estimator,

            handle,

            compress=3
        )

    SAVED.append(path)

    restored = joblib.load(path)

    reproduced = restored.predict_proba(

        jobs[identity]["features"],

        role="development_fit_diagnostic",

        outer_fold=fold
    )

    difference = float(

        np.max(

            np.abs(

                reproduced

                - item["diagnostic_probability"]
            )
        )
    )

    check(
        "Serialized estimator score reproduction",

        difference <= 1e-12
    )

    model_register.append({

        "configuration": configuration,

        "outer_fold": fold,

        "estimator": estimator_id,

        "features": len(

            estimator.feature_columns
        ),

        "training_records": len(

            jobs[identity]["outcome"]
        ),

        "model_path": relative(path),

        "model_sha256": sha256(path),

        "maximum_reproduction_difference": difference,

        "serialization_reproduced": True
    })

    print(

        f"Serialized | {configuration} / "

        f"Fold {fold} / {estimator_id} | PASS"
    )


# ============================================================
# 13. EXPORT TRAINING DIAGNOSTICS
# ============================================================

profile_frame = pd.DataFrame(profiles)

matched_frame = pd.DataFrame(matched_profiles)

coefficient_frame = pd.DataFrame(coefficients)

diagnostic_frame = pd.concat(

    diagnostics,

    ignore_index=True
)

register_frame = pd.DataFrame(model_register)

check(
    "20,584 development diagnostic scores",

    len(diagnostic_frame) == 20584
)

check(
    "All diagnostics excluded from independent evaluation",

    not diagnostic_frame[
        "independent_evaluation"
    ].any()

    and not diagnostic_frame[
        "operational_policy_eligible"
    ].any()
)

exports = {

    TABLES / "07D_contextual_error_training_profiles.csv":

        profile_frame,

    TABLES / "07D_contextual_matched_estimator_profiles.csv":

        matched_frame,

    TABLES / "07D_contextual_error_estimator_coefficients.csv":

        coefficient_frame,

    TABLES / "07D_contextual_error_model_register.csv":

        register_frame,

    V / "07D_contextual_error_training_diagnostics.csv":

        diagnostic_frame
}

for path, frame in exports.items():

    save_csv(path, frame)

for name, digest in SOURCES.items():

    check(
        f"Inherited source preserved: {name}",

        sha256(Path(name).resolve()) == digest
    )


# ============================================================
# 14. MODEL TRAINING LOCK
# ============================================================

lock_path = (

    V / "07D_contextual_error_estimator_training_lock.json"
)

training_lock = {

    "research_name": "DSHC",

    "phase": 11,

    "script": "07D",

    "status": "CONTEXTUAL_ERROR_ESTIMATORS_LOCKED",

    "analysis_role": "EXPLORATORY",

    "classifier_configurations": CONFIGURATIONS,

    "outer_folds": FOLDS,

    "estimators": ESTIMATORS,

    "model_fits": FIT_COUNT,

    "serialized_models": len(model_register),

    "training_scope": "DEVELOPMENT_OOF_ONLY",

    "features_E03": 155,

    "features_E04": 156,

    "primary_defect_predictor": "D02",

    "matched_feature_scaling": True,

    "original_estimator_hyperparameters_preserved": True,

    "hyperparameter_tuning_performed": False,

    "gold_operational_inputs": False,

    "heldout_predictions_generated": False,

    "independent_evaluation_performed": False,

    "outer_test_used_for_training": False,

    "reserved_calibration_used_for_training": False,

    "score_role": "IN_SAMPLE_TRAINING_DIAGNOSTIC_ONLY",

    "exported_artifacts": [

        {

            "path": relative(path),

            "sha256": sha256(path)
        }

        for path in SAVED
    ]
}

save_json(

    lock_path,

    training_lock
)

save_csv(

    V / "07D_contextual_error_training_validation_checks.csv",

    pd.DataFrame(CHECKS)
)

manifest_path = (

    V / "07D_contextual_error_estimator_training_manifest.json"
)

manifest = {

    "research_name": "DSHC",

    "phase": 11,

    "script": "07D",

    "created_at": datetime.now(

        timezone.utc

    ).isoformat(),

    "analysis_role": "EXPLORATORY",

    "development_slots": 2573,

    "classifier_configurations": 4,

    "model_fits": FIT_COUNT,

    "serialized_models": len(model_register),

    "matched_estimator_pairs": len(matched_profiles),

    "diagnostic_scores": len(diagnostic_frame),

    "training_lock_sha256": sha256(lock_path),

    "maximum_serialization_difference": max(

        row["maximum_reproduction_difference"]

        for row in model_register
    ),

    "hyperparameter_tuning_performed": False,

    "matched_feature_scaling_validated": True,

    "heldout_predictions_generated": False,

    "independent_evaluation_performed": False,

    "primary_classifier_changed": False,

    "primary_hypotheses_revised": False,

    "original_phase10_preserved": True,

    "frozen_artifacts_modified": False,

    "validation_checks": len(CHECKS),

    "failed_validation_checks": 0,

    "execution_seconds": time.perf_counter() - START,

    "source_artifacts": SOURCES,

    "exported_artifacts": [

        {

            "path": relative(path),

            "sha256": sha256(path)
        }

        for path in SAVED
    ]
}

save_json(

    manifest_path,

    manifest
)


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("07D | FINAL CONTEXTUAL ERROR TRAINING SUMMARY")
print("=" * 72)

print("Classifier configurations       : 4")
print("Development slots               : 2573")
print(f"Error estimator fits            : {FIT_COUNT}")
print(f"Serialized error estimators     : {len(model_register)}")
print(f"Matched estimator pairs         : {len(matched_profiles)}")
print(f"Training diagnostic scores      : {len(diagnostic_frame)}")
print(f"Coefficient profiles            : {len(coefficient_frame)}")

print(

    "Maximum serialization difference: "

    f"{manifest['maximum_serialization_difference']:.3e}"
)

print(f"Validation checks               : {len(CHECKS)}")
print("Failed validation checks        : 0")

print("\nCONTEXTUAL ERROR TRAINING PROFILES")

print(

    profile_frame[[

        "configuration",

        "outer_fold",

        "estimator",

        "records",

        "error_records",

        "features",

        "fit_diagnostic_average_precision",

        "fit_diagnostic_auroc",

        "fit_diagnostic_brier"

    ]].to_string(index=False)
)

print("\nMATCHED DEFECT COEFFICIENT PROFILES")

print(

    matched_frame.to_string(index=False)
)

print("\nRESEARCH STATUS")
print("Contextual error training      : COMPLETED")
print("Original estimator configuration: PRESERVED")
print("Matched feature scaling        : VALIDATED")
print("Contextual estimators          : LOCKED")
print("Hyperparameter tuning          : NO")
print("Held-out predictions generated : NO")
print("Independent evaluation         : PENDING")
print("Training diagnostics only      : YES")
print("Original Phase 10 conclusions  : PRESERVED")
print("Research role                  : EXPLORATORY")
print("Frozen artifacts modified      : NO")

print("\nTRAINING LOCK CHECKSUM")

print(
    sha256(lock_path)
)

print("\nMANIFEST CHECKSUM")

print(
    sha256(manifest_path)
)

print("\n" + "=" * 72)
print("07D | CONTEXTUAL ERROR ESTIMATOR TRAINING COMPLETED")
print("=" * 72)
