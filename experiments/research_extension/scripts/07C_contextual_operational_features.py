from pathlib import Path
from datetime import datetime, timezone

import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
import joblib


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path.cwd()

WORK = ROOT / "experiments/research_extension"

BASE = ROOT / "experiments/baselines"

ROBUST = ROOT / "experiments/robustness"

ERROR = ROOT / "experiments/error_prediction"

V = WORK / "outputs/validated"

TABLES = WORK / "outputs/tables"

OOF = (
    WORK / "outputs/predictions/contextual/development_oof"
)

FEATURES = (
    WORK / "outputs/features/contextual/development_oof"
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

IDENTITY = [
    "requirementID",
    "projectID",
    "leakage_group"
]

KEYS = [
    "outer_fold",
    "crossfit_fold",
    *IDENTITY
]

META = [

    *KEYS,

    "configuration",

    "role",

    "classification_threshold",

    "analysis_role"
]

OUTCOME = "child_exact_set_error"

DEFECT_FEATURE = (
    "predicted_non_conformance_probability"
)

CHECKS = []

SOURCES = {}

SAVED = []

START = time.perf_counter()


# ============================================================
# 2. CHECKSUM ANCHORS
# ============================================================

ANCHORS = {

    V / "07B_contextual_oof_prediction_lock.json":

        "352b8372029feea201f778c4cf78327a"
        "8c37571e7f6b35102ec6d192a31fd26a",

    V / "07B_contextual_development_crossfitting_manifest.json":

        "cf5875f01e36163e9498de48a3101fe"
        "9f30146f219e6909e080c0a2fd0b9d3b9",

    V / "07A_traditional_downstream_manifest.json":

        "07cf8ad2850cf93109aefbaf22143b18"
        "45c0387dcf5032b921e50b3f330605c9",

    ROBUST / "outputs/validated/"
    "07A_robustness_error_estimator_manifest.json":

        "d163a311296950797e1cfc201bf9c5856"
        "1996718a12ee7e52ee23b32e20e6a0b",

    ROBUST / "outputs/validated/"
    "06A_threshold_aware_features_manifest.json":

        "8117ff092e55b0e9839b1e0c947cc590"
        "85b215db75561b9c7b71931f2a97c747",

    ROBUST / "outputs/validated/"
    "11_phase8_scientific_closure_manifest.json":

        "3e5a2bae3c0f4e82c31004a58ac5160"
        "7549a5043a830eb249c0ef7920d717466",

    V / "06CA_artifact_reconciliation.json":

        "6fed0cc76ce77b103d2f55bf013b5ae0"
        "cf72a91812fb76790ecceefa9715ca78",

    ROOT / "experiments/independent_evaluation/"
    "outputs/validated/phase10_06_scientific_closure_manifest.json":

        "2968afebc1fc318c4548d101d42b08ccb"
        "3bdffc7a6bae5338d262a3a16699e12"
}

ALTERNATIVE_DEFECT_MANIFEST_HASH = (
    "e399d1d76cf14562117759cb2e410a07"
    "7e97416193e617f8be73c62d11d09cc1"
)


# ============================================================
# 3. UTILITIES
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


def read_csv(path, **kwargs):

    return pd.read_csv(

        path,

        dtype={

            "requirementID": str,

            "projectID": str,

            "leakage_group": str
        },

        keep_default_na=False,

        **kwargs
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
        f"Artifact verified: {relative(path)}",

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
print("07C | CONTEXTUAL OPERATIONAL FEATURE RECONSTRUCTION")
print("=" * 72)


# ============================================================
# 4. OUTPUT PROTECTION
# ============================================================

for directory in [V, TABLES, FEATURES]:

    directory.mkdir(

        parents=True,

        exist_ok=True
    )

    check(
        f"No existing 07C output: {directory.name}",

        not any(directory.rglob("07C_*"))
    )


# ============================================================
# 5. INHERITED ARTIFACT VERIFICATION
# ============================================================

alternative_matches = [

    path

    for path in V.glob("04*manifest.json")

    if sha256(path) == ALTERNATIVE_DEFECT_MANIFEST_HASH
]

check(
    "Original alternative-defect manifest recovered",

    len(alternative_matches) == 1
)

ANCHORS[alternative_matches[0]] = (

    ALTERNATIVE_DEFECT_MANIFEST_HASH
)

documents = {}

inventories = {}

for path, expected in ANCHORS.items():

    register(path)

    check(
        f"Manifest checksum: {path.name}",

        SOURCES[relative(path)] == expected
    )

    document = read_json(path)

    documents[path.name] = document

    inventories[path.name] = inventory_from(
        document
    )

oof_lock = documents[
    "07B_contextual_oof_prediction_lock.json"
]

check(
    "Contextual OOF predictions locked",

    oof_lock["status"]
    == "CONTEXTUAL_DEVELOPMENT_OOF_LOCKED"
)

check(
    "Complete contextual OOF population",

    oof_lock["prediction_records"] == 10292
)

check(
    "Crossfit holdout excluded from own training",

    oof_lock["crossfit_holdout_used_for_own_training"]
    is False
)

oof_inventory = inventories[
    "07B_contextual_oof_prediction_lock.json"
]

crossfit_inventory = inventories[
    "07B_contextual_development_crossfitting_manifest.json"
]

phase8_models = inventories[
    "07A_robustness_error_estimator_manifest.json"
]

all_inventories = list(
    inventories.values()
)

print("\nContextual OOF prediction provenance: PASS")
print("Traditional downstream provenance: PASS")
print("Alternative defect provenance: PASS")


# ============================================================
# 6. VERIFIED FEATURE UTILITIES
# ============================================================

historical_utilities = {

    (
        BASE / "scripts/dshc_operational_features.py"
    ).resolve():

        "64c8197e8f7ece7c2db6944dac588720"
        "f0710dbefffb2237916333bb4a8dd116",

    (
        BASE / "scripts/dshc_canonical_features.py"
    ).resolve():

        "2d3b6af67cafe9540a77534bf2e5f08"
        "f443b40c382c75580b28fd376f496f10d",

    (
        ERROR / "scripts/dshc_error_estimator.py"
    ).resolve():

        "aae193a91d3b2dcaa3be79b2a9865fec"
        "758e57af7a288d76139cb9b2dc70fd4d"
}

for path in historical_utilities:

    verified_source(

        path,

        all_inventories + [historical_utilities]
    )

verified_source(

    BASE / "scripts/dshc_dataset_loader.py",

    [crossfit_inventory]
)

sys.path.insert(

    0,

    str(BASE / "scripts")
)

sys.path.insert(

    0,

    str(ERROR / "scripts")
)

import dshc_operational_features as operational

from dshc_canonical_features import canonicalize

from dshc_dataset_loader import FrozenDatasetLoader

from dshc_error_estimator import ErrorEstimator

loader = FrozenDatasetLoader()

TARGETS = list(

    loader.classification_columns
)

LINGUISTIC_NAMES = list(

    loader.feature_columns
)

check(
    "Original target dimensions",

    len(TARGETS) == 49
)

check(
    "Original linguistic features",

    len(LINGUISTIC_NAMES) == 29
)

check(
    "Original feature threshold",

    operational.THRESHOLD == 0.5
)

print("Original operational utilities: VERIFIED")


# ============================================================
# 7. ORIGINAL E03/E04 FEATURE SCHEMAS
# ============================================================

schemas = {}

for fold in FOLDS:

    schemas[fold] = {}

    for estimator_id in ESTIMATORS:

        path = (

            ROBUST / "models/error_estimators/B02"

            / estimator_id

            / f"07A_{estimator_id}_outer_{fold:02d}.joblib"
        )

        path = verified_source(

            path,

            [phase8_models]
        )

        estimator = joblib.load(path)

        check(
            "Original estimator identity",

            isinstance(estimator, ErrorEstimator)

            and estimator.estimator_id == estimator_id

            and estimator.outer_fold == fold

            and estimator.fitted

            and not estimator.oracle_only
        )

        columns = list(

            estimator.feature_columns
        )

        check(
            "Original feature dimensions",

            len(columns) == (

                155 if estimator_id == "E03"

                else 156
            )
        )

        check(
            "Gold features prohibited",

            not any(

                name.startswith("gold_")

                for name in columns
            )
        )

        schemas[fold][estimator_id] = columns

        del estimator

    check(
        "Matched canonical feature schemas",

        schemas[fold]["E03"]

        == schemas[fold]["E04"][:-1]
    )

    check(
        "Exact incremental defect feature",

        schemas[fold]["E04"][-1]

        == DEFECT_FEATURE
    )

check(
    "Canonical schema preserved across folds",

    all(

        schemas[fold] == schemas[1]

        for fold in FOLDS
    )
)

print("Original E03/E04 feature schemas: PASS")


# ============================================================
# 8. ORIGINAL CROSS-FITTED DEFECT PROBABILITIES
# ============================================================

defect_path = (

    BASE / "outputs/predictions"

    / "05_defect_development_oof_predictions.csv"
)

# Recover the original baseline manifest if the
# prediction file is not directly registered.

if not any(

    defect_path.resolve() in inv

    for inv in all_inventories
):

    baseline_manifest_path = (

        BASE / "outputs/validated"

        / "05_defect_baselines_manifest.json"
    )

    baseline_manifest_path = verified_source(

        baseline_manifest_path,

        all_inventories
    )

    all_inventories.append(

        inventory_from(

            read_json(baseline_manifest_path)
        )
    )

defect_path = verified_source(

    defect_path,

    all_inventories
)

defect = read_csv(defect_path)

defect = defect.loc[

    defect["model_id"].eq("D02")

    & defect["target"].eq("non_conformance")

    & defect["population"].eq("primary")

].copy()

check(
    "Original non-conformance OOF records",

    len(defect) == 2573
)

check(
    "Unique defect OOF identities",

    not defect.duplicated(KEYS).any()
)

check(
    "Valid predicted defect probabilities",

    np.isfinite(

        defect["probability"].to_numpy(dtype=float)

    ).all()

    and defect["probability"].between(0, 1).all()
)

defect = defect[

    KEYS + ["probability"]

].rename(columns={

    "probability": "D02_probability"
})

print(
    "Matched D02 development OOF records:",
    len(defect)
)


# ============================================================
# 9. OPERATIONAL FEATURE RECONSTRUCTION
# ============================================================

PROB = [

    f"prob__{label}"

    for label in TARGETS
]

PRED = [

    f"pred__{label}"

    for label in TARGETS
]

PREVALENCE = [

    f"prevalence__{label}"

    for label in TARGETS
]

TRAINABLE = [

    f"trainable__{label}"

    for label in TARGETS
]


def reconstruct(
    probability,
    trainable,
    prevalence,
    linguistic,
    defects,
    threshold,
    fold
):

    previous_threshold = operational.THRESHOLD

    try:

        operational.THRESHOLD = float(
            threshold
        )

        raw = operational.build_features(

            probabilities=probability,

            trainable=trainable,

            prevalence=prevalence,

            linguistic=linguistic,

            defect_probability=defects,

            target_names=TARGETS,

            linguistic_names=LINGUISTIC_NAMES,

            parent_count=9
        )

    finally:

        operational.THRESHOLD = previous_threshold

    converted = {

        estimator: canonicalize(

            raw[estimator],

            schemas[fold][estimator]
        )

        for estimator in ESTIMATORS
    }

    check(
        "Identical conventional feature values",

        converted["E03"].equals(

            converted["E04"][

                schemas[fold]["E03"]
            ]
        )
    )

    check(
        "Exact D02 defect feature recovery",

        np.allclose(

            converted["E04"][
                DEFECT_FEATURE
            ].to_numpy(dtype=float),

            defects,

            atol=1e-12,

            rtol=0
        )
    )

    return converted


# ============================================================
# 10. RECONSTRUCT DEVELOPMENT FEATURE MATRICES
# ============================================================

profiles = []

feature_register = []

outcome_frames = []

pending = []

for fold in FOLDS:

    path = verified_source(

        OOF /
        f"07B_contextual_oof_predictions_outer_{fold:02d}.csv",

        [oof_inventory, crossfit_inventory]
    )

    predictions = read_csv(path)

    check(
        f"Fold {fold} | Expected OOF records",

        len(predictions)

        == EXPECTED_TRAIN[fold] * 4
    )

    check(
        "Development-only prediction role",

        predictions["role"].eq(
            "development_oof"
        ).all()

        and predictions["partition_role"].eq(
            "crossfit_holdout"
        ).all()
    )

    check(
        "Complete contextual configurations",

        set(predictions["configuration"])

        == set(CONFIGURATIONS)
    )

    check(
        "No gold columns in prediction file",

        not any(

            name.startswith("gold__")

            for name in predictions.columns
        )
    )

    for configuration in CONFIGURATIONS:

        feature_parts = {
            "E03": [],
            "E04": []
        }

        for crossfit in FOLDS:

            batch = loader.load(

                outer_fold=fold,

                stage="crossfit",

                role="crossfit_holdout",

                population="primary",

                task="classification",

                crossfit_fold=crossfit
            )

            check(
                "Development crossfit holdout role",

                batch.role == "crossfit_holdout"
            )

            subset = predictions.loc[

                predictions["configuration"].eq(configuration)

                & predictions["crossfit_fold"].eq(crossfit)

            ].copy()

            check(
                "Unique contextual holdout identities",

                subset["requirementID"].is_unique
            )

            check(
                "Complete original crossfit holdout",

                set(subset["requirementID"])

                == set(batch.metadata["requirementID"])
            )

            subset = subset.set_index(

                "requirementID"

            ).loc[

                batch.metadata["requirementID"].tolist()

            ].reset_index()

            check(
                "Contextual holdout metadata aligned",

                subset[IDENTITY].equals(

                    batch.metadata[IDENTITY].reset_index(
                        drop=True
                    )
                )
            )

            defect_subset = defect.loc[

                defect["outer_fold"].eq(fold)

                & defect["crossfit_fold"].eq(crossfit)

            ].set_index(

                "requirementID"

            )

            check(
                "D02 matched holdout membership",

                set(defect_subset.index)

                == set(subset["requirementID"])
            )

            defect_subset = defect_subset.loc[

                subset["requirementID"].tolist()

            ].reset_index()

            check(
                "Exact D02 contextual partition alignment",

                defect_subset[KEYS].equals(

                    subset[KEYS]
                )
            )

            defects = defect_subset[

                "D02_probability"

            ].to_numpy(dtype=float)

            threshold_values = subset[

                "classification_threshold"

            ].unique()

            check(
                "Single locked crossfit threshold",

                len(threshold_values) == 1
            )

            threshold = float(

                threshold_values[0]
            )

            probability = subset[PROB].to_numpy(

                dtype=float
            )

            prediction = subset[PRED].to_numpy(

                dtype=int
            )

            trainable = subset[TRAINABLE].to_numpy(

                dtype=bool
            )

            prevalence = subset[PREVALENCE].to_numpy(

                dtype=float
            )

            check(
                "Locked binary prediction reproduction",

                np.array_equal(

                    prediction,

                    (
                        probability >= threshold

                    ).astype(int)
                )
            )

            linguistic = batch.linguistic_features[

                LINGUISTIC_NAMES

            ].to_numpy(dtype=float)

            check(
                "Original linguistic input dimensions",

                linguistic.shape == (

                    len(subset),

                    29
                )

                and np.isfinite(linguistic).all()
            )

            # Reconstruct operational features before
            # accessing classification targets for the
            # downstream outcome.

            converted = reconstruct(

                probability,

                trainable,

                prevalence,

                linguistic,

                defects,

                threshold,

                fold
            )

            gold = batch.targets[

                TARGETS

            ].to_numpy(dtype=int)

            check(
                "Binary development classification targets",

                np.isin(gold, [0, 1]).all()
            )

            outcomes = (

                prediction[:, 9:]

                != gold[:, 9:]

            ).any(axis=1).astype(int)

            metadata = subset[META].copy()

            outcome_frame = metadata.copy()

            outcome_frame[OUTCOME] = outcomes

            outcome_frames.append(outcome_frame)

            for estimator in ESTIMATORS:

                values = converted[estimator]

                check(
                    "Canonical feature matrix row count",

                    len(values) == len(metadata)
                )

                frame = pd.concat(

                    [

                        metadata.reset_index(drop=True),

                        values.reset_index(drop=True)
                    ],

                    axis=1
                )

                frame[OUTCOME] = outcomes

                check(
                    "Feature matrix columns unique",

                    frame.columns.is_unique
                )

                feature_parts[estimator].append(
                    frame
                )

                profiles.append({

                    "outer_fold": fold,

                    "crossfit_fold": crossfit,

                    "configuration": configuration,

                    "estimator": estimator,

                    "records": len(frame),

                    "features": len(

                        schemas[fold][estimator]
                    ),

                    "classification_threshold": threshold,

                    "error_records": int(outcomes.sum()),

                    "error_prevalence": float(outcomes.mean()),

                    "mean_D02_probability": float(defects.mean())
                })

            print(

                f"Outer {fold} / Crossfit {crossfit} / "

                f"{configuration} | "

                f"Threshold={threshold:.2f} | "

                f"Records={len(subset)} | PASS"
            )

        paired = {}

        for estimator in ESTIMATORS:

            combined = pd.concat(

                feature_parts[estimator],

                ignore_index=True

            ).sort_values(

                ["crossfit_fold", "requirementID"]

            ).reset_index(drop=True)

            check(
                "Complete outer-development feature matrix",

                len(combined) == EXPECTED_TRAIN[fold]
            )

            check(
                "Unique outer-development feature identities",

                combined["requirementID"].is_unique
            )

            check(
                "Finite canonical features",

                np.isfinite(

                    combined[
                        schemas[fold][estimator]
                    ].to_numpy(dtype=float)

                ).all()
            )

            paired[estimator] = combined

        check(
            "Matched E03/E04 outcome and metadata values",

            paired["E03"][META + [OUTCOME]].equals(

                paired["E04"][META + [OUTCOME]]
            )
        )

        check(
            "Matched conventional feature matrices",

            paired["E03"][
                schemas[fold]["E03"]
            ].equals(

                paired["E04"][
                    schemas[fold]["E03"]
                ]
            )
        )

        for estimator in ESTIMATORS:

            directory = (

                FEATURES / configuration / estimator
            )

            directory.mkdir(

                parents=True,

                exist_ok=True
            )

            path = directory / (

                f"07C_{configuration}_{estimator}"

                f"_outer_{fold:02d}_features.csv"
            )

            pending.append({

                "path": path,

                "frame": paired[estimator],

                "configuration": configuration,

                "outer_fold": fold,

                "estimator": estimator
            })


# ============================================================
# 11. COMPLETE MATCHED MATRIX VALIDATION
# ============================================================

check(
    "24 complete feature matrices",

    len(pending) == 24
)

check(
    "72 crossfit feature construction profiles",

    len(profiles) == 72
)

total_feature_records = sum(

    len(item["frame"])

    for item in pending
)

check(
    "20,584 complete feature records",

    total_feature_records == 20584
)

outcomes = pd.concat(

    outcome_frames,

    ignore_index=True
)

check(
    "10,292 unique downstream outcome records",

    len(outcomes) == 10292

    and not outcomes.duplicated(

        [
            "configuration",

            "outer_fold",

            "requirementID"
        ]

    ).any()
)

check(
    "Original threshold restored",

    operational.THRESHOLD == 0.5
)

print("\nAll matched feature matrices validated.")


# ============================================================
# 12. EXPORT MATCHED FEATURE MATRICES
# ============================================================

for item in pending:

    path = item["path"]

    frame = item["frame"]

    estimator = item["estimator"]

    fold = item["outer_fold"]

    columns = schemas[fold][estimator]

    save_csv(path, frame)

    feature_register.append({

        "configuration": item["configuration"],

        "outer_fold": fold,

        "estimator": estimator,

        "records": len(frame),

        "features": len(columns),

        "error_records": int(frame[OUTCOME].sum()),

        "training_role": "development_oof",

        "feature_path": relative(path),

        "feature_sha256": sha256(path)
    })

    print(

        f"{item['configuration']} / "

        f"Fold {fold} / {estimator} | "

        f"Matrix={len(frame)}x{len(columns)} | SAVED"
    )

register_frame = pd.DataFrame(

    feature_register
)

profile_frame = pd.DataFrame(

    profiles
)

save_csv(

    TABLES / "07C_contextual_feature_register.csv",

    register_frame
)

save_csv(

    TABLES / "07C_crossfit_feature_profiles.csv",

    profile_frame
)

save_csv(

    V / "07C_contextual_development_error_outcomes.csv",

    outcomes
)

save_json(

    V / "07C_contextual_feature_schemas.json",

    {

        "E03": schemas[1]["E03"],

        "E04": schemas[1]["E04"],

        "outcome": OUTCOME,

        "metadata_columns": META,

        "gold_operational_inputs": False
    }
)

for name, digest in SOURCES.items():

    check(
        f"Inherited artifact preserved: {name}",

        sha256(Path(name).resolve()) == digest
    )


# ============================================================
# 13. FEATURE MATRIX LOCK
# ============================================================

lock_path = (

    V / "07C_contextual_feature_matrix_lock.json"
)

feature_lock = {

    "research_name": "DSHC",

    "phase": 11,

    "script": "07C",

    "status": "CONTEXTUAL_DEVELOPMENT_FEATURES_LOCKED",

    "analysis_role": "EXPLORATORY",

    "development_slots": 2573,

    "classifier_configurations": CONFIGURATIONS,

    "outer_folds": FOLDS,

    "estimators": ESTIMATORS,

    "feature_matrices": 24,

    "feature_records": total_feature_records,

    "outcome_records": len(outcomes),

    "features_E03": 155,

    "features_E04": 156,

    "primary_defect_predictor": "D02",

    "defect_score_source": "DEVELOPMENT_OOF",

    "classification_score_source": "DEVELOPMENT_OOF",

    "defect_gold_used_as_feature": False,

    "classification_gold_used_as_feature": False,

    "classification_gold_used_only_for_error_outcome": True,

    "additional_model_training": False,

    "outer_test_used": False,

    "calibration_used": False,

    "exported_artifacts": [

        {

            "path": relative(path),

            "sha256": sha256(path)
        }

        for path in SAVED
    ]
}

save_json(lock_path, feature_lock)

save_csv(

    V / "07C_feature_validation_checks.csv",

    pd.DataFrame(CHECKS)
)


# ============================================================
# 14. FINAL MANIFEST
# ============================================================

manifest_path = (

    V / "07C_contextual_operational_features_manifest.json"
)

manifest = {

    "research_name": "DSHC",

    "phase": 11,

    "script": "07C",

    "created_at": datetime.now(

        timezone.utc

    ).isoformat(),

    "analysis_role": "EXPLORATORY",

    "development_slots": 2573,

    "classifier_configurations": 4,

    "feature_matrices": 24,

    "feature_records": total_feature_records,

    "feature_construction_profiles": len(profiles),

    "matched_defect_oof_records": len(defect),

    "outcome_records": len(outcomes),

    "features_E03": 155,

    "features_E04": 156,

    "threshold_aware_reconstruction": True,

    "matched_conventional_features": True,

    "feature_matrix_lock_sha256": sha256(lock_path),

    "additional_model_training": False,

    "gold_operational_inputs": False,

    "outer_test_used_for_feature_construction": False,

    "reserved_calibration_used": False,

    "original_phase10_preserved": True,

    "primary_classifier_changed": False,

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

save_json(manifest_path, manifest)


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("07C | FINAL CONTEXTUAL FEATURE SUMMARY")
print("=" * 72)

print("Contextual configurations     : 4")
print("Outer folds                   : 3")
print("Development slots             : 2573")
print("Original D02 OOF records      : 2573")
print("E03 feature dimensions        : 155")
print("E04 feature dimensions        : 156")
print("Matched feature matrices      : 24")
print(f"Feature construction profiles : {len(profiles)}")
print(f"Total feature records         : {total_feature_records}")
print(f"Downstream outcome records    : {len(outcomes)}")
print(f"Validation checks             : {len(CHECKS)}")
print("Failed validation checks      : 0")

print("\nFEATURE MATRIX REGISTER")

print(

    register_frame[[

        "configuration",

        "outer_fold",

        "estimator",

        "records",

        "features",

        "error_records"

    ]].to_string(index=False)
)

print("\nDEVELOPMENT ERROR PREVALENCE")

summary = outcomes.groupby(

    "configuration"

)[OUTCOME].agg(

    records="size",

    error_records="sum",

    error_prevalence="mean"
)

print(summary.to_string())

print("\nRESEARCH STATUS")
print("Contextual feature reconstruction: COMPLETED")
print("Original D02 scores              : REUSED")
print("Matched E03/E04 features         : VALIDATED")
print("Crossfit thresholds              : PRESERVED")
print("Contextual feature matrices      : LOCKED")
print("Gold operational inputs         : NONE")
print("Additional model training        : NO")
print("Contextual estimator training    : PENDING")
print("Original Phase 10 conclusions    : PRESERVED")
print("Research role                    : EXPLORATORY")
print("Frozen artifacts modified        : NO")

print("\nFEATURE MATRIX LOCK CHECKSUM")

print(sha256(lock_path))

print("\nMANIFEST CHECKSUM")

print(sha256(manifest_path))

print("\n" + "=" * 72)
print("07C | CONTEXTUAL FEATURE RECONSTRUCTION COMPLETED")
print("=" * 72)
