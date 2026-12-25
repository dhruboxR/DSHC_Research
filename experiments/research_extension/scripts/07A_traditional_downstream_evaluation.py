from pathlib import Path
from datetime import datetime, timezone

import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
import joblib

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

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

ROBUST = ROOT / "experiments/robustness"

INDEPENDENT = ROOT / "experiments/independent_evaluation"

FROZEN = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

BASE_SCRIPTS = (
    ROOT / "experiments/baselines/scripts"
)

ERROR_SCRIPTS = (
    ROOT / "experiments/error_prediction/scripts"
)

V = WORK / "outputs/validated"

TABLES = WORK / "outputs/tables"

FIGURES = WORK / "outputs/figures"

PREDICTIONS = (
    WORK / "outputs/predictions/downstream/traditional"
)

CLASSIFIERS = [
    "B02",
    "R-B01",
    "R-B02",
    "R-B03"
]

ESTIMATORS = ["E03", "E04"]

FOLDS = [1, 2, 3]

EXPECTED_TEST = {
    1: 562,
    2: 507,
    3: 657
}

METADATA = [
    "requirementID",
    "projectID",
    "leakage_group",
    "outer_fold"
]

N_BOOTSTRAP = 10000

SEED = 2026

TOLERANCE = 1e-12

MIN_VALID_FRACTION = 0.95

CHECKS = []

SOURCES = {}

SAVED = []

START = time.perf_counter()


# ============================================================
# 2. CHECKSUM ANCHORS
# ============================================================

ANCHORS = {

    ROBUST / "outputs/validated/"
    "07A_robustness_error_estimator_manifest.json":

        "d163a311296950797e1cfc201bf9c5856"
        "1996718a12ee7e52ee23b32e20e6a0b",

    ROBUST / "outputs/validated/"
    "11_phase8_scientific_closure_manifest.json":

        "3e5a2bae3c0f4e82c31004a58ac5160"
        "7549a5043a830eb249c0ef7920d717466",

    ROBUST / "outputs/validated/"
    "06A_threshold_aware_features_manifest.json":

        "8117ff092e55b0e9839b1e0c947cc590"
        "85b215db75561b9c7b71931f2a97c747",

    V / "05B_classifier_prediction_lock.json":

        "bb19fdb9d578b15f7baf0ea2959264f312"
        "f9bb774763958c5148eebd98e08188",

    V / "06CA_artifact_reconciliation.json":

        "6fed0cc76ce77b103d2f55bf013b5ae0"
        "cf72a91812fb76790ecceefa9715ca78",

    V / "06E_comparative_classification_manifest.json":

        "68498f6f3a384c77b580dd7981da3189e"
        "9648fb751202eb0347795867f71b4ce",

    INDEPENDENT / "outputs/validated/"
    "phase10_06_scientific_closure_manifest.json":

        "2968afebc1fc318c4548d101d42b08ccb"
        "3bdffc7a6bae5338d262a3a16699e12",

    INDEPENDENT / "outputs/validated/"
    "phase10_outer_test_prediction_manifest.json":

        "44fb3cccfa406f029fdd96ee48fff1508"
        "7eabaf30bce22934f8887d0f7779c73",

    INDEPENDENT / "outputs/validated/"
    "phase10_outer_test_outcome_manifest.json":

        "8d3c22852df6bc20e9a4c7aa4f54bd84"
        "c3a67024c0df1364170f166d4a557f61"
}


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
        f"Source available: {relative(path)}",
        path.is_file()
    )

    SOURCES[relative(path)] = sha256(path)

    return path


def read_json(path):

    return json.loads(
        Path(path).read_text()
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


def read_csv(path, **kwargs):

    return pd.read_csv(

        path,

        dtype={

            "requirementID": str,

            "projectID": str,

            "leakage_group": str
        },

        **kwargs
    )


def save_json(path, data):

    with path.open("x") as handle:

        json.dump(
            data,
            handle,
            indent=2
        )

        handle.write("\n")

    SAVED.append(path)


def save_csv(path, frame):

    frame.to_csv(

        path,

        index=False,

        mode="x"
    )

    SAVED.append(path)


def save_figure(fig, name):

    for extension in ["png", "pdf"]:

        path = FIGURES / f"{name}.{extension}"

        with path.open("xb") as handle:

            fig.savefig(

                handle,

                format=extension,

                dpi=300,

                bbox_inches="tight"
            )

        SAVED.append(path)

    plt.close(fig)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("07A | TRADITIONAL DOWNSTREAM ERROR EVALUATION")
print("=" * 72)


# ============================================================
# 4. OUTPUT PROTECTION
# ============================================================

for directory in [

    V,

    TABLES,

    FIGURES,

    PREDICTIONS
]:

    directory.mkdir(

        parents=True,

        exist_ok=True
    )

for directory in [

    V,

    TABLES,

    FIGURES,

    PREDICTIONS
]:

    check(
        f"No existing 07A outputs: {directory.name}",

        not any(directory.glob("07A_*"))
    )


# ============================================================
# 5. PROVENANCE VERIFICATION
# ============================================================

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

    inventories[path.name] = inventory_from(document)

phase8_models = inventories[
    "07A_robustness_error_estimator_manifest.json"
]

phase8_closure = inventories[
    "11_phase8_scientific_closure_manifest.json"
]

phase8_features = inventories[
    "06A_threshold_aware_features_manifest.json"
]

traditional_lock = inventories[
    "05B_classifier_prediction_lock.json"
]

phase10_closure = inventories[
    "phase10_06_scientific_closure_manifest.json"
]

phase10_predictions = inventories[
    "phase10_outer_test_prediction_manifest.json"
]

phase10_outcomes = inventories[
    "phase10_outer_test_outcome_manifest.json"
]

reconciliation = documents[
    "06CA_artifact_reconciliation.json"
]

check(
    "Historical 05B provenance reconciled",

    reconciliation["status"] == "RECONCILED"

    and reconciliation["original_prediction_lock_preserved"]
)

model_manifest = documents[
    "07A_robustness_error_estimator_manifest.json"
]

check(
    "Original 24 downstream models registered",

    model_manifest["models_serialized"] == 24

    and model_manifest["B02_models_reproduced"] == 6
)

check(
    "Original downstream validation passed",

    model_manifest["all_validation_checks_passed"]
    is True
)

print("\nPhase 8 model provenance: PASS")
print("Phase 10 provenance: PASS")
print("Traditional prediction lock: PASS")


# ============================================================
# 6. ORIGINAL FEATURE AND MODEL UTILITIES
# ============================================================

# Historical utility fingerprints recovered from the original
# Phase 9 error-estimator and operational-feature registrations.

historical_utility_inventory = {

    (BASE_SCRIPTS / "dshc_operational_features.py").resolve():

        "64c8197e8f7ece7c2db6944dac588720"
        "f0710dbefffb2237916333bb4a8dd116",

    (BASE_SCRIPTS / "dshc_canonical_features.py").resolve():

        "2d3b6af67cafe9540a77534bf2e5f08"
        "f443b40c382c75580b28fd376f496f10d",

    (ERROR_SCRIPTS / "dshc_error_estimator.py").resolve():

        "aae193a91d3b2dcaa3be79b2a9865fec"
        "758e57af7a288d76139cb9b2dc70fd4d"
}

utility_inventory = [

    phase8_models,

    phase8_features,

    phase8_closure,

    phase10_closure,

    historical_utility_inventory
]

for path in [

    BASE_SCRIPTS / "dshc_operational_features.py",

    BASE_SCRIPTS / "dshc_canonical_features.py",

    ERROR_SCRIPTS / "dshc_error_estimator.py"
]:

    verified_source(

        path,

        utility_inventory
    )

sys.path.insert(
    0,
    str(BASE_SCRIPTS)
)

sys.path.insert(
    0,
    str(ERROR_SCRIPTS)
)

import dshc_operational_features as operational

from dshc_canonical_features import canonicalize

from dshc_error_estimator import ErrorEstimator

print("Original utilities: VERIFIED")


# ============================================================
# 7. FROZEN TAXONOMY AND LINGUISTIC FEATURES
# ============================================================

def frozen_file(name):

    candidates = list(
        FROZEN.rglob(name)
    )

    check(
        f"Unique frozen source: {name}",

        len(candidates) == 1
    )

    return verified_source(

        candidates[0],

        [
            phase10_closure,

            phase8_closure
        ]
    )


taxonomy = read_json(

    frozen_file(
        "03_hierarchical_taxonomy.json"
    )
)

TARGETS = (

    taxonomy["parent_target_columns"]

    + taxonomy["child_target_columns"]
)

check(
    "Original target dimensions",

    len(TARGETS) == 49
)

feature_definition = read_json(

    frozen_file(
        "07_text_feature_definition.json"
    )
)

LINGUISTIC_NAMES = feature_definition[
    "feature_columns"
]

check(
    "Original linguistic feature dimensions",

    len(LINGUISTIC_NAMES) == 29
)

linguistic_frame = read_csv(

    frozen_file(
        "07_primary_text_control_features.csv"
    ),

    usecols=[

        "requirementID",

        *LINGUISTIC_NAMES
    ]
)

check(
    "Linguistic identities unique",

    linguistic_frame["requirementID"].is_unique
)

linguistic_frame = linguistic_frame.set_index(
    "requirementID"
)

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


# ============================================================
# 8. LOAD AND VERIFY MATCHED ERROR ESTIMATORS
# ============================================================

def load_estimator(configuration, fold, estimator_id):

    path = (

        ROBUST / "models/error_estimators"

        / configuration

        / estimator_id

        / f"07A_{estimator_id}_outer_{fold:02d}.joblib"
    )

    path = verified_source(

        path,

        [phase8_models, phase8_closure]
    )

    model = joblib.load(path)

    check(
        "Original estimator class",

        isinstance(model, ErrorEstimator)
    )

    check(
        "Estimator identity",

        model.estimator_id == estimator_id
    )

    check(
        "Estimator outer fold",

        model.outer_fold == fold
    )

    check(
        "Fitted estimator",

        model.fitted
    )

    check(
        "Non-oracle estimator",

        not model.oracle_only
    )

    expected_dimensions = (

        155 if estimator_id == "E03" else 156
    )

    check(
        "Original feature dimensions",

        len(model.feature_columns)
        == expected_dimensions
    )

    check(
        "No gold operational features",

        not any(

            name.startswith("gold_")

            for name in model.feature_columns
        )
    )

    check(
        "Binary error probability class ordering",

        list(model.model.classes_) == [0, 1]
    )

    return model


def verify_matched_models(e03, e04):

    check(
        "Matched conventional feature schema",

        e03.feature_columns

        == e04.feature_columns[:-1]
    )

    check(
        "Defect feature appended exactly once",

        e04.feature_columns[-1]

        == "predicted_non_conformance_probability"
    )

    for attribute in ["mean_", "scale_", "var_"]:

        first = getattr(
            e03.scaler,
            attribute
        )

        second = getattr(
            e04.scaler,
            attribute
        )[:-1]

        check(
            f"Matched scaling: {attribute}",

            np.allclose(

                first,

                second,

                atol=TOLERANCE,

                rtol=0
            )
        )


# ============================================================
# 9. THRESHOLD-AWARE FEATURE RECONSTRUCTION
# ============================================================

def reconstruct(

    probability,

    trainable,

    prevalence,

    linguistic,

    defects,

    threshold,

    e03_columns,

    e04_columns
):

    check(
        "Valid locked classifier threshold",

        0 < threshold < 1
    )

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

        "E03": canonicalize(
            raw["E03"],
            e03_columns
        ),

        "E04": canonicalize(
            raw["E04"],
            e04_columns
        )
    }

    check(
        "Identical shared operational features",

        converted["E03"].equals(

            converted["E04"][e03_columns]
        )
    )

    check(
        "Original defect probabilities preserved",

        np.allclose(

            converted["E04"][
                "predicted_non_conformance_probability"
            ].to_numpy(),

            defects,

            atol=TOLERANCE,

            rtol=0
        )
    )

    return converted


def guarded_inference(model, features, fold):

    check(
        "Inference fold bound to original model",

        model.outer_fold == fold
    )

    check(
        "Exact ordered model feature schema",

        list(features.columns)

        == model.feature_columns
    )

    x = features.to_numpy(
        dtype=float
    )

    check(
        "Finite operational feature values",

        np.isfinite(x).all()
    )

    check(
        "Original feature count",

        x.shape[1]

        == model.scaler.n_features_in_
    )

    # Reuse fitted components directly, as in the
    # original independent inference adapter.
    # Do not alter the original estimator's role guard.

    z = model.scaler.transform(x)

    probabilities = model.model.predict_proba(
        z
    )[:, 1]

    check(
        "Finite error scores",

        np.isfinite(probabilities).all()
    )

    check(
        "Valid error probability range",

        (
            (probabilities >= 0)

            & (probabilities <= 1)
        ).all()
    )

    return probabilities


# ============================================================
# 10. HELD-OUT DOWNSTREAM INFERENCE
# ============================================================

profiles = []

reproductions = []

prediction_files = []

model_count = 0

all_requirements = set()

print("\nStarting locked downstream inference")

for fold in FOLDS:

    original_path = (

        INDEPENDENT / "outputs/predictions/locked"

        / f"test_outer_{fold:02d}_predictions.csv"
    )

    original_path = verified_source(

        original_path,

        [
            phase10_predictions,

            phase10_closure
        ]
    )

    original = read_csv(

        original_path,

        usecols=METADATA + [

            "role",

            "D02_probability",

            "E03_probability",

            "E04_probability"
        ]
    )

    original = original.sort_values(

        "requirementID"

    ).reset_index(drop=True)

    check(
        f"Fold {fold} | Held-out population",

        len(original) == EXPECTED_TEST[fold]

        and original["role"].eq("test").all()

        and original["outer_fold"].eq(fold).all()

        and original["requirementID"].is_unique
    )

    check(
        f"Fold {fold} | Disjoint requirement identities",

        all_requirements.isdisjoint(
            original["requirementID"]
        )
    )

    all_requirements.update(
        original["requirementID"]
    )

    classifier_path = (

        WORK / "outputs/predictions/coverage_aware"

        / f"05B_classifier_predictions_outer_{fold:02d}.csv"
    )

    classifier_path = verified_source(

        classifier_path,

        [traditional_lock]
    )

    classifier_predictions = read_csv(

        classifier_path,

        usecols=(

            METADATA

            + [
                "role",

                "configuration",

                "classification_threshold"
            ]

            + PROB

            + PRED

            + PREVALENCE

            + TRAINABLE
        )
    )

    check(
        "Four traditional classifier configurations",

        set(
            classifier_predictions["configuration"]
        ) == set(CLASSIFIERS)
    )

    check(
        "Traditional prediction count",

        len(classifier_predictions)

        == EXPECTED_TEST[fold] * 4
    )

    linguistic = linguistic_frame.loc[

        original["requirementID"].tolist(),

        LINGUISTIC_NAMES

    ].to_numpy(dtype=float)

    check(
        "Finite frozen linguistic inputs",

        linguistic.shape == (
            len(original),
            29
        )

        and np.isfinite(linguistic).all()
    )

    defects = original[
        "D02_probability"
    ].to_numpy(dtype=float)

    check(
        "Valid original defect probabilities",

        np.isfinite(defects).all()

        and (
            (defects >= 0)

            & (defects <= 1)
        ).all()
    )

    fold_frames = []

    for configuration in CLASSIFIERS:

        subset = classifier_predictions.loc[

            classifier_predictions[
                "configuration"
            ].eq(configuration)

        ].sort_values(

            "requirementID"

        ).reset_index(drop=True)

        check(
            f"{configuration}/{fold} | Identity alignment",

            subset[METADATA].equals(
                original[METADATA]
            )
        )

        check(
            "Held-out prediction role",

            subset["role"].eq("test").all()
        )

        thresholds = subset[
            "classification_threshold"
        ].unique()

        check(
            "One locked threshold per fold",

            len(thresholds) == 1
        )

        threshold = float(
            thresholds[0]
        )

        probability = subset[PROB].to_numpy(
            dtype=float
        )

        prediction = subset[PRED].to_numpy(
            dtype=int
        )

        prevalence = subset[
            PREVALENCE
        ].to_numpy(dtype=float)

        trainable = subset[
            TRAINABLE
        ].to_numpy(dtype=bool)

        check(
            "Original classification threshold reproduced",

            np.array_equal(

                prediction,

                (
                    probability >= threshold
                ).astype(int)
            )
        )

        check(
            "Finite classification probabilities",

            np.isfinite(probability).all()
        )

        check(
            "Valid classification probability range",

            (
                (probability >= 0)

                & (probability <= 1)
            ).all()
        )

        models = {

            estimator_id:

                load_estimator(
                    configuration,
                    fold,
                    estimator_id
                )

            for estimator_id in ESTIMATORS
        }

        model_count += len(models)

        verify_matched_models(

            models["E03"],

            models["E04"]
        )

        features = reconstruct(

            probability,

            trainable,

            prevalence,

            linguistic,

            defects,

            threshold,

            models["E03"].feature_columns,

            models["E04"].feature_columns
        )

        frame = subset[METADATA].copy()

        frame["role"] = "test"

        frame["configuration"] = configuration

        frame["classification_threshold"] = threshold

        frame["D02_probability"] = defects

        frame["empty_child_prediction"] = (

            prediction[:, 9:].sum(axis=1) == 0
        )

        frame["analysis_role"] = "EXPLORATORY"

        for estimator_id in ESTIMATORS:

            scores = guarded_inference(

                models[estimator_id],

                features[estimator_id],

                fold
            )

            frame[
                f"{estimator_id}_probability"
            ] = scores

            if configuration == "B02":

                reference = original[
                    f"{estimator_id}_probability"
                ].to_numpy(dtype=float)

                difference = float(

                    np.max(
                        np.abs(scores - reference)
                    )
                )

                check(
                    f"B02/{estimator_id}/{fold} reproduction",

                    difference <= TOLERANCE
                )

                reproductions.append({

                    "outer_fold": fold,

                    "configuration": "B02",

                    "estimator": estimator_id,

                    "maximum_absolute_difference": difference,

                    "status": "PASS"
                })

            profiles.append({

                "configuration": configuration,

                "outer_fold": fold,

                "estimator": estimator_id,

                "records": len(frame),

                "features": features[
                    estimator_id
                ].shape[1],

                "classification_threshold": threshold,

                "mean_error_probability": float(
                    scores.mean()
                ),

                "empty_child_predictions": int(

                    frame["empty_child_prediction"].sum()
                ),

                "additional_model_training": False
            })

        fold_frames.append(frame)

        print(
            f"Fold {fold} | {configuration} | "
            f"Features=155/156 | "
            f"Records={len(frame)} | PASS"
        )

    fold_predictions = pd.concat(

        fold_frames,

        ignore_index=True
    )

    check(
        "Complete fold error prediction records",

        len(fold_predictions)

        == EXPECTED_TEST[fold] * 4
    )

    path = (

        PREDICTIONS

        / f"07A_traditional_error_predictions_outer_{fold:02d}.csv"
    )

    save_csv(
        path,
        fold_predictions
    )

    prediction_files.append(path)

check(
    "All 24 original error models reused",

    model_count == 24
)

check(
    "All six B02 score reproductions",

    len(reproductions) == 6
)

check(
    "Complete original held-out population",

    len(all_requirements) == 1726
)


# ============================================================
# 11. LOCK SCORES BEFORE OUTCOME ACCESS
# ============================================================

prediction_artifacts = [

    {

        "path": relative(path),

        "sha256": sha256(path)
    }

    for path in prediction_files
]

prediction_lock = {

    "research_name": "DSHC",

    "phase": 11,

    "script": "07A",

    "status": "TRADITIONAL_ERROR_PREDICTIONS_LOCKED",

    "analysis_role": "EXPLORATORY",

    "completed_outer_folds": FOLDS,

    "heldout_requirements": 1726,

    "classifier_configurations": CLASSIFIERS,

    "estimators": ESTIMATORS,

    "models_reused": model_count,

    "prediction_records": 6904,

    "error_probability_scores": 13808,

    "gold_outcomes_loaded": False,

    "additional_model_training": False,

    "thresholds_changed": False,

    "exported_artifacts": prediction_artifacts
}

lock_path = (

    V / "07A_traditional_error_prediction_lock.json"
)

save_json(

    lock_path,

    prediction_lock
)

lock_hash = sha256(lock_path)

print("\nTraditional downstream predictions locked")

print("Gold outcomes loaded before lock: NO")


# ============================================================
# 12. OUTCOME ALIGNMENT
# ============================================================

evaluated_frames = []

GOLD = [

    f"gold__{label}"

    for label in TARGETS
]

for fold, item in zip(FOLDS, prediction_artifacts):

    path = Path(item["path"])

    check(
        "Persistent prediction lock integrity",

        sha256(path) == item["sha256"]
    )

    scores = read_csv(path)

    outcome_path = (

        INDEPENDENT / "outputs/validated/outer_test"

        / f"test_outer_{fold:02d}_evaluation_supervision.csv"
    )

    outcome_path = verified_source(

        outcome_path,

        [
            phase10_outcomes,

            phase10_closure
        ]
    )

    gold = read_csv(

        outcome_path,

        usecols=METADATA + GOLD
    )

    classifier_path = (

        WORK / "outputs/predictions/coverage_aware"

        / f"05B_classifier_predictions_outer_{fold:02d}.csv"
    )

    classifier_path = verified_source(

        classifier_path,

        [traditional_lock]
    )

    classifier_predictions = read_csv(

        classifier_path,

        usecols=METADATA + [

            "configuration"

        ] + PRED
    )

    for configuration in CLASSIFIERS:

        frame = scores.loc[

            scores["configuration"].eq(configuration)

        ].sort_values(

            "requirementID"

        ).reset_index(drop=True)

        classified = classifier_predictions.loc[

            classifier_predictions[
                "configuration"
            ].eq(configuration)

        ].set_index("requirementID").loc[

            frame["requirementID"].tolist()

        ].reset_index()

        aligned_gold = gold.set_index(

            "requirementID"

        ).loc[

            frame["requirementID"].tolist()

        ].reset_index()

        check(
            "Outcome identity alignment",

            frame[METADATA].equals(
                aligned_gold[METADATA]
            )

            and frame[METADATA].equals(
                classified[METADATA]
            )
        )

        y = aligned_gold[GOLD].to_numpy(
            dtype=int
        )[:, 9:]

        pred = classified[PRED].to_numpy(
            dtype=int
        )[:, 9:]

        check(
            "Binary evaluation gold labels",

            np.isin(y, [0, 1]).all()
        )

        frame["child_exact_set_error"] = (

            (y != pred).any(axis=1).astype(int)
        )

        check(
            "Empty child predictions reproduced",

            np.array_equal(

                frame[
                    "empty_child_prediction"
                ].to_numpy(dtype=bool),

                pred.sum(axis=1) == 0
            )
        )

        evaluated_frames.append(frame)

evaluated = pd.concat(

    evaluated_frames,

    ignore_index=True
)

check(
    "Complete evaluated prediction population",

    len(evaluated) == 6904
)


# ============================================================
# 13. ERROR DETECTION PERFORMANCE
# ============================================================

def metrics(y, probability):

    y = np.asarray(y, dtype=int)

    probability = np.asarray(probability, dtype=float)

    estimable = len(np.unique(y)) == 2

    return {

        "records": len(y),

        "error_records": int(y.sum()),

        "error_prevalence":

            float(y.mean()) if len(y) else np.nan,

        "average_precision":

            float(average_precision_score(y, probability))

            if estimable else np.nan,

        "auroc":

            float(roc_auc_score(y, probability))

            if estimable else np.nan,

        "brier_score":

            float(brier_score_loss(y, probability))

            if len(y) else np.nan,

        "log_loss":

            float(log_loss(y, probability, labels=[0, 1]))

            if len(y) else np.nan,

        "estimable": estimable
    }


performance = []

comparisons = []

for configuration in CLASSIFIERS:

    own = evaluated.loc[

        evaluated["configuration"].eq(configuration)
    ]

    scopes = {

        "POOLED": own,

        "NONEMPTY": own.loc[
            ~own["empty_child_prediction"]
        ],

        "EMPTY": own.loc[
            own["empty_child_prediction"]
        ]
    }

    for fold in FOLDS:

        scopes[f"FOLD_{fold}"] = own.loc[

            own["outer_fold"].eq(fold)
        ]

    for scope, subset in scopes.items():

        pair = {}

        for estimator_id in ESTIMATORS:

            result = metrics(

                subset["child_exact_set_error"],

                subset[
                    f"{estimator_id}_probability"
                ]
            )

            pair[estimator_id] = result

            performance.append({

                "configuration": configuration,

                "scope": scope,

                "estimator": estimator_id,

                **result
            })

        comparisons.append({

            "configuration": configuration,

            "scope": scope,

            "records": len(subset),

            "error_prevalence": pair["E03"][
                "error_prevalence"
            ],

            "E03_AP": pair["E03"][
                "average_precision"
            ],

            "E04_AP": pair["E04"][
                "average_precision"
            ],

            "AP_gain": (

                pair["E04"]["average_precision"]

                - pair["E03"]["average_precision"]
            ),

            "AUROC_gain": (

                pair["E04"]["auroc"]

                - pair["E03"]["auroc"]
            ),

            "Brier_reduction": (

                pair["E03"]["brier_score"]

                - pair["E04"]["brier_score"]
            ),

            "mean_absolute_score_change": float(

                np.abs(

                    subset["E04_probability"]

                    - subset["E03_probability"]

                ).mean()
            )
        })

performance = pd.DataFrame(performance)

comparisons = pd.DataFrame(comparisons)

baseline = comparisons.loc[

    comparisons["configuration"].eq("B02")

    & comparisons["scope"].eq("POOLED")

].iloc[0]

check(
    "Original B02 E03 AP reproduced",

    abs(baseline["E03_AP"] - 0.976805) <= 1e-6
)

check(
    "Original B02 E04 AP reproduced",

    abs(baseline["E04_AP"] - 0.976271) <= 1e-6
)

print("\nOriginal B02 downstream performance: PASS")


# ============================================================
# 14. PAIRED CLUSTER BOOTSTRAP
# ============================================================

base = evaluated.loc[

    evaluated["configuration"].eq("B02")
]

clusters = base[[

    "outer_fold",

    "leakage_group"

]].drop_duplicates().sort_values([

    "outer_fold",

    "leakage_group"

]).reset_index(drop=True)

check(
    "75 original leakage components",

    len(clusters) == 75
)

cluster_lookup = {

    (int(row.outer_fold), row.leakage_group): i

    for i, row in enumerate(

        clusters.itertuples(index=False)
    )
}

rng = np.random.default_rng(SEED)

weights = np.zeros(

    (N_BOOTSTRAP, len(clusters)),

    dtype=np.int16
)

for fold in FOLDS:

    indices = np.flatnonzero(

        clusters["outer_fold"].to_numpy() == fold
    )

    weights[:, indices] = rng.multinomial(

        len(indices),

        np.full(

            len(indices),

            1.0 / len(indices)
        ),

        size=N_BOOTSTRAP
    )


def bootstrap_ap(y, probability, groups):

    y = np.asarray(y, dtype=float)

    probability = np.asarray(
        probability,
        dtype=float
    )

    groups = np.asarray(groups, dtype=int)

    if len(y) == 0:

        return np.full(
            N_BOOTSTRAP,
            np.nan
        )

    order = np.argsort(

        -probability,

        kind="stable"
    )

    y = y[order]

    probability = probability[order]

    groups = groups[order]

    # Use score-group endpoints to handle ties
    # consistently with average precision.

    endpoints = np.r_[

        np.flatnonzero(

            probability[:-1] != probability[1:]
        ),

        len(probability) - 1
    ]

    result = np.full(

        N_BOOTSTRAP,

        np.nan
    )

    for start in range(

        0,

        N_BOOTSTRAP,

        200
    ):

        stop = min(

            start + 200,

            N_BOOTSTRAP
        )

        w = weights[
            start:stop
        ][:, groups].astype(float)

        positive = w * y[None, :]

        total_positive = positive.sum(axis=1)

        total_weight = w.sum(axis=1)

        tp = np.cumsum(

            positive,

            axis=1

        )[:, endpoints]

        retained = np.cumsum(

            w,

            axis=1

        )[:, endpoints]

        precision = np.divide(

            tp,

            retained,

            out=np.zeros_like(tp),

            where=retained > 0
        )

        increments = np.diff(

            tp,

            axis=1,

            prepend=0
        )

        numerator = (

            increments * precision
        ).sum(axis=1)

        valid = (

            (total_positive > 0)

            & (total_weight > total_positive)
        )

        chunk = np.full(

            stop - start,

            np.nan
        )

        chunk[valid] = (

            numerator[valid]

            / total_positive[valid]
        )

        result[start:stop] = chunk

    return result


bootstrap_profiles = []

print("\nRunning paired exploratory cluster bootstrap")

for configuration in CLASSIFIERS:

    own = evaluated.loc[

        evaluated["configuration"].eq(configuration)
    ]

    for scope in ["POOLED", "NONEMPTY"]:

        subset = (

            own

            if scope == "POOLED"

            else own.loc[
                ~own["empty_child_prediction"]
            ]
        )

        y = subset[
            "child_exact_set_error"
        ].to_numpy(dtype=int)

        groups = np.asarray([

            cluster_lookup[(int(f), g)]

            for f, g in zip(

                subset["outer_fold"],

                subset["leakage_group"]
            )
        ])

        samples = {}

        for estimator_id in ESTIMATORS:

            samples[estimator_id] = bootstrap_ap(

                y,

                subset[
                    f"{estimator_id}_probability"
                ].to_numpy(dtype=float),

                groups
            )

        difference = (

            samples["E04"]

            - samples["E03"]
        )

        valid = difference[
            np.isfinite(difference)
        ]

        valid_fraction = len(valid) / N_BOOTSTRAP

        row = comparisons.loc[

            comparisons["configuration"].eq(
                configuration
            )

            & comparisons["scope"].eq(scope)

        ].iloc[0]

        if valid_fraction >= MIN_VALID_FRACTION:

            lower, upper = np.quantile(

                valid,

                [0.025, 0.975]
            )

        else:

            lower = upper = np.nan

        bootstrap_profiles.append({

            "configuration": configuration,

            "scope": scope,

            "point_estimate": float(row["AP_gain"]),

            "ci95_lower": float(lower),

            "ci95_upper": float(upper),

            "requested_replicates": N_BOOTSTRAP,

            "valid_replicates": len(valid),

            "undefined_replicates":

                N_BOOTSTRAP - len(valid),

            "valid_fraction": valid_fraction,

            "interval_available":

                valid_fraction >= MIN_VALID_FRACTION,

            "analysis_role": "EXPLORATORY"
        })

        print(
            f"{configuration} | {scope} | "
            f"Valid replicates={len(valid)}"
        )

bootstrap_profiles = pd.DataFrame(
    bootstrap_profiles
)


# ============================================================
# 15. PUBLICATION FIGURES
# ============================================================

plt.rcParams.update({

    "font.family": "DejaVu Sans",

    "font.size": 10,

    "axes.spines.top": False,

    "axes.spines.right": False
})

fig, axes = plt.subplots(

    1, 2,

    figsize=(12, 5),

    sharey=True
)

for axis, scope in zip(

    axes,

    ["POOLED", "NONEMPTY"]
):

    frame = comparisons.loc[

        comparisons["scope"].eq(scope)

    ].set_index("configuration").loc[CLASSIFIERS]

    x = np.arange(len(CLASSIFIERS))

    axis.bar(

        x - 0.18,

        frame["E03_AP"],

        width=0.36,

        color="#58738A",

        label="E03 control"
    )

    axis.bar(

        x + 0.18,

        frame["E04_AP"],

        width=0.36,

        color="#138A82",

        label="E04 defect-informed"
    )

    axis.scatter(

        x,

        frame["error_prevalence"],

        marker="_",

        s=180,

        color="#222222",

        label="Error prevalence"
    )

    axis.set_xticks(

        x,

        CLASSIFIERS
    )

    axis.set_title(scope)

    axis.set_ylim(0, 1.05)

    axis.grid(

        axis="y",

        alpha=0.2
    )

axes[0].set_ylabel("Average precision")

axes[1].legend(
    frameon=False
)

fig.tight_layout()

save_figure(

    fig,

    "07A_01_error_detection_comparison"
)

fig, axes = plt.subplots(

    1, 2,

    figsize=(12, 5),

    sharey=True
)

for axis, scope in zip(

    axes,

    ["POOLED", "NONEMPTY"]
):

    frame = bootstrap_profiles.loc[

        bootstrap_profiles["scope"].eq(scope)

    ].set_index("configuration").loc[CLASSIFIERS]

    for i, (_, row) in enumerate(frame.iterrows()):

        if row["interval_available"]:

            axis.hlines(

                i,

                row["ci95_lower"],

                row["ci95_upper"],

                color="#138A82",

                linewidth=2
            )

            axis.scatter(

                row["point_estimate"],

                i,

                color="#138A82",

                s=45,

                zorder=3
            )

    axis.axvline(

        0,

        color="#777777",

        linestyle="--"
    )

    axis.set_yticks(

        range(len(CLASSIFIERS)),

        CLASSIFIERS
    )

    axis.set_title(scope)

    axis.set_xlabel(

        "AP difference: E04 minus E03"
    )

    axis.grid(

        axis="x",

        alpha=0.2
    )

axes[0].invert_yaxis()

fig.tight_layout()

save_figure(

    fig,

    "07A_02_paired_defect_increment"
)


# ============================================================
# 16. EXPORT RESULTS
# ============================================================

exports = {

    TABLES / "07A_error_inference_profiles.csv":

        pd.DataFrame(profiles),

    TABLES / "07A_B02_score_reproduction.csv":

        pd.DataFrame(reproductions),

    TABLES / "07A_error_detection_performance.csv":

        performance,

    TABLES / "07A_matched_error_comparisons.csv":

        comparisons,

    TABLES / "07A_paired_error_bootstrap.csv":

        bootstrap_profiles,

    V / "07A_evaluated_error_predictions.csv":

        evaluated
}

for path, frame in exports.items():

    save_csv(

        path,

        frame
    )

check(
    "Prediction lock preserved after evaluation",

    sha256(lock_path) == lock_hash
)

for name, digest in SOURCES.items():

    check(
        f"Original source preserved: {name}",

        sha256(Path(name).resolve()) == digest
    )

save_csv(

    V / "07A_validation_checks.csv",

    pd.DataFrame(CHECKS)
)

manifest = {

    "research_name": "DSHC",

    "phase": 11,

    "script": "07A",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "analysis_role": "EXPLORATORY",

    "heldout_requirements": 1726,

    "classifier_configurations": 4,

    "error_estimators": 2,

    "original_error_models_reused": model_count,

    "evaluated_prediction_records": len(evaluated),

    "error_probability_scores": len(evaluated) * 2,

    "B02_score_reproductions": len(reproductions),

    "maximum_B02_score_difference": max(

        row["maximum_absolute_difference"]

        for row in reproductions
    ),

    "prediction_lock_sha256": lock_hash,

    "bootstrap_replicates": N_BOOTSTRAP,

    "bootstrap_seed": SEED,

    "bootstrap_profiles": len(bootstrap_profiles),

    "bootstrap_multiplicity_adjusted": False,

    "bootstrap_conditional_on_fitted_models": True,

    "gold_loaded_after_prediction_lock": True,

    "gold_operational_inputs": False,

    "additional_model_training": False,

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

manifest_path = (

    V / "07A_traditional_downstream_manifest.json"
)

save_json(

    manifest_path,

    manifest
)


# ============================================================
# 17. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("07A | FINAL TRADITIONAL DOWNSTREAM SUMMARY")
print("=" * 72)

print("Traditional classifier configurations: 4")
print("Original error models reused         : 24")
print("Held-out requirements                : 1726")
print(f"Evaluated prediction records         : {len(evaluated)}")
print(f"Error probability scores             : {len(evaluated) * 2}")
print("Original B02 score reproductions     : 6/6")

print(

    "Maximum B02 reproduction difference : "

    f"{manifest['maximum_B02_score_difference']:.3e}"
)

print(f"Error detection profiles             : {len(performance)}")
print(f"Matched comparison profiles          : {len(comparisons)}")
print(f"Bootstrap profiles                   : {len(bootstrap_profiles)}")
print(f"Bootstrap replicates                 : {N_BOOTSTRAP}")
print("Publication figures                  : 2")
print(f"Validation checks                    : {len(CHECKS)}")
print("Failed validation checks             : 0")

print("\nPOOLED ERROR DETECTION PERFORMANCE")

print(

    comparisons.loc[

        comparisons["scope"].eq("POOLED")

    ].to_string(index=False)
)

print("\nNONEMPTY PREDICTION ERROR DETECTION")

print(

    comparisons.loc[

        comparisons["scope"].eq("NONEMPTY")

    ].to_string(index=False)
)

print("\nPAIRED EXPLORATORY AP INTERVALS")

print(

    bootstrap_profiles[[

        "configuration",

        "scope",

        "point_estimate",

        "ci95_lower",

        "ci95_upper",

        "valid_replicates"

    ]].to_string(index=False)
)

print("\nRESEARCH STATUS")
print("Traditional downstream inference : COMPLETED")
print("Original error estimators         : REUSED")
print("Original B02 score reproduction  : PASS")
print("Defect-informed error evaluation  : COMPLETED")
print("Additional model training         : NO")
print("Contextual cross-fitting          : PENDING")
print("Original Phase 10 conclusions     : PRESERVED")
print("Research role                     : EXPLORATORY")
print("Frozen artifacts modified         : NO")

print("\nPREDICTION LOCK CHECKSUM")
print(lock_hash)

print("\nMANIFEST CHECKSUM")
print(sha256(manifest_path))

print("\n" + "=" * 72)
print("07A | TRADITIONAL DOWNSTREAM EVALUATION COMPLETED")
print("=" * 72)
