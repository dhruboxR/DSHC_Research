from pathlib import Path
from datetime import datetime, timezone

import hashlib
import json
import sys
import time
import warnings
import gc

import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.exceptions import ConvergenceWarning


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path.cwd()

WORK = ROOT / "experiments/research_extension"

BASE = ROOT / "experiments/baselines"

V = WORK / "outputs/validated"

TABLES = WORK / "outputs/tables"

DEVELOPMENT = (
    WORK / "outputs/embeddings/contextual/development"
)

PREDICTIONS = (
    WORK / "outputs/predictions/contextual/development_oof"
)

MODELS = (
    WORK / "models/contextual_crossfit"
)

FOLDS = [1, 2, 3]

WEIGHTINGS = [
    "UNWEIGHTED",
    "BALANCED"
]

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

CONFIGURATIONS = {
    "UNWEIGHTED": [
        "X06_U05",
        "X06_UT"
    ],

    "BALANCED": [
        "X06_B05",
        "X06_BT"
    ]
}

CHECKS = []

SOURCES = {}

SAVED = []

FIT_COUNT = 0

BINARY_COUNT = 0

CONVERGENCE_COUNT = 0

START = time.perf_counter()


# ============================================================
# 2. CHECKSUM ANCHORS
# ============================================================

ANCHORS = {

    V / "06A_contextual_encoder_preflight_manifest.json":

        "5cd9814a25d9e3aebb5fc441cef3e57ca"
        "1e6be80a6c38f3a460adb9861a728fe",

    V / "06B_development_embedding_lock.json":

        "fdf384331380bccea3d784fc2baacb45"
        "c85470fb04032c10ddd742a7bced35ff",

    V / "06C_contextual_classifier_training_lock.json":

        "fb06966ee2504baed3a640d6f14f43e49"
        "f7c253025651d6c1c4e3e7b6ad3d6cd",

    V / "06C_contextual_classifier_training_manifest.json":

        "012023f1ddc27c7f7ee73d737c042867"
        "bd148de2dfc0ad751ccf3d5d783a56bb",

    V / "06CA_artifact_reconciliation.json":

        "6fed0cc76ce77b103d2f55bf013b5ae0"
        "cf72a91812fb76790ecceefa9715ca78",

    V / "07A_traditional_downstream_manifest.json":

        "07cf8ad2850cf93109aefbaf22143b18"
        "45c0387dcf5032b921e50b3f330605c9"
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
        f"Unique registered source: {relative(path)}",
        len(expected) == 1
    )

    register(path)

    check(
        f"Source checksum: {relative(path)}",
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
print("07B | CONTEXTUAL DEVELOPMENT CROSS-FITTING")
print("=" * 72)


# ============================================================
# 4. OUTPUT PROTECTION
# ============================================================

for directory in [
    V,
    TABLES,
    PREDICTIONS,
    MODELS
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    check(
        f"No previous 07B artifacts: {directory.name}",

        not any(directory.rglob("07B_*"))
    )


# ============================================================
# 5. INHERITED PROVENANCE
# ============================================================

documents = {}

inventories = {}

for path, expected in ANCHORS.items():

    register(path)

    check(
        f"Original manifest checksum: {path.name}",
        SOURCES[relative(path)] == expected
    )

    document = read_json(path)

    documents[path.name] = document

    inventories[path.name] = inventory_from(
        document
    )

embedding_inventory = inventories[
    "06B_development_embedding_lock.json"
]

training_inventory = inventories[
    "06C_contextual_classifier_training_manifest.json"
]

model_inventory = inventories[
    "06C_contextual_classifier_training_lock.json"
]

preflight_inventory = inventories[
    "06A_contextual_encoder_preflight_manifest.json"
]

reconciliation_inventory = inventories[
    "06CA_artifact_reconciliation.json"
]

contract = read_json(

    verified_source(

        WORK / "configs/06A_contextual_encoder_contract.json",

        [
            training_inventory,
            preflight_inventory,
            reconciliation_inventory
        ]
    )
)

training_lock = documents[
    "06C_contextual_classifier_training_lock.json"
]

check(
    "Original contextual training lock",

    training_lock["status"]
    == "CONTEXTUAL_CLASSIFIERS_LOCKED"
)

check(
    "Traditional downstream evaluation completed",

    documents[
        "07A_traditional_downstream_manifest.json"
    ]["failed_validation_checks"] == 0
)

GRID = [
    float(value)
    for value in contract["threshold_grid"]
]

PRIORITY = [
    float(value)
    for value in contract["threshold_priority"]
]

TIE_TOLERANCE = float(
    contract["threshold_tie_tolerance"]
)

DIMENSIONS = int(
    contract["embedding_dimensions"]
)

REVISION = contract["checkpoint_revision"]

check(
    "Original contextual protocol preserved",

    DIMENSIONS == 768

    and contract["regularization_C"] == 10.0

    and contract["encoder_trainable"] is False

    and len(GRID) == 17

    and set(GRID) == set(PRIORITY)
)

print("\nInherited contextual protocol: PASS")
print("Traditional downstream provenance: PASS")


# ============================================================
# 6. VERIFIED DEVELOPMENT LOADER
# ============================================================

for name in [

    "dshc_dataset_loader.py",

    "dshc_training_preprocessing.py"
]:

    verified_source(

        BASE / "scripts" / name,

        [
            training_inventory,
            reconciliation_inventory
        ]
    )

sys.path.insert(
    0,
    str(BASE / "scripts")
)

from dshc_dataset_loader import FrozenDatasetLoader

from dshc_training_preprocessing import (
    training_target_profile
)

loader = FrozenDatasetLoader()

TARGETS = list(
    loader.classification_columns
)

check(
    "Original hierarchical target schema",
    len(TARGETS) == 49
)

print("Frozen development loader: VERIFIED")


# ============================================================
# 7. REUSE LOCKED DEVELOPMENT EMBEDDINGS
# ============================================================

embedding_data = {}

for fold in FOLDS:

    embedding_path = verified_source(

        DEVELOPMENT /
        f"06B_contextual_embeddings_outer_{fold:02d}.npy",

        [embedding_inventory]
    )

    metadata_path = verified_source(

        DEVELOPMENT /
        f"06B_contextual_metadata_outer_{fold:02d}.csv",

        [embedding_inventory]
    )

    x = np.load(

        embedding_path,

        allow_pickle=False
    )

    meta = read_csv(metadata_path)

    check(
        f"Fold {fold} | Original embedding shape",

        x.shape == (
            EXPECTED_TRAIN[fold],
            DIMENSIONS
        )
    )

    check(
        f"Fold {fold} | Original embedding dtype",

        x.dtype == np.float32
    )

    check(
        f"Fold {fold} | Finite embeddings",

        np.isfinite(x).all()
    )

    check(
        f"Fold {fold} | L2 normalized embeddings",

        np.allclose(

            np.linalg.norm(x, axis=1),

            1.0,

            atol=1e-5,

            rtol=0
        )
    )

    check(
        f"Fold {fold} | Metadata alignment",

        len(meta) == len(x)

        and meta["requirementID"].is_unique

        and np.array_equal(

            meta["embedding_row"].to_numpy(dtype=int),

            np.arange(len(meta))
        )
    )

    development = loader.load(

        outer_fold=fold,

        stage="outer",

        role="train",

        population="primary",

        task="classification"
    )

    check(
        f"Fold {fold} | Exact development membership",

        meta[IDENTITY].sort_values(
            "requirementID"
        ).reset_index(drop=True).equals(

            development.metadata[
                IDENTITY
            ].sort_values(
                "requirementID"
            ).reset_index(drop=True)
        )
    )

    embedding_data[fold] = {

        "x": x,

        "metadata": meta.set_index(
            "requirementID"
        ),

        "development_ids": set(
            development.metadata["requirementID"]
        )
    }

    print(
        f"Fold {fold} | "
        f"Development embeddings={len(x)} | PASS"
    )


def features_for(batch, fold):

    item = embedding_data[fold]

    ids = batch.metadata[
        "requirementID"
    ].tolist()

    check(
        "Requested records inside development",

        set(ids) <= item["development_ids"]
    )

    selected = item[
        "metadata"
    ].loc[ids]

    check(
        "Embedding project and component alignment",

        np.array_equal(

            selected[
                ["projectID", "leakage_group"]
            ].to_numpy(),

            batch.metadata[
                ["projectID", "leakage_group"]
            ].to_numpy()
        )
    )

    indices = selected[
        "embedding_row"
    ].to_numpy(dtype=int)

    return item["x"][indices]


# ============================================================
# 8. RECOVER FIXED CLASSIFIER PARAMETERS
# ============================================================

templates = {}

for fold in FOLDS:

    for weighting in WEIGHTINGS:

        path = verified_source(

            WORK / "models/contextual_classification"

            / weighting

            / f"06C_{weighting}_outer_{fold:02d}.joblib",

            [model_inventory, training_inventory]
        )

        original = joblib.load(path)

        check(
            "Original classifier bundle identity",

            original["outer_fold"] == fold

            and original["weighting"] == weighting

            and original["checkpoint_revision"] == REVISION
        )

        check(
            "Original target ordering",

            list(original["target_names"]) == TARGETS
        )

        estimators = list(
            original["models"].values()
        )

        check(
            "Original trainable models available",

            len(estimators) > 0
        )

        params = estimators[0].get_params()

        expected_weight = (

            None

            if weighting == "UNWEIGHTED"

            else "balanced"
        )

        check(
            "Contract classifier parameters",

            params["C"] == 10.0

            and params["solver"] == contract["solver"]

            and params["class_weight"] == expected_weight

            and params["max_iter"] == contract["max_iter"]

            and params["random_state"]
            == contract["classifier_random_state"]
        )

        check(
            "Consistent original classifier hyperparameters",

            all(

                model.get_params() == params

                for model in estimators
            )
        )

        # Clone creates a new unfitted estimator.
        # No coefficients or fitted states are reused.

        template = clone(
            estimators[0]
        )

        check(
            "Unfitted classifier template",

            not hasattr(template, "coef_")
        )

        templates[
            (fold, weighting)
        ] = template

        del original, estimators

print("\nFixed contextual classifier parameters: VERIFIED")


# ============================================================
# 9. DEVELOPMENT PARTITION GUARDS
# ============================================================

def validate_pair(fit, holdout, expected_ids):

    fit_ids = set(
        fit.metadata["requirementID"]
    )

    holdout_ids = set(
        holdout.metadata["requirementID"]
    )

    check(
        "Partition coverage",

        fit_ids | holdout_ids == expected_ids
    )

    for column in IDENTITY:

        check(
            f"Partition isolation: {column}",

            set(fit.metadata[column]).isdisjoint(

                holdout.metadata[column]
            )
        )

    check(
        "Fit and holdout target dimensions",

        list(fit.targets.columns) == TARGETS

        and list(holdout.targets.columns) == TARGETS
    )


# ============================================================
# 10. CONTEXTUAL CLASSIFIER FITTING
# ============================================================

def fit_contextual(batch, fold, weighting):

    global FIT_COUNT

    global BINARY_COUNT

    global CONVERGENCE_COUNT

    batch.require_fit()

    x = features_for(batch, fold)

    y = batch.targets.to_numpy(
        dtype=int
    )

    check(
        "Binary development targets",

        np.isin(y, [0, 1]).all()
    )

    profile = training_target_profile(batch)

    trainable = profile[
        "trainable"
    ].to_numpy(dtype=bool)

    prevalence = profile[
        "training_prevalence"
    ].to_numpy(dtype=float)

    check(
        "Training support dimensions",

        trainable.shape == (49,)

        and prevalence.shape == (49,)
    )

    check(
        "Training prevalence reproduction",

        np.allclose(

            prevalence,

            y.mean(axis=0),

            atol=1e-12,

            rtol=0
        )
    )

    models = {}

    convergence_warnings = []

    FIT_COUNT += 1

    for j in np.flatnonzero(trainable):

        estimator = clone(

            templates[
                (fold, weighting)
            ]
        )

        with warnings.catch_warnings(
            record=True
        ) as captured:

            warnings.simplefilter(
                "always",
                ConvergenceWarning
            )

            estimator.fit(
                x,
                y[:, j]
            )

        for warning in captured:

            if issubclass(

                warning.category,

                ConvergenceWarning
            ):

                convergence_warnings.append(

                    TARGETS[j]
                )

        check(
            "Binary classifier class ordering",

            list(estimator.classes_) == [0, 1]
        )

        models[int(j)] = estimator

        BINARY_COUNT += 1

    CONVERGENCE_COUNT += len(
        convergence_warnings
    )

    check(
        "Exact training support",

        set(models) == set(
            np.flatnonzero(trainable)
        )
    )

    return {

        "outer_fold": fold,

        "crossfit_fold": batch.crossfit_fold,

        "weighting": weighting,

        "selected_C": 10.0,

        "checkpoint_revision": REVISION,

        "encoder_trainable": False,

        "embedding_dimensions": DIMENSIONS,

        "target_names": TARGETS,

        "profile": profile,

        "trainable": trainable,

        "training_prevalence": prevalence,

        "models": models,

        "training_records": len(y),

        "training_metadata": batch.metadata.copy(),

        "fit_role": batch.role,

        "convergence_warnings": convergence_warnings,

        "analysis_role": "EXPLORATORY"
    }


def numerical_predict(bundle, x):

    prevalence = bundle[
        "training_prevalence"
    ]

    trainable = bundle["trainable"]

    probability = np.tile(

        prevalence,

        (len(x), 1)
    )

    for j in np.flatnonzero(trainable):

        probability[:, j] = (

            bundle["models"][int(j)]

            .predict_proba(x)[:, 1]
        )

    check(
        "Numerical prediction dimensions",

        probability.shape == (
            len(x),
            49
        )
    )

    check(
        "Valid numerical prediction probabilities",

        np.isfinite(probability).all()

        and (
            (probability >= 0)

            & (probability <= 1)
        ).all()
    )

    return probability


# ============================================================
# 11. NESTED DEVELOPMENT THRESHOLD SELECTION
# ============================================================

tuning_records = []

selected_records = []

fit_profiles = []

pending_models = []

prediction_frames = []

for fold in FOLDS:

    development_ids = embedding_data[
        fold
    ]["development_ids"]

    completed_holdout_ids = set()

    outer_predictions = []

    for crossfit in FOLDS:

        crossfit_fit = loader.load(

            outer_fold=fold,

            stage="crossfit",

            role="crossfit_fit",

            population="primary",

            task="classification",

            crossfit_fold=crossfit
        )

        crossfit_holdout = loader.load(

            outer_fold=fold,

            stage="crossfit",

            role="crossfit_holdout",

            population="primary",

            task="classification",

            crossfit_fold=crossfit
        )

        validate_pair(

            crossfit_fit,

            crossfit_holdout,

            development_ids
        )

        fit_ids = set(

            crossfit_fit.metadata["requirementID"]
        )

        holdout_ids = set(

            crossfit_holdout.metadata["requirementID"]
        )

        check(
            "Unique crossfit holdout membership",

            completed_holdout_ids.isdisjoint(
                holdout_ids
            )
        )

        completed_holdout_ids.update(
            holdout_ids
        )

        scores = {

            weighting: {

                threshold: []

                for threshold in GRID
            }

            for weighting in WEIGHTINGS
        }

        seen_tuning_validation = set()

        # Thresholds are selected exclusively from
        # nested splits of the corresponding crossfit fit.

        for tuning in FOLDS:

            fit = loader.load(

                outer_fold=fold,

                stage="nested_tuning",

                role="tuning_fit",

                population="primary",

                task="classification",

                crossfit_fold=crossfit,

                tuning_fold=tuning
            )

            validation = loader.load(

                outer_fold=fold,

                stage="nested_tuning",

                role="tuning_validation",

                population="primary",

                task="classification",

                crossfit_fold=crossfit,

                tuning_fold=tuning
            )

            validate_pair(

                fit,

                validation,

                fit_ids
            )

            validation_ids = set(

                validation.metadata["requirementID"]
            )

            check(
                "Nested validation membership unique",

                seen_tuning_validation.isdisjoint(

                    validation_ids
                )
            )

            seen_tuning_validation.update(
                validation_ids
            )

            check(
                "No crossfit holdout in nested tuning",

                holdout_ids.isdisjoint(

                    set(fit.metadata["requirementID"])

                    | validation_ids
                )
            )

            x_validation = features_for(

                validation,

                fold
            )

            y_validation = validation.targets.to_numpy(

                dtype=int

            )[:, 9:]

            for weighting in WEIGHTINGS:

                bundle = fit_contextual(

                    fit,

                    fold,

                    weighting
                )

                probability = numerical_predict(

                    bundle,

                    x_validation
                )[:, 9:]

                for threshold in GRID:

                    prediction = (

                        probability >= threshold

                    ).astype(int)

                    score = float(

                        f1_score(

                            y_validation,

                            prediction,

                            average="micro",

                            zero_division=0
                        )
                    )

                    scores[weighting][threshold].append(
                        score
                    )

                    tuning_records.append({

                        "outer_fold": fold,

                        "crossfit_fold": crossfit,

                        "tuning_fold": tuning,

                        "weighting": weighting,

                        "selected_C": 10.0,

                        "threshold": threshold,

                        "child_micro_f1": score,

                        "fit_records": fit.size,

                        "validation_records": validation.size
                    })

                print(

                    f"Outer {fold} / "

                    f"Crossfit {crossfit} / "

                    f"Tuning {tuning} / "

                    f"{weighting} | PASS"
                )

                del bundle, probability

        check(
            "Complete nested validation population",

            seen_tuning_validation == fit_ids
        )

        # ====================================================
        # 12. OUT-OF-FOLD PREDICTION GENERATION
        # ====================================================

        x_holdout = features_for(

            crossfit_holdout,

            fold
        )

        for weighting in WEIGHTINGS:

            means = {

                threshold: float(
                    np.mean(values)
                )

                for threshold, values

                in scores[weighting].items()
            }

            check(
                "Three nested scores per threshold",

                all(

                    len(values) == 3

                    for values in scores[
                        weighting
                    ].values()
                )
            )

            maximum = max(
                means.values()
            )

            selected = next(

                threshold

                for threshold in PRIORITY

                if maximum - means[threshold]
                <= TIE_TOLERANCE
            )

            selected_records.append({

                "outer_fold": fold,

                "crossfit_fold": crossfit,

                "weighting": weighting,

                "selected_C": 10.0,

                "selected_threshold": selected,

                "mean_child_micro_f1": means[selected],

                "fixed_05_mean_child_micro_f1": means[0.5],

                "threshold_tuning_gain":

                    means[selected] - means[0.5]
            })

            bundle = fit_contextual(

                crossfit_fit,

                fold,

                weighting
            )

            bundle[
                "selected_threshold"
            ] = selected

            probability = numerical_predict(

                bundle,

                x_holdout
            )

            fit_profiles.append({

                "outer_fold": fold,

                "crossfit_fold": crossfit,

                "weighting": weighting,

                "training_records": crossfit_fit.size,

                "holdout_records": crossfit_holdout.size,

                "trainable_targets": int(

                    bundle["trainable"].sum()
                ),

                "constant_targets": int(

                    (~bundle["trainable"]).sum()
                ),

                "convergence_warnings": len(

                    bundle["convergence_warnings"]
                ),

                "selected_threshold": selected
            })

            pending_models.append({

                "bundle": bundle,

                "holdout_x": x_holdout,

                "probability": probability,

                "outer_fold": fold,

                "crossfit_fold": crossfit,

                "weighting": weighting
            })

            fixed, tuned = CONFIGURATIONS[
                weighting
            ]

            for configuration, threshold in [

                (fixed, 0.5),

                (tuned, selected)
            ]:

                binary = (

                    probability >= threshold

                ).astype(int)

                output = {

                    column: crossfit_holdout.metadata[
                        column
                    ].to_numpy()

                    for column in IDENTITY
                }

                output.update({

                    "outer_fold": fold,

                    "crossfit_fold": crossfit,

                    "role": "development_oof",

                    "partition_role": "crossfit_holdout",

                    "configuration": configuration,

                    "weighting": weighting,

                    "selected_C": 10.0,

                    "classification_threshold": threshold,

                    "analysis_role": "EXPLORATORY"
                })

                for j, label in enumerate(TARGETS):

                    output[f"prob__{label}"] = (

                        probability[:, j]
                    )

                    output[f"pred__{label}"] = (

                        binary[:, j]
                    )

                    output[f"trainable__{label}"] = int(

                        bundle["trainable"][j]
                    )

                    output[f"prevalence__{label}"] = float(

                        bundle["training_prevalence"][j]
                    )

                frame = pd.DataFrame(output)

                check(
                    "No gold columns in OOF predictions",

                    not any(

                        column.startswith("gold__")

                        for column in frame.columns
                    )
                )

                outer_predictions.append(frame)

            print(

                f"OOF | Outer {fold} / "

                f"Crossfit {crossfit} / {weighting} | "

                f"Threshold={selected:.2f} | "

                f"Records={crossfit_holdout.size} | PASS"
            )

        gc.collect()

    check(
        f"Fold {fold} | Complete development OOF coverage",

        completed_holdout_ids == development_ids
    )

    combined = pd.concat(

        outer_predictions,

        ignore_index=True
    )

    check(
        f"Fold {fold} | Four complete configurations",

        len(combined)

        == EXPECTED_TRAIN[fold] * 4
    )

    check(
        "Unique OOF configuration and requirement",

        not combined.duplicated(

            subset=[

                "configuration",

                "requirementID"
            ]

        ).any()
    )

    prediction_frames.append({

        "outer_fold": fold,

        "predictions": combined
    })


# ============================================================
# 13. COMPLETE EXPERIMENT VALIDATION
# ============================================================

check(
    "72 total classifier fits",

    FIT_COUNT == 72
)

check(
    "918 nested threshold evaluations",

    len(tuning_records) == 918
)

check(
    "18 selected nested thresholds",

    len(selected_records) == 18
)

check(
    "18 crossfit model bundles",

    len(pending_models) == 18
)

total_records = sum(

    len(item["predictions"])

    for item in prediction_frames
)

check(
    "10,292 complete development prediction records",

    total_records == 10292
)

print("\nAll contextual cross-fitting jobs completed.")


# ============================================================
# 14. SERIALIZE AND VERIFY CROSSFIT MODELS
# ============================================================

model_register = []

for item in pending_models:

    fold = item["outer_fold"]

    crossfit = item["crossfit_fold"]

    weighting = item["weighting"]

    directory = MODELS / weighting

    directory.mkdir(

        parents=True,

        exist_ok=True
    )

    path = directory / (

        f"07B_{weighting}_outer_{fold:02d}_"

        f"crossfit_{crossfit:02d}.joblib"
    )

    check(
        "Crossfit model output not previously saved",

        not path.exists()
    )

    with path.open("xb") as handle:

        joblib.dump(

            item["bundle"],

            handle,

            compress=3
        )

    SAVED.append(path)

    restored = joblib.load(path)

    reproduced = numerical_predict(

        restored,

        item["holdout_x"]
    )

    difference = float(

        np.max(

            np.abs(

                reproduced

                - item["probability"]
            )
        )
    )

    check(
        "Crossfit model serialization reproduction",

        difference <= 1e-12
    )

    model_register.append({

        "outer_fold": fold,

        "crossfit_fold": crossfit,

        "weighting": weighting,

        "training_records":

            restored["training_records"],

        "selected_threshold":

            restored["selected_threshold"],

        "model_path": relative(path),

        "model_sha256": sha256(path),

        "maximum_reproduction_difference": difference,

        "serialization_reproduced": True
    })

    del restored, reproduced


# ============================================================
# 15. EXPORT LOCKED OOF PREDICTIONS
# ============================================================

prediction_artifacts = []

for item in prediction_frames:

    fold = item["outer_fold"]

    path = PREDICTIONS / (

        f"07B_contextual_oof_predictions_outer_{fold:02d}.csv"
    )

    save_csv(

        path,

        item["predictions"]
    )

    prediction_artifacts.append({

        "path": relative(path),

        "sha256": sha256(path),

        "outer_fold": fold,

        "records": len(item["predictions"])
    })

    print(

        f"Fold {fold} | "

        f"Locked OOF records={len(item['predictions'])}"
    )

tables = {

    TABLES / "07B_nested_threshold_tuning_results.csv":

        pd.DataFrame(tuning_records),

    TABLES / "07B_selected_nested_thresholds.csv":

        pd.DataFrame(selected_records),

    TABLES / "07B_crossfit_model_profiles.csv":

        pd.DataFrame(fit_profiles),

    TABLES / "07B_crossfit_model_register.csv":

        pd.DataFrame(model_register)
}

for path, frame in tables.items():

    save_csv(path, frame)

for name, digest in SOURCES.items():

    check(
        f"Inherited source preserved: {name}",

        sha256(Path(name).resolve()) == digest
    )

prediction_lock = {

    "research_name": "DSHC",

    "phase": 11,

    "script": "07B",

    "status": "CONTEXTUAL_DEVELOPMENT_OOF_LOCKED",

    "analysis_role": "EXPLORATORY",

    "checkpoint_revision": REVISION,

    "completed_outer_folds": FOLDS,

    "crossfit_folds_per_outer": 3,

    "development_slots": 2573,

    "classifier_configurations": 4,

    "prediction_records": total_records,

    "nested_tuning_fits": 54,

    "crossfit_refits": 18,

    "serialized_crossfit_models": 18,

    "nested_threshold_selection": True,

    "crossfit_holdout_used_for_own_training": False,

    "outer_test_used_for_training": False,

    "calibration_used_for_training": False,

    "encoder_trainable": False,

    "original_primary_classifier_changed": False,

    "exported_artifacts": [

        {

            "path": relative(path),

            "sha256": sha256(path)
        }

        for path in SAVED
    ]
}

lock_path = (

    V / "07B_contextual_oof_prediction_lock.json"
)

save_json(

    lock_path,

    prediction_lock
)

save_csv(

    V / "07B_crossfitting_validation_checks.csv",

    pd.DataFrame(CHECKS)
)

manifest = {

    "research_name": "DSHC",

    "phase": 11,

    "script": "07B",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "analysis_role": "EXPLORATORY",

    "development_slots": 2573,

    "classifier_configurations": 4,

    "embedding_dimensions": DIMENSIONS,

    "classifier_fits": FIT_COUNT,

    "nested_tuning_fits": 54,

    "crossfit_refits": 18,

    "binary_logistic_fits": BINARY_COUNT,

    "threshold_evaluations": len(tuning_records),

    "selected_thresholds": len(selected_records),

    "serialized_crossfit_models": len(model_register),

    "prediction_records": total_records,

    "convergence_warnings": CONVERGENCE_COUNT,

    "prediction_lock_sha256": sha256(lock_path),

    "additional_encoder_training": False,

    "outer_test_used_for_training": False,

    "calibration_used_for_training": False,

    "primary_classifier_changed": False,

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

    V / "07B_contextual_development_crossfitting_manifest.json"
)

save_json(

    manifest_path,

    manifest
)


# ============================================================
# 16. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("07B | FINAL CONTEXTUAL CROSS-FITTING SUMMARY")
print("=" * 72)

print("Outer folds completed         : 3")
print("Crossfit partitions           : 9")
print("Development slots             : 2573")
print("Embedding dimensions          : 768")
print("Classifier configurations     : 4")
print("Nested tuning fits            : 54")
print("Crossfit refits               : 18")
print(f"Total classifier fits         : {FIT_COUNT}")
print(f"Binary logistic fits          : {BINARY_COUNT}")
print(f"Threshold evaluations         : {len(tuning_records)}")
print(f"Selected thresholds           : {len(selected_records)}")
print(f"Serialized crossfit models    : {len(model_register)}")
print(f"Locked OOF prediction records : {total_records}")
print(f"Convergence warnings          : {CONVERGENCE_COUNT}")
print(f"Validation checks             : {len(CHECKS)}")
print("Failed validation checks      : 0")

print("\nSELECTED CONTEXTUAL CROSSFIT THRESHOLDS")

print(

    pd.DataFrame(

        selected_records

    ).to_string(index=False)
)

print("\nCROSSFIT MODEL PROFILES")

print(

    pd.DataFrame(

        fit_profiles

    ).to_string(index=False)
)

print("\nRESEARCH STATUS")
print("Contextual cross-fitting       : COMPLETED")
print("Nested threshold tuning        : COMPLETED")
print("Development OOF predictions    : LOCKED")
print("Frozen contextual encoder      : PRESERVED")
print("Outer test used for training   : NO")
print("Calibration used for training  : NO")
print("Operational feature generation : PENDING")
print("Original Phase 10 conclusions  : PRESERVED")
print("Research role                  : EXPLORATORY")
print("Frozen artifacts modified      : NO")

print("\nPREDICTION LOCK CHECKSUM")

print(
    sha256(lock_path)
)

print("\nMANIFEST CHECKSUM")

print(
    sha256(manifest_path)
)

print("\n" + "=" * 72)
print("07B | CONTEXTUAL DEVELOPMENT CROSS-FITTING COMPLETED")
print("=" * 72)
