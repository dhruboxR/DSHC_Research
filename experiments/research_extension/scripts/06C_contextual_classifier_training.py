from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

import hashlib
import json
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score

from threadpoolctl import threadpool_limits


# ============================================================
# 06C | CONTEXTUAL CLASSIFIER TRAINING AND TUNING
# ============================================================

ROOT = Path.cwd()

WORK = ROOT / "experiments/research_extension"
BASE = ROOT / "experiments/baselines"

T = WORK / "outputs/tables"
V = WORK / "outputs/validated"
C = WORK / "configs"

E = WORK / "outputs/embeddings/contextual/development"

M = WORK / "models/contextual_classification"

for directory in [T, V, M]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

FOLDS = {
    1: 860,
    2: 934,
    3: 779
}

WEIGHTS = {
    "UNWEIGHTED": None,
    "BALANCED": "balanced"
}

META = [
    "requirementID",
    "projectID",
    "leakage_group"
]

CHECKS = []
SOURCES = {}
SAVED = []

TUNING_FITS = 0
FINAL_FITS = 0
BINARY_FITS = 0

START = perf_counter()

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("06C | CONTEXTUAL CLASSIFIER TRAINING AND TUNING")
print("=" * 72)


# ============================================================
# 1. Integrity utilities
# ============================================================

def sha256(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):

            h.update(chunk)

    return h.hexdigest()


def resolve(path):

    path = Path(path)

    if not path.is_absolute():
        path = ROOT / path

    return path.resolve()


def relative(path):

    return str(
        Path(path).resolve().relative_to(ROOT.resolve())
    )


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed
    })

    if not passed:

        raise RuntimeError(name)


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
        **kwargs
    )


def register(path):

    path = resolve(path)

    check(
        f"Source exists: {relative(path)}",
        path.is_file()
    )

    SOURCES[relative(path)] = sha256(path)

    return path


def save_csv(path, frame):

    frame.to_csv(
        path,
        index=False
    )

    SAVED.append(path)


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2
        ) + "\n"
    )

    SAVED.append(path)


def inventory_from(document):

    inventory = {}

    def walk(value):

        if isinstance(value, dict):

            if (
                isinstance(value.get("path"), str)
                and isinstance(value.get("sha256"), str)
            ):

                inventory[
                    resolve(value["path"])
                ] = value["sha256"]

            for key, item in value.items():

                if (
                    isinstance(item, str)
                    and len(item) == 64
                    and key.startswith(
                        ("experiments/", "dataset/")
                    )
                ):

                    inventory[
                        resolve(key)
                    ] = item

                elif isinstance(item, (dict, list)):

                    walk(item)

        elif isinstance(value, list):

            for item in value:
                walk(item)

    walk(document)

    return inventory


def verify_manifest(path, expected):

    register(path)

    check(
        f"Manifest checksum: {path.name}",
        sha256(path) == expected
    )

    document = read_json(path)

    inventory = inventory_from(
        document
    )

    check(
        f"Manifest inventory recovered: {path.name}",
        len(inventory) > 0
    )

    for artifact, digest in inventory.items():

        check(
            f"Artifact exists: {relative(artifact)}",
            artifact.is_file()
        )

        actual = sha256(artifact)

        if actual != digest:

            reconciliation_path = resolve(
                "experiments/research_extension/outputs/"
                "validated/06CA_artifact_reconciliation.json"
            )

            reconciliation_hash = (
                "6fed0cc76ce77b103d2f55bf013b5ae0"
                "cf72a91812fb76790ecceefa9715ca78"
            )

            check(
                "Reconciliation record checksum",
                reconciliation_path.is_file()
                and sha256(reconciliation_path)
                == reconciliation_hash
            )

            record = read_json(reconciliation_path)

            check(
                "Provenance reconciliation completed",
                record["status"] == "RECONCILED"
                and record["failed_validation_checks"] == 0
                and record["original_prediction_lock_preserved"]
                and record["original_embedding_lock_preserved"]
                and not record["historical_manifests_modified"]
                and not record["frozen_artifacts_modified"]
            )

            check(
                "Exact historical reference reconciliation",
                any(
                    entry["source_manifest"] == path.name
                    and entry["artifact"] == relative(artifact)
                    and entry["original_sha256"] == digest
                    and entry["current_sha256"] == actual

                    for entry in record["reconciled_references"]
                )
            )

            check(
                "Exact regenerated 05B manifest",
                artifact == resolve(record["artifact"])
                and digest == record["original_sha256"]
                and actual == record["current_sha256"]
            )

            for verified_path, verified_hash in (
                record["verified_artifacts"].items()
            ):

                verified_path = resolve(verified_path)

                check(
                    f"Reconciled artifact verified: "
                    f"{relative(verified_path)}",
                    verified_path.is_file()
                    and sha256(verified_path) == verified_hash
                )

            register(reconciliation_path)
            register(artifact)

            inventory[artifact] = actual

            print(
                f"Historical reference reconciled: "
                f"{artifact.name}"
            )

        check(
            f"Artifact verified: {relative(artifact)}",
            sha256(artifact) == inventory[artifact]
        )

    return document, inventory


def verified_source(path, inventories):

    path = resolve(path)

    expected = {
        inventory[path]
        for inventory in inventories
        if path in inventory
    }

    check(
        f"Registered artifact: {relative(path)}",
        len(expected) == 1
    )

    check(
        f"Registered checksum: {relative(path)}",
        path.is_file()
        and sha256(path) == next(iter(expected))
    )

    return register(path)


# ============================================================
# 2. Verify the encoder and embedding locks
# ============================================================

preflight, preflight_inventory = verify_manifest(
    V / "06A_contextual_encoder_preflight_manifest.json",
    "5cd9814a25d9e3aebb5fc441cef3e57ca"
    "1e6be80a6c38f3a460adb9861a728fe"
)

previous, previous_inventory = verify_manifest(
    V / "06B_development_contextual_embedding_manifest.json",
    "f31ae5070afc8b37e488fc73585add0fb"
    "4e838d44941031459c744b0d3437a76"
)

lock, lock_inventory = verify_manifest(
    V / "06B_development_embedding_lock.json",
    "fdf384331380bccea3d784fc2baacb45c"
    "85470fb04032c10ddd742a7bced35ff"
)

_, tuning_inventory = verify_manifest(
    V / "05A_final_refit_threshold_tuning_manifest.json",
    "add12d8cdb3bde8e08640d37982f9bfbd"
    "40be2e1b322c29e7d53cd1012e57cf4"
)

inventories = [
    preflight_inventory,
    previous_inventory,
    lock_inventory,
    tuning_inventory
]

check(
    "Development embeddings locked",
    lock["status"] == "DEVELOPMENT_EMBEDDINGS_LOCKED"
)

check(
    "Original development slots preserved",
    lock["development_slots"] == 2573
)

check(
    "No held-out embedding extraction",
    lock["heldout_embeddings_extracted"]
    is False
)

check(
    "No gold features exported",
    lock["gold_features_exported"]
    is False
)

protocol_path = (
    C / "06A_contextual_encoder_contract.json"
)

verified_source(
    protocol_path,
    [preflight_inventory]
)

protocol = read_json(protocol_path)

check(
    "Frozen encoder protocol",
    protocol["encoder_trainable"] is False
)

DIMENSIONS = int(
    protocol["embedding_dimensions"]
)

SELECTED_C = float(
    protocol["regularization_C"]
)

THRESHOLDS = [
    float(value)
    for value in protocol["threshold_grid"]
]

PRIORITY = [
    float(value)
    for value in protocol["threshold_priority"]
]

TIE_TOLERANCE = float(
    protocol["threshold_tie_tolerance"]
)

check(
    "Registered contextual feature dimensions",
    DIMENSIONS == 768
)

check(
    "Registered regularization",
    SELECTED_C == 10.0
)

check(
    "Original threshold selection specification",
    len(THRESHOLDS) == 17
    and set(THRESHOLDS) == set(PRIORITY)
    and PRIORITY[0] == 0.5
    and TIE_TOLERANCE == 1e-12
)

print("Encoder protocol integrity: PASS")
print("Development embedding lock: PASS")


# ============================================================
# 3. Recover original development utilities
# ============================================================

sys.path.insert(
    0,
    str(BASE / "scripts")
)

for filename in [
    "dshc_dataset_loader.py",
    "dshc_training_preprocessing.py"
]:

    verified_source(
        BASE / "scripts" / filename,
        inventories
    )

from dshc_dataset_loader import FrozenDatasetLoader

from dshc_training_preprocessing import (
    training_target_profile,
    restore_full_probabilities,
    threshold_probabilities
)

loader = FrozenDatasetLoader()

TARGET_NAMES = list(
    loader.classification_columns
)

check(
    "Original hierarchical dimensions",
    len(TARGET_NAMES) == 49
)


# ============================================================
# 4. Recover locked contextual embeddings
# ============================================================

embeddings_by_fold = {}

metadata_by_fold = {}

for fold, expected in FOLDS.items():

    embedding_path = (
        E / f"06B_contextual_embeddings_outer_{fold:02d}.npy"
    )

    metadata_path = (
        E / f"06B_contextual_metadata_outer_{fold:02d}.csv"
    )

    for path in [
        embedding_path,
        metadata_path
    ]:

        verified_source(
            path,
            [lock_inventory]
        )

    matrix = np.load(
        embedding_path,
        allow_pickle=False
    )

    metadata = read_csv(
        metadata_path
    )

    check(
        f"Fold {fold}: locked embedding dimensions",
        matrix.shape == (
            expected,
            DIMENSIONS
        )
    )

    check(
        f"Fold {fold}: embedding precision",
        matrix.dtype == np.float32
    )

    check(
        f"Fold {fold}: finite normalized embeddings",
        np.isfinite(matrix).all()
        and np.allclose(
            np.linalg.norm(matrix, axis=1),
            1.0,
            atol=1e-6,
            rtol=0
        )
    )

    check(
        f"Fold {fold}: locked embedding metadata",
        len(metadata) == expected
        and metadata["requirementID"].is_unique
        and metadata["outer_fold"].eq(fold).all()
        and metadata["role"].eq("train").all()
    )

    check(
        f"Fold {fold}: exact embedding row order",
        np.array_equal(
            metadata["embedding_row"].to_numpy(),
            np.arange(expected)
        )
    )

    embeddings_by_fold[fold] = matrix

    metadata_by_fold[fold] = metadata


def select_features(batch, fold):

    check(
        f"Fold {fold}: permitted contextual batch role",
        batch.role in [
            "train",
            "refit_tuning_fit",
            "refit_tuning_validation"
        ]
    )

    check(
        f"Fold {fold}: primary classification batch",
        batch.outer_fold == fold
        and batch.population == "primary"
        and batch.task == "classification"
    )

    metadata = metadata_by_fold[
        fold
    ].set_index(
        "requirementID",
        drop=False
    )

    wanted = batch.metadata[
        META
    ].astype(str).reset_index(drop=True)

    check(
        f"Fold {fold}: batch identities unique",
        wanted["requirementID"].is_unique
    )

    check(
        f"Fold {fold}: batch within contextual development population",
        set(wanted["requirementID"]).issubset(
            metadata.index
        )
    )

    aligned = metadata.loc[
        wanted["requirementID"].tolist()
    ].reset_index(drop=True)

    check(
        f"Fold {fold}: exact contextual feature alignment",
        aligned[META].astype(str).equals(wanted)
    )

    x = embeddings_by_fold[fold][
        aligned["embedding_row"].to_numpy(dtype=int)
    ]

    check(
        f"Fold {fold}: aligned feature dimensions",
        x.shape == (
            batch.size,
            DIMENSIONS
        )
    )

    return x


# ============================================================
# 5. Contextual logistic classifier implementation
# ============================================================

def fit_contextual(
    batch,
    fold,
    weighting
):

    global BINARY_FITS

    batch.require_fit()

    check(
        f"Fold {fold}/{weighting}: permitted fitting role",
        batch.role in [
            "train",
            "refit_tuning_fit"
        ]
    )

    check(
        f"Fold {fold}/{weighting}: target schema",
        batch.targets.columns.tolist()
        == TARGET_NAMES
    )

    x = select_features(
        batch,
        fold
    )

    y = batch.targets.to_numpy(
        dtype=int
    )

    check(
        "Contextual training targets binary",
        np.isin(y, [0, 1]).all()
    )

    profile = training_target_profile(
        batch
    )

    trainable = profile[
        "trainable"
    ].to_numpy(dtype=bool)

    prevalence = profile[
        "training_prevalence"
    ].to_numpy(dtype=float)

    models = {}
    warning_targets = []

    for j in np.flatnonzero(trainable):

        estimator = LogisticRegression(
            C=SELECTED_C,
            solver="lbfgs",
            l1_ratio=0.0,
            max_iter=2000,
            class_weight=WEIGHTS[weighting],
            random_state=42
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

        BINARY_FITS += 1

        for warning in captured:

            if issubclass(
                warning.category,
                ConvergenceWarning
            ):

                warning_targets.append(
                    TARGET_NAMES[j]
                )

        check(
            f"Contextual binary class ordering: {TARGET_NAMES[j]}",
            np.array_equal(
                estimator.classes_,
                [0, 1]
            )
        )

        check(
            f"Contextual coefficient validity: {TARGET_NAMES[j]}",
            np.isfinite(estimator.coef_).all()
            and np.isfinite(estimator.intercept_).all()
        )

        models[int(j)] = estimator

    return {
        "research_name": "DSHC",
        "outer_fold": fold,
        "weighting": weighting,
        "class_weight": WEIGHTS[weighting],
        "selected_C": SELECTED_C,
        "embedding_dimensions": DIMENSIONS,
        "model_id": protocol["model_id"],
        "checkpoint_revision": protocol[
            "checkpoint_revision"
        ],
        "encoder_trainable": False,
        "target_names": TARGET_NAMES,
        "profile": profile,
        "trainable": trainable,
        "training_prevalence": prevalence,
        "models": models,
        "training_records": batch.size,
        "training_metadata": batch.metadata[
            META
        ].astype(str).reset_index(drop=True),
        "fit_role": batch.role,
        "convergence_warnings": warning_targets,
        "analysis_role": "EXPLORATORY"
    }


def numerical_predict(bundle, x):

    check(
        "Contextual prediction dimensions",
        x.ndim == 2
        and x.shape[1] == DIMENSIONS
        and np.isfinite(x).all()
    )

    indices = np.flatnonzero(
        bundle["trainable"]
    )

    probabilities = np.empty(
        (
            len(x),
            len(indices)
        ),
        dtype=float
    )

    for column, j in enumerate(indices):

        probabilities[:, column] = (
            bundle["models"][int(j)]
            .predict_proba(x)[:, 1]
        )

    full = restore_full_probabilities(
        probabilities,
        bundle["profile"],
        len(x)
    )

    check(
        "Contextual probability restoration",
        full.shape == (
            len(x),
            49
        )
        and np.isfinite(full).all()
        and ((full >= 0) & (full <= 1)).all()
    )

    return full


def validate_tuning_partition(
    fit,
    validation,
    fold
):

    check(
        "Authorized contextual tuning roles",
        fit.role == "refit_tuning_fit"
        and validation.role == "refit_tuning_validation"
    )

    check(
        "Matched contextual outer folds",
        fit.outer_fold == fold
        and validation.outer_fold == fold
    )

    original = metadata_by_fold[fold]

    for column in META:

        a = set(
            fit.metadata[column].astype(str)
        )

        b = set(
            validation.metadata[column].astype(str)
        )

        expected = set(
            original[column].astype(str)
        )

        check(
            f"Fold {fold}: tuning isolation {column}",
            a.isdisjoint(b)
        )

        check(
            f"Fold {fold}: complete development {column}",
            a | b == expected
        )

    check(
        f"Fold {fold}: total tuning population",
        fit.size + validation.size == FOLDS[fold]
    )


# ============================================================
# 6. Development-only threshold tuning
# ============================================================

threshold_rows = []
selection_rows = []
fit_profiles = []
warning_rows = []

with threadpool_limits(limits=1):

    for fold in FOLDS:

        scores = {
            weighting: {
                threshold: []
                for threshold in THRESHOLDS
            }
            for weighting in WEIGHTS
        }

        validation_sets = []

        for tuning in [1, 2, 3]:

            fit = loader.load(
                outer_fold=fold,
                stage="final_refit_tuning",
                role="refit_tuning_fit",
                population="primary",
                task="classification",
                tuning_fold=tuning
            )

            validation = loader.load(
                outer_fold=fold,
                stage="final_refit_tuning",
                role="refit_tuning_validation",
                population="primary",
                task="classification",
                tuning_fold=tuning
            )

            validate_tuning_partition(
                fit,
                validation,
                fold
            )

            validation_sets.append(
                set(
                    validation.metadata[
                        "requirementID"
                    ].astype(str)
                )
            )

            x_validation = select_features(
                validation,
                fold
            )

            y_validation = validation.targets.to_numpy(
                dtype=int
            )

            check(
                f"Fold {fold}: validation target schema",
                validation.targets.columns.tolist()
                == TARGET_NAMES
            )

            for weighting in WEIGHTS:

                started = perf_counter()

                bundle = fit_contextual(
                    fit,
                    fold,
                    weighting
                )

                probabilities = numerical_predict(
                    bundle,
                    x_validation
                )

                TUNING_FITS += 1

                for threshold in THRESHOLDS:

                    prediction = threshold_probabilities(
                        probabilities,
                        threshold
                    )

                    score = float(
                        f1_score(
                            y_validation[:, 9:],
                            prediction[:, 9:],
                            average="micro",
                            zero_division=0
                        )
                    )

                    scores[weighting][
                        threshold
                    ].append(score)

                    threshold_rows.append({
                        "outer_fold": fold,
                        "tuning_fold": tuning,
                        "weighting": weighting,
                        "threshold": threshold,
                        "child_micro_f1": score,
                        "validation_records": (
                            validation.size
                        )
                    })

                fit_profiles.append({
                    "outer_fold": fold,
                    "tuning_fold": tuning,
                    "weighting": weighting,
                    "stage": "FINAL_REFIT_TUNING",
                    "training_records": fit.size,
                    "validation_records": validation.size,
                    "trainable_targets": int(
                        bundle["trainable"].sum()
                    ),
                    "convergence_warnings": len(
                        bundle["convergence_warnings"]
                    ),
                    "execution_seconds": (
                        perf_counter() - started
                    )
                })

                for target in bundle[
                    "convergence_warnings"
                ]:

                    warning_rows.append({
                        "outer_fold": fold,
                        "tuning_fold": tuning,
                        "weighting": weighting,
                        "stage": "FINAL_REFIT_TUNING",
                        "target": target
                    })

                print(
                    f"Outer {fold} / Tuning {tuning} / "
                    f"{weighting} | PASS"
                )

        check(
            f"Fold {fold}: full contextual validation coverage",
            set.union(*validation_sets)
            == set(
                metadata_by_fold[fold][
                    "requirementID"
                ]
            )
        )

        check(
            f"Fold {fold}: unique tuning validation slots",
            sum(
                len(values)
                for values in validation_sets
            ) == FOLDS[fold]
        )

        for weighting in WEIGHTS:

            mean_scores = {}

            for threshold in THRESHOLDS:

                values = scores[weighting][threshold]

                check(
                    f"Fold {fold}/{weighting}/{threshold}: tuning scores complete",
                    len(values) == 3
                    and np.isfinite(values).all()
                )

                mean_scores[threshold] = float(
                    np.mean(values)
                )

            best = max(
                mean_scores.values()
            )

            selected = next(
                threshold
                for threshold in PRIORITY
                if (
                    best - mean_scores[threshold]
                    <= TIE_TOLERANCE
                )
            )

            selection_rows.append({
                "outer_fold": fold,
                "weighting": weighting,
                "selected_C": SELECTED_C,
                "selected_threshold": selected,
                "mean_child_micro_f1": (
                    mean_scores[selected]
                ),
                "maximum_mean_child_micro_f1": best,
                "fixed_05_mean_child_micro_f1": (
                    mean_scores[0.5]
                ),
                "threshold_tuning_gain": (
                    mean_scores[selected]
                    - mean_scores[0.5]
                ),
                "analysis_role": "DEVELOPMENT_ONLY"
            })

            print(
                f"Selected contextual threshold | "
                f"Fold {fold} | {weighting} | "
                f"{selected:.2f}"
            )

check(
    "Eighteen contextual tuning fits completed",
    TUNING_FITS == 18
)

threshold_results = pd.DataFrame(
    threshold_rows
)

selections = pd.DataFrame(
    selection_rows
)

check(
    "Complete contextual threshold evaluation count",
    len(threshold_results) == 306
)

check(
    "Six final contextual thresholds",
    len(selections) == 6
)

check(
    "Selected contextual thresholds registered",
    selections["selected_threshold"].isin(
        THRESHOLDS
    ).all()
)

save_csv(
    T / "06C_contextual_threshold_tuning_results.csv",
    threshold_results
)

save_csv(
    T / "06C_selected_contextual_thresholds.csv",
    selections
)


# ============================================================
# 7. Lock contextual classifier configurations
# ============================================================

configuration_rows = []

for fold in FOLDS:

    part = selections.loc[
        selections["outer_fold"].eq(fold)
    ].set_index("weighting")

    for identity, weighting, threshold in [

        (
            "X06_U05",
            "UNWEIGHTED",
            0.5
        ),

        (
            "X06_B05",
            "BALANCED",
            0.5
        ),

        (
            "X06_UT",
            "UNWEIGHTED",
            float(
                part.loc[
                    "UNWEIGHTED",
                    "selected_threshold"
                ]
            )
        ),

        (
            "X06_BT",
            "BALANCED",
            float(
                part.loc[
                    "BALANCED",
                    "selected_threshold"
                ]
            )
        )

    ]:

        configuration_rows.append({
            "outer_fold": fold,
            "configuration": identity,
            "weighting": weighting,
            "selected_C": SELECTED_C,
            "classification_threshold": threshold,
            "embedding_dimensions": DIMENSIONS,
            "development_records": FOLDS[fold],
            "analysis_role": "EXPLORATORY"
        })

configuration_register = pd.DataFrame(
    configuration_rows
)

check(
    "Twelve contextual classifier configurations",
    len(configuration_register) == 12
)

configuration_path = (
    T / "06C_contextual_classifier_register.csv"
)

save_csv(
    configuration_path,
    configuration_register
)

configuration_hash = sha256(
    configuration_path
)

print("\nContextual thresholds locked.")
print("Starting final development refits...")


# ============================================================
# 8. Final development contextual refits
# ============================================================

model_register = []

with threadpool_limits(limits=1):

    for fold, expected in FOLDS.items():

        development = loader.load(
            outer_fold=fold,
            stage="outer",
            role="train",
            population="primary",
            task="classification"
        )

        check(
            f"Fold {fold}: original final development count",
            development.size == expected
        )

        x_development = select_features(
            development,
            fold
        )

        for weighting in WEIGHTS:

            started = perf_counter()

            bundle = fit_contextual(
                development,
                fold,
                weighting
            )

            FINAL_FITS += 1

            path = (
                M / weighting
                / f"06C_{weighting}_outer_{fold:02d}.joblib"
            )

            path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            joblib.dump(
                bundle,
                path,
                compress=3
            )

            SAVED.append(path)

            restored = joblib.load(path)

            check(
                f"Fold {fold}/{weighting}: restored classifier identity",
                restored["outer_fold"] == fold
                and restored["weighting"] == weighting
                and restored["target_names"] == TARGET_NAMES
                and restored["encoder_trainable"] is False
            )

            # Serialization diagnostic only.
            # No in-sample performance metrics are reported.

            diagnostic = numerical_predict(
                bundle,
                x_development
            )

            reproduced = numerical_predict(
                restored,
                x_development
            )

            check(
                f"Fold {fold}/{weighting}: serialization score reproduction",
                np.array_equal(
                    diagnostic,
                    reproduced
                )
            )

            model_register.append({
                "outer_fold": fold,
                "weighting": weighting,
                "selected_C": SELECTED_C,
                "training_records": development.size,
                "embedding_dimensions": DIMENSIONS,
                "trainable_targets": int(
                    bundle["trainable"].sum()
                ),
                "constant_targets": int(
                    (~bundle["trainable"]).sum()
                ),
                "convergence_warnings": len(
                    bundle["convergence_warnings"]
                ),
                "model_path": relative(path),
                "model_sha256": sha256(path),
                "serialization_reproduced": True
            })

            fit_profiles.append({
                "outer_fold": fold,
                "tuning_fold": None,
                "weighting": weighting,
                "stage": "FINAL_DEVELOPMENT_REFIT",
                "training_records": development.size,
                "validation_records": 0,
                "trainable_targets": int(
                    bundle["trainable"].sum()
                ),
                "convergence_warnings": len(
                    bundle["convergence_warnings"]
                ),
                "execution_seconds": (
                    perf_counter() - started
                )
            })

            for target in bundle[
                "convergence_warnings"
            ]:

                warning_rows.append({
                    "outer_fold": fold,
                    "tuning_fold": None,
                    "weighting": weighting,
                    "stage": "FINAL_DEVELOPMENT_REFIT",
                    "target": target
                })

            print(
                f"Final contextual refit | "
                f"Fold {fold} | {weighting} | PASS"
            )

check(
    "Six final contextual classifier refits",
    FINAL_FITS == 6
    and len(model_register) == 6
)

model_register = pd.DataFrame(
    model_register
)

save_csv(
    T / "06C_contextual_final_model_register.csv",
    model_register
)

save_csv(
    T / "06C_contextual_fit_profiles.csv",
    pd.DataFrame(fit_profiles)
)

save_csv(
    T / "06C_contextual_convergence_warnings.csv",
    pd.DataFrame(
        warning_rows,
        columns=[
            "outer_fold",
            "tuning_fold",
            "weighting",
            "stage",
            "target"
        ]
    )
)


# ============================================================
# 9. Lock finalized contextual classifiers
# ============================================================

lock_path = (
    V / "06C_contextual_classifier_training_lock.json"
)

model_artifacts = [
    {
        "path": row.model_path,
        "sha256": row.model_sha256
    }
    for row in model_register.itertuples()
]

save_json(
    lock_path,
    {
        "research_name": "DSHC",
        "phase": 11,
        "script": "06C",
        "status": "CONTEXTUAL_CLASSIFIERS_LOCKED",
        "analysis_role": "EXPLORATORY",
        "checkpoint_revision": protocol[
            "checkpoint_revision"
        ],
        "embedding_lock_sha256": sha256(
            V / "06B_development_embedding_lock.json"
        ),
        "configuration_register_sha256": (
            configuration_hash
        ),
        "selected_thresholds": 6,
        "classifier_configurations": 12,
        "serialized_classifier_bundles": 6,
        "heldout_embeddings_extracted": False,
        "heldout_predictions_generated": False,
        "exported_artifacts": [
            {
                "path": relative(configuration_path),
                "sha256": configuration_hash
            }
        ] + model_artifacts
    }
)

lock_hash = sha256(lock_path)


# ============================================================
# 10. Verify inherited artifacts preserved
# ============================================================

check(
    "Contextual threshold register unchanged",
    sha256(configuration_path)
    == configuration_hash
)

for item in model_artifacts:

    check(
        f"Final contextual model lock: {item['path']}",
        sha256(
            resolve(item["path"])
        ) == item["sha256"]
    )

for item in lock["exported_artifacts"]:

    check(
        f"Development embedding preserved: {item['path']}",
        sha256(
            resolve(item["path"])
        ) == item["sha256"]
    )

for item in protocol["checkpoint_files"]:

    path = (
        Path(protocol["local_checkpoint_path"])
        / item["filename"]
    )

    check(
        f"Frozen checkpoint preserved: {item['filename']}",
        sha256(path) == item["sha256"]
    )

for path, digest in SOURCES.items():

    check(
        f"Inherited artifact preserved: {path}",
        sha256(ROOT / path) == digest
    )

save_csv(
    V / "06C_contextual_training_validation_checks.csv",
    pd.DataFrame(CHECKS)
)

manifest = {
    "research_name": "DSHC",
    "phase": 11,
    "script": "06C",
    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),
    "analysis_role": "EXPLORATORY",
    "encoder_trainable": False,
    "embedding_dimensions": DIMENSIONS,
    "development_slots": 2573,
    "tuning_classifier_fits": TUNING_FITS,
    "final_classifier_refits": FINAL_FITS,
    "binary_logistic_fits": BINARY_FITS,
    "threshold_evaluations": len(threshold_results),
    "selected_thresholds": len(selections),
    "registered_classifier_configurations": (
        len(configuration_register)
    ),
    "serialized_classifier_bundles": 6,
    "convergence_warnings": len(warning_rows),
    "training_lock_sha256": lock_hash,
    "heldout_embeddings_extracted": False,
    "heldout_predictions_generated": False,
    "reserved_calibration_selected": False,
    "in_sample_performance_reported": False,
    "primary_classifier_changed": False,
    "frozen_artifacts_modified": False,
    "validation_checks": len(CHECKS),
    "failed_validation_checks": sum(
        not item["passed"]
        for item in CHECKS
    ),
    "execution_seconds": perf_counter() - START,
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
    V / "06C_contextual_classifier_training_manifest.json"
)

manifest_path.write_text(
    json.dumps(
        manifest,
        indent=2
    ) + "\n"
)


# ============================================================
# 11. Final terminal summary
# ============================================================

print("\n" + "=" * 72)
print("06C | FINAL CONTEXTUAL CLASSIFIER SUMMARY")
print("=" * 72)

print(
    "Contextual embedding dimensions :",
    DIMENSIONS
)

print("Development slots               : 2573")

print(
    "Tuning classifier fits          :",
    TUNING_FITS
)

print(
    "Final classifier refits         :",
    FINAL_FITS
)

print(
    "Binary logistic fits            :",
    BINARY_FITS
)

print(
    "Threshold evaluations           :",
    len(threshold_results)
)

print(
    "Selected thresholds             :",
    len(selections)
)

print("Serialized classifier bundles   : 6")

print(
    "Convergence warnings            :",
    len(warning_rows)
)

print(
    "Execution seconds               :",
    f"{manifest['execution_seconds']:.2f}"
)

print(
    "Validation checks               :",
    len(CHECKS)
)

print(
    "Failed validation checks        :",
    manifest["failed_validation_checks"]
)

print("\nCONTEXTUAL DEVELOPMENT THRESHOLDS")

print(
    selections[
        [
            "outer_fold",
            "weighting",
            "selected_threshold",
            "mean_child_micro_f1",
            "fixed_05_mean_child_micro_f1",
            "threshold_tuning_gain"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nFINAL CONTEXTUAL CLASSIFIER REGISTER")

print(
    configuration_register.to_string(
        index=False
    )
)

print("\nFINAL CONTEXTUAL MODEL PROFILES")

print(
    model_register[
        [
            "outer_fold",
            "weighting",
            "training_records",
            "trainable_targets",
            "constant_targets",
            "convergence_warnings"
        ]
    ].to_string(index=False)
)

print("\nRESEARCH STATUS")
print("Contextual classifier tuning   : COMPLETED")
print("Final contextual classifiers   : LOCKED")
print("Frozen DistilBERT encoder      : PRESERVED")
print("Held-out embedding extraction  : PENDING")
print("Held-out predictions           : NOT GENERATED")
print("Research role                  : EXPLORATORY")
print("Primary classifier changed     : NO")
print("Frozen artifacts modified      : NO")

print("\nTRAINING LOCK CHECKSUM")
print(lock_hash)

print("\nMANIFEST CHECKSUM")
print(sha256(manifest_path))

print("\n" + "=" * 72)
print("06C | CONTEXTUAL CLASSIFIER TRAINING COMPLETED")
print("=" * 72)
