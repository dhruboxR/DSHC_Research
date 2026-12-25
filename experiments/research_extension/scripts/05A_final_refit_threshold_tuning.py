from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

import hashlib
import json
import sys
import warnings

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score

from threadpoolctl import threadpool_limits


# ============================================================
# 05A | DEVELOPMENT THRESHOLD TUNING
# ============================================================

ROOT = Path.cwd()

WORK = ROOT / "experiments/research_extension"
BASE = ROOT / "experiments/baselines"
ROBUST = ROOT / "experiments/robustness"
ERROR = ROOT / "experiments/error_prediction"
IND = ROOT / "experiments/independent_evaluation"

T = WORK / "outputs/tables"
V = WORK / "outputs/validated"
C = WORK / "configs"

for directory in [T, V, C]:
    directory.mkdir(parents=True, exist_ok=True)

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

FIT_COUNT = 0
BINARY_FIT_COUNT = 0

START = perf_counter()

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("05A | DEVELOPMENT THRESHOLD TUNING")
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


def save_json(path, document):

    path.write_text(
        json.dumps(document, indent=2) + "\n"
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
                        ("experiments/", "dataset/", "/")
                    )
                ):

                    inventory[resolve(key)] = item

                elif isinstance(item, (dict, list)):

                    walk(item)

        elif isinstance(value, list):

            for item in value:
                walk(item)

    walk(document)

    return inventory


def verify_manifest(path, expected=None):

    register(path)

    if expected is not None:

        check(
            f"Manifest checksum: {path.name}",
            sha256(path) == expected
        )

    inventory = inventory_from(
        read_json(path)
    )

    check(
        f"Manifest inventory recovered: {path.name}",
        len(inventory) > 0
    )

    for artifact, digest in inventory.items():

        check(
            f"Artifact integrity: {relative(artifact)}",
            artifact.is_file()
            and sha256(artifact) == digest
        )

    return inventory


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
# 2. Inherited research integrity
# ============================================================

closure_path = (
    IND / "outputs/validated/"
    "phase10_06_scientific_closure_manifest.json"
)

previous_path = (
    V / "04_alternative_defect_manifest.json"
)

robustness_path = (
    ROBUST / "outputs/validated/"
    "03E_full_traditional_robustness_manifest.json"
)

closure_inventory = verify_manifest(
    closure_path,
    "2968afebc1fc318c4548d101d42b08ccb"
    "3bdffc7a6bae5338d262a3a16699e12"
)

previous_inventory = verify_manifest(
    previous_path,
    "e399d1d76cf14562117759cb2e410a077"
    "e97416193e617f8be73c62d11d09cc1"
)

robustness_inventory = verify_manifest(
    robustness_path
)

baseline_manifests = list(
    (BASE / "outputs/validated").glob(
        "04*manifest.json"
    )
)

check(
    "Original B02 manifest located",
    len(baseline_manifests) == 1
)

baseline_inventory = verify_manifest(
    baseline_manifests[0]
)

inventories = [
    closure_inventory,
    previous_inventory,
    robustness_inventory,
    baseline_inventory
]

# Recover provenance records for the Phase 8 threshold policy.

for pattern in [
    "02A*manifest.json",
    "03D*manifest.json"
]:

    for path in (
        ROBUST / "outputs/validated"
    ).glob(pattern):

        register(path)

        inventories.append(
            inventory_from(read_json(path))
        )

print("Original research integrity: PASS")


# ============================================================
# 3. Recover original tuning contract
# ============================================================

policy_path = (
    ROBUST / "configs/"
    "02A_threshold_selection_contract.json"
)

verified_source(
    policy_path,
    inventories
)

policy = read_json(policy_path)

THRESHOLDS = [
    float(value)
    for value in policy["threshold_grid"]
]

PRIORITY = [
    float(value)
    for value in policy["threshold_priority"]
]

TIE_TOLERANCE = float(
    policy["metric_tie_tolerance"]
)

check(
    "Original threshold grid",
    len(THRESHOLDS) == 17
    and len(set(THRESHOLDS)) == 17
)

check(
    "Original threshold priority",
    set(THRESHOLDS) == set(PRIORITY)
    and PRIORITY[0] == 0.5
)

check(
    "Original tie tolerance valid",
    np.isfinite(TIE_TOLERANCE)
    and TIE_TOLERANCE >= 0
)

check(
    "Threshold range valid",
    all(
        0 < threshold <= 1
        for threshold in THRESHOLDS
    )
)

register_path = (
    BASE / "outputs/tables/"
    "04_B02_final_refit_register.csv"
)

verified_source(
    register_path,
    inventories
)

refit_register = read_csv(register_path)

check(
    "Original final refit register",
    len(refit_register) == 3
    and set(refit_register["outer_fold"]) == {1, 2, 3}
)

check(
    "Original final regularization specification",
    refit_register["selected_C"].eq(10.0).all()
)

C_VALUES = {
    int(row.outer_fold): float(row.selected_C)
    for row in refit_register.itertuples()
}

for row in refit_register.itertuples():

    fold = int(row.outer_fold)

    check(
        f"Fold {fold}: original development size",
        row.development_records == FOLDS[fold]
    )

    path = resolve(row.model_path)

    check(
        f"Fold {fold}: original final model provenance",
        path.is_file()
        and sha256(path) == row.model_sha256
    )

    register(path)

print("Threshold grid:", THRESHOLDS)
print("Threshold priority:", PRIORITY)
print("Tie tolerance:", TIE_TOLERANCE)
print("Original regularization:", C_VALUES)


# ============================================================
# 4. Recover development-only utilities
# ============================================================

sys.path.insert(
    0,
    str(BASE / "scripts")
)

# Recover inherited utility provenance from earlier phases.
utility_paths = {
    resolve(BASE / "scripts" / filename)
    for filename in [
        "dshc_dataset_loader.py",
        "dshc_training_preprocessing.py",
        "dshc_logistic_baseline.py"
    ]
}

for directory in [
    BASE / "configs",
    BASE / "outputs/validated",
    ROBUST / "configs",
    ROBUST / "outputs/validated",
    IND / "configs",
    IND / "outputs/validated"
]:

    for evidence_path in sorted(directory.glob("*.json")):

        document = read_json(evidence_path)

        recovered = inventory_from(document)

        relevant = {
            path: digest
            for path, digest in recovered.items()
            if path in utility_paths
        }

        if relevant:

            register(evidence_path)

            inventories.append(relevant)

print("\nTRAINING UTILITY PROVENANCE")

for utility_path in sorted(utility_paths):

    digests = {
        inventory[utility_path]
        for inventory in inventories
        if utility_path in inventory
    }

    print(
        utility_path.name,
        "| Registered checksums:", len(digests),
        "| Current checksum matched:",
        sha256(utility_path) in digests
    )

for filename in [
    "dshc_dataset_loader.py",
    "dshc_training_preprocessing.py",
    "dshc_logistic_baseline.py"
]:

    verified_source(
        BASE / "scripts" / filename,
        inventories
    )

from dshc_dataset_loader import FrozenDatasetLoader

from dshc_training_preprocessing import (
    TrainingOnlyTransformer,
    training_target_profile,
    restore_full_probabilities,
    threshold_probabilities
)

loader = FrozenDatasetLoader()

target_names = list(
    loader.classification_columns
)

check(
    "Original hierarchical output dimensions",
    len(target_names) == 49
)

metadata_by_fold = {}

for fold, expected in FOLDS.items():

    path = (
        ERROR / "outputs/validated"
        / f"fold_{fold}"
        / "01_E03_training_features.csv"
    )

    verified_source(
        path,
        inventories
    )

    metadata = read_csv(
        path,
        usecols=[
            "outer_fold",
            *META
        ]
    )

    check(
        f"Fold {fold}: original development identities",
        len(metadata) == expected
        and metadata["requirementID"].is_unique
        and metadata["outer_fold"].eq(fold).all()
    )

    metadata_by_fold[fold] = metadata[META].copy()


# ============================================================
# 5. Register exploratory tuning protocol
# ============================================================

protocol_path = (
    C / "05A_final_refit_tuning_contract.json"
)

save_json(
    protocol_path,
    {
        "research_name": "DSHC",
        "phase": 11,
        "script": "05A",
        "research_role": "EXPLORATORY",
        "classifier_representation": "TF-IDF",
        "regularization_by_fold": C_VALUES,
        "class_weighting": WEIGHTS,
        "threshold_grid": THRESHOLDS,
        "threshold_priority": PRIORITY,
        "metric_tie_tolerance": TIE_TOLERANCE,
        "selection_metric": "mean_child_micro_f1",
        "selection_aggregation": "unweighted_mean_across_3_tuning_folds",
        "stage": "final_refit_tuning",
        "fit_role": "refit_tuning_fit",
        "validation_role": "refit_tuning_validation",
        "tuning_folds": [1, 2, 3],
        "planned_classifier_fits": 18,
        "random_state": 42,
        "outer_test_threshold_tuning": False,
        "reserved_calibration_used": False,
        "primary_classifier_changed": False,
        "primary_hypotheses_revised": False
    }
)

protocol_hash = sha256(protocol_path)


# ============================================================
# 6. Matched weighting implementation
# ============================================================

def validate_partition(
    fit,
    validation,
    fold,
    tuning
):

    prefix = f"Fold {fold}/tuning {tuning}"

    check(
        f"{prefix}: fitting role",
        fit.role == "refit_tuning_fit"
    )

    check(
        f"{prefix}: validation role",
        validation.role == "refit_tuning_validation"
    )

    check(
        f"{prefix}: correct outer fold",
        fit.outer_fold == fold
        and validation.outer_fold == fold
    )

    check(
        f"{prefix}: same development population",
        fit.population == "primary"
        and validation.population == "primary"
    )

    check(
        f"{prefix}: classification task",
        fit.task == "classification"
        and validation.task == "classification"
    )

    check(
        f"{prefix}: target column order",
        fit.targets.columns.tolist() == target_names
        and validation.targets.columns.tolist()
        == target_names
    )

    original = metadata_by_fold[fold]

    for column in META:

        fit_values = set(
            fit.metadata[column].astype(str)
        )

        validation_values = set(
            validation.metadata[column].astype(str)
        )

        original_values = set(
            original[column].astype(str)
        )

        check(
            f"{prefix}: disjoint {column}",
            fit_values.isdisjoint(
                validation_values
            )
        )

        check(
            f"{prefix}: inherited population {column}",
            fit_values | validation_values
            == original_values
        )

    check(
        f"{prefix}: exact development count",
        fit.size + validation.size
        == FOLDS[fold]
    )

    combined = pd.concat(
        [
            fit.metadata[META],
            validation.metadata[META]
        ],
        ignore_index=True
    ).astype(str)

    expected = original[META].astype(str)

    check(
        f"{prefix}: exact development metadata",
        combined.sort_values("requirementID")
        .reset_index(drop=True)
        .equals(
            expected.sort_values("requirementID")
            .reset_index(drop=True)
        )
    )


def fit_predict(
    fit,
    validation,
    selected_C,
    class_weight
):

    global FIT_COUNT
    global BINARY_FIT_COUNT

    fit.require_fit()

    if fit.task != "classification":

        raise ValueError(
            "Classification task required"
        )

    profile = training_target_profile(
        fit
    )

    transformer = TrainingOnlyTransformer(
        "tfidf"
    )

    x_fit = transformer.fit_transform(
        fit
    )

    x_validation = transformer.transform(
        validation
    )

    y = fit.targets.to_numpy(
        dtype=int
    )

    trainable = profile[
        "trainable"
    ].to_numpy(dtype=bool)

    indices = np.flatnonzero(
        trainable
    )

    probabilities = np.empty(
        (
            validation.size,
            len(indices)
        ),
        dtype=float
    )

    warning_targets = []

    for column, j in enumerate(indices):

        model = LogisticRegression(
            C=selected_C,
            solver="lbfgs",
            l1_ratio=0.0,
            max_iter=2000,
            class_weight=class_weight,
            random_state=42
        )

        with warnings.catch_warnings(
            record=True
        ) as captured:

            warnings.simplefilter(
                "always",
                ConvergenceWarning
            )

            model.fit(
                x_fit,
                y[:, j]
            )

        BINARY_FIT_COUNT += 1

        for warning in captured:

            if issubclass(
                warning.category,
                ConvergenceWarning
            ):

                warning_targets.append(
                    target_names[j]
                )

        check(
            f"Binary class ordering: {target_names[j]}",
            np.array_equal(
                model.classes_,
                [0, 1]
            )
        )

        check(
            f"Finite classifier coefficients: {target_names[j]}",
            np.isfinite(model.coef_).all()
            and np.isfinite(model.intercept_).all()
        )

        probabilities[:, column] = (
            model.predict_proba(
                x_validation
            )[:, 1]
        )

    full = restore_full_probabilities(
        probabilities,
        profile,
        validation.size
    )

    check(
        "Restored hierarchical probability shape",
        full.shape == (
            validation.size,
            49
        )
    )

    check(
        "Restored probabilities valid",
        np.isfinite(full).all()
        and ((full >= 0) & (full <= 1)).all()
    )

    check(
        "Transformer fitted only on tuning training data",
        {
            str(value)
            for value in transformer._fit_ids
        } == set(
            fit.metadata["requirementID"].astype(str)
        )
    )

    FIT_COUNT += 1

    diagnostics = {
        "trainable_targets": int(trainable.sum()),
        "constant_targets": int((~trainable).sum()),
        "vocabulary_size": int(
            transformer.feature_count
        ),
        "convergence_warnings": len(warning_targets)
    }

    return full, diagnostics, warning_targets


# ============================================================
# 7. Execute development-only threshold tuning
# ============================================================

threshold_rows = []
selection_rows = []
training_rows = []
warning_rows = []

with threadpool_limits(limits=1):

    for fold in FOLDS:

        validation_id_sets = []

        scores = {
            weighting: {
                threshold: []
                for threshold in THRESHOLDS
            }
            for weighting in WEIGHTS
        }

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

            validate_partition(
                fit,
                validation,
                fold,
                tuning
            )

            validation_id_sets.append(
                set(
                    validation.metadata[
                        "requirementID"
                    ].astype(str)
                )
            )

            y = validation.targets.to_numpy(
                dtype=int
            )

            for weighting, class_weight in WEIGHTS.items():

                started = perf_counter()

                probabilities, diagnostics, warning_targets = (
                    fit_predict(
                        fit,
                        validation,
                        selected_C=C_VALUES[fold],
                        class_weight=class_weight
                    )
                )

                elapsed = perf_counter() - started

                training_rows.append({
                    "outer_fold": fold,
                    "tuning_fold": tuning,
                    "weighting": weighting,
                    "selected_C": C_VALUES[fold],
                    "training_records": fit.size,
                    "validation_records": validation.size,
                    "fit_seconds": elapsed,
                    **diagnostics
                })

                for target in warning_targets:

                    warning_rows.append({
                        "outer_fold": fold,
                        "tuning_fold": tuning,
                        "weighting": weighting,
                        "target": target
                    })

                for threshold in THRESHOLDS:

                    prediction = threshold_probabilities(
                        probabilities,
                        threshold
                    )

                    child_score = float(
                        f1_score(
                            y[:, 9:],
                            prediction[:, 9:],
                            average="micro",
                            zero_division=0
                        )
                    )

                    scores[weighting][threshold].append(
                        child_score
                    )

                    threshold_rows.append({
                        "outer_fold": fold,
                        "tuning_fold": tuning,
                        "weighting": weighting,
                        "selected_C": C_VALUES[fold],
                        "threshold": threshold,
                        "child_micro_f1": child_score,
                        "validation_records": validation.size
                    })

                print(
                    f"Outer {fold} / Tuning {tuning} / "
                    f"{weighting} | "
                    f"Fit={fit.size} | "
                    f"Validation={validation.size} | "
                    "PASS"
                )

        # Each development requirement must appear exactly
        # once in the final-refit tuning validation folds.

        check(
            f"Fold {fold}: complete tuning validation coverage",
            set.union(*validation_id_sets)
            == set(
                metadata_by_fold[fold][
                    "requirementID"
                ].astype(str)
            )
        )

        check(
            f"Fold {fold}: nonoverlapping tuning validation folds",
            sum(
                len(values)
                for values in validation_id_sets
            ) == FOLDS[fold]
        )

        for weighting in WEIGHTS:

            mean_scores = {}

            for threshold in THRESHOLDS:

                values = scores[
                    weighting
                ][threshold]

                check(
                    f"Fold {fold}/{weighting}/{threshold}: complete tuning scores",
                    len(values) == 3
                    and np.isfinite(values).all()
                )

                mean_scores[threshold] = float(
                    np.mean(values)
                )

            best = max(
                mean_scores.values()
            )

            # Exact Phase 8 threshold tie-breaking rule.

            chosen = next(
                threshold
                for threshold in PRIORITY
                if best - mean_scores[threshold]
                <= TIE_TOLERANCE
            )

            selection_rows.append({
                "outer_fold": fold,
                "weighting": weighting,
                "selected_C": C_VALUES[fold],
                "selected_threshold": chosen,
                "mean_child_micro_f1": mean_scores[chosen],
                "maximum_mean_child_micro_f1": best,
                "fixed_05_mean_child_micro_f1": (
                    mean_scores[0.5]
                ),
                "threshold_tuning_gain": (
                    mean_scores[chosen]
                    - mean_scores[0.5]
                ),
                "selection_role": (
                    "DEVELOPMENT_FINAL_REFIT_TUNING"
                )
            })

            print(
                f"Selected threshold | "
                f"Fold {fold} | {weighting} | "
                f"{chosen:.2f}"
            )


# ============================================================
# 8. Validate final configuration register
# ============================================================

threshold_results = pd.DataFrame(
    threshold_rows
)

selections = pd.DataFrame(
    selection_rows
)

check(
    "Registered classifier fit count",
    FIT_COUNT == 18
)

check(
    "Complete threshold evaluation count",
    len(threshold_results) == 3 * 3 * 2 * 17
)

check(
    "Six final threshold selections",
    len(selections) == 6
)

check(
    "Final selected thresholds registered",
    selections["selected_threshold"].isin(
        THRESHOLDS
    ).all()
)

check(
    "Selected performance within tie tolerance of best",
    (
        selections["maximum_mean_child_micro_f1"]
        - selections["mean_child_micro_f1"]
        <= TIE_TOLERANCE
    ).all()
)

configuration_rows = []

for fold in FOLDS:

    selected = selections.loc[
        selections["outer_fold"].eq(fold)
    ].set_index("weighting")

    for identity, weighting, threshold in [

        (
            "B02",
            "UNWEIGHTED",
            0.5
        ),

        (
            "R-B01",
            "BALANCED",
            0.5
        ),

        (
            "R-B02",
            "UNWEIGHTED",
            float(
                selected.loc[
                    "UNWEIGHTED",
                    "selected_threshold"
                ]
            )
        ),

        (
            "R-B03",
            "BALANCED",
            float(
                selected.loc[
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
            "selected_C": C_VALUES[fold],
            "classification_threshold": threshold,
            "development_records": FOLDS[fold],
            "research_role": (
                "ORIGINAL_REFERENCE"
                if identity == "B02"
                else "EXPLORATORY"
            ),
            "outer_test_tuning": False
        })

configuration_register = pd.DataFrame(
    configuration_rows
)

check(
    "Twelve classifier-fold configurations",
    len(configuration_register) == 12
)

check(
    "Original B02 threshold preserved",
    configuration_register.loc[
        configuration_register[
            "configuration"
        ].eq("B02"),
        "classification_threshold"
    ].eq(0.5).all()
)


# ============================================================
# 9. Export development tuning results
# ============================================================

save_csv(
    T / "05A_final_refit_threshold_tuning_results.csv",
    threshold_results
)

save_csv(
    T / "05A_selected_final_thresholds.csv",
    selections
)

save_csv(
    T / "05A_final_classifier_configuration_register.csv",
    configuration_register
)

save_csv(
    T / "05A_tuning_fit_profiles.csv",
    pd.DataFrame(training_rows)
)

save_csv(
    T / "05A_convergence_warnings.csv",
    pd.DataFrame(
        warning_rows,
        columns=[
            "outer_fold",
            "tuning_fold",
            "weighting",
            "target"
        ]
    )
)

check(
    "Registered tuning protocol preserved",
    sha256(protocol_path) == protocol_hash
)

for path, digest in SOURCES.items():

    check(
        f"Inherited source preserved: {path}",
        sha256(ROOT / path) == digest
    )

for path, digest in closure_inventory.items():

    check(
        f"Original research preserved: {relative(path)}",
        sha256(path) == digest
    )

save_csv(
    V / "05A_threshold_tuning_validation_checks.csv",
    pd.DataFrame(CHECKS)
)

manifest = {
    "research_name": "DSHC",
    "phase": 11,
    "script": "05A",
    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),
    "research_role": "EXPLORATORY",
    "outer_folds": 3,
    "final_refit_tuning_folds": 3,
    "weighting_configurations": 2,
    "threshold_grid_size": len(THRESHOLDS),
    "classifier_fits": FIT_COUNT,
    "binary_logistic_fits": BINARY_FIT_COUNT,
    "threshold_evaluations": len(threshold_results),
    "selected_thresholds": len(selections),
    "final_classifier_configurations": (
        len(configuration_register)
    ),
    "convergence_warnings": len(warning_rows),
    "outer_test_content_loaded": False,
    "reserved_calibration_content_loaded": False,
    "outer_test_predictions_generated": False,
    "final_classifiers_refitted": False,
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
    V / "05A_final_refit_threshold_tuning_manifest.json"
)

manifest_path.write_text(
    json.dumps(
        manifest,
        indent=2
    ) + "\n"
)


# ============================================================
# 10. Terminal summary
# ============================================================

print("\n" + "=" * 72)
print("05A | FINAL DEVELOPMENT THRESHOLD SUMMARY")
print("=" * 72)

print("Outer folds                    : 3")
print("Weighting configurations       : 2")
print("Classifier fits                :", FIT_COUNT)
print("Binary logistic fits           :", BINARY_FIT_COUNT)
print("Threshold candidates           :", len(THRESHOLDS))
print("Threshold evaluations          :", len(threshold_results))
print("Selected final thresholds      :", len(selections))
print("Registered classifier profiles :", len(configuration_register))
print("Convergence warnings           :", len(warning_rows))
print("Validation checks              :", len(CHECKS))
print("Failed validation checks       :", manifest["failed_validation_checks"])

print("\nFINAL SELECTED THRESHOLDS")

print(
    selections[
        [
            "outer_fold",
            "weighting",
            "selected_C",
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

print("\nFINAL CLASSIFIER REGISTER")

print(
    configuration_register[
        [
            "outer_fold",
            "configuration",
            "weighting",
            "selected_C",
            "classification_threshold"
        ]
    ].to_string(index=False)
)

print("\nRESEARCH STATUS")
print("Final refit threshold tuning  : COMPLETED")
print("Training scope                : DEVELOPMENT ONLY")
print("Original Phase 8 tuning rule  : PRESERVED")
print("Final classifier refitting    : PENDING")
print("Reserved calibration loaded   : NO")
print("Outer test content loaded     : NO")
print("Outer test predictions        : NOT GENERATED")
print("Original primary classifier   : PRESERVED")
print("Research role                 : EXPLORATORY")
print("Frozen artifacts modified     : NO")

print("\nManifest checksum:")
print(sha256(manifest_path))

print("\n" + "=" * 72)
print("05A | DEVELOPMENT THRESHOLD TUNING COMPLETED")
print("=" * 72)
