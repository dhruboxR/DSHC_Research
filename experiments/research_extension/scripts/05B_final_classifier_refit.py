from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

import ast
import hashlib
import json
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

from threadpoolctl import threadpool_limits


# ============================================================
# 05B | FINAL CLASSIFIER REFITTING
# ============================================================

ROOT = Path.cwd()

WORK = ROOT / "experiments/research_extension"
BASE = ROOT / "experiments/baselines"
ERROR = ROOT / "experiments/error_prediction"
IND = ROOT / "experiments/independent_evaluation"

FREEZE = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

T = WORK / "outputs/tables"
V = WORK / "outputs/validated"
P = WORK / "outputs/predictions/coverage_aware"
M = WORK / "models/coverage_aware"
C = WORK / "configs"

for directory in [T, V, P, M, C]:
    directory.mkdir(parents=True, exist_ok=True)

FOLDS = {
    1: (860, 562),
    2: (934, 507),
    3: (779, 657)
}

WEIGHTS = {
    "UNWEIGHTED": None,
    "BALANCED": "balanced"
}

CONFIGURATIONS = [
    "B02",
    "R-B01",
    "R-B02",
    "R-B03"
]

META = [
    "requirementID",
    "projectID",
    "leakage_group"
]

TOLERANCE = 1e-10

CHECKS = []
SOURCES = {}
SAVED = []

FIT_COUNT = 0
BINARY_FIT_COUNT = 0

START = perf_counter()

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("05B | FINAL CLASSIFIER REFITTING")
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
        f"Manifest inventory: {path.name}",
        len(inventory) > 0
    )

    for artifact, digest in inventory.items():

        check(
            f"Artifact verified: {relative(artifact)}",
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
    V / "05A_final_refit_threshold_tuning_manifest.json"
)

prediction_manifest = (
    IND / "outputs/validated/"
    "phase10_outer_test_prediction_manifest.json"
)

closure_inventory = verify_manifest(
    closure_path,
    "2968afebc1fc318c4548d101d42b08ccb"
    "3bdffc7a6bae5338d262a3a16699e12"
)

previous_inventory = verify_manifest(
    previous_path,
    "add12d8cdb3bde8e08640d37982f9bfbd"
    "40be2e1b322c29e7d53cd1012e57cf4"
)

prediction_inventory = verify_manifest(
    prediction_manifest,
    "44fb3cccfa406f029fdd96ee48fff15087"
    "eabaf30bce22934f8887d0f7779c73"
)

inventories = [
    closure_inventory,
    previous_inventory,
    prediction_inventory
]

print("Original research integrity: PASS")
print("Development threshold tuning integrity: PASS")


# ============================================================
# 3. Recover finalized classifier configurations
# ============================================================

configuration_path = (
    T / "05A_final_classifier_configuration_register.csv"
)

verified_source(
    configuration_path,
    [previous_inventory]
)

configuration_register = read_csv(
    configuration_path
)

check(
    "Twelve finalized classifier configurations",
    len(configuration_register) == 12
    and set(
        configuration_register["configuration"]
    ) == set(CONFIGURATIONS)
)

check(
    "Unique configuration-fold identities",
    not configuration_register.duplicated(
        ["outer_fold", "configuration"]
    ).any()
)

check(
    "Original regularization preserved",
    configuration_register["selected_C"].eq(10.0).all()
)

check(
    "Threshold values valid",
    configuration_register[
        "classification_threshold"
    ].between(0.1, 0.9).all()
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

check(
    "Original R-B01 threshold preserved",
    configuration_register.loc[
        configuration_register[
            "configuration"
        ].eq("R-B01"),
        "classification_threshold"
    ].eq(0.5).all()
)

expected_weighting = {
    "B02": "UNWEIGHTED",
    "R-B01": "BALANCED",
    "R-B02": "UNWEIGHTED",
    "R-B03": "BALANCED"
}

for row in configuration_register.itertuples():

    check(
        f"Registered weighting: {row.configuration}/{row.outer_fold}",
        row.weighting
        == expected_weighting[row.configuration]
    )

    check(
        f"Registered development count: {row.configuration}/{row.outer_fold}",
        row.development_records
        == FOLDS[int(row.outer_fold)][0]
    )


# ============================================================
# 4. Recover original development loading interface
# ============================================================

sys.path.insert(
    0,
    str(BASE / "scripts")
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
    "Original hierarchical target dimensions",
    len(target_names) == 49
)

# Recover the original final-development loader stage and role
# directly from the original B02 implementation.

baseline_source = (
    BASE / "scripts/"
    "04_tfidf_logistic_classification_baseline.py"
)

register(baseline_source)

source = baseline_source.read_text()

contexts = []

for node in ast.walk(ast.parse(source)):

    if not isinstance(node, ast.Assign):
        continue

    if not any(
        isinstance(target, ast.Name)
        and target.id == "development"
        for target in node.targets
    ):
        continue

    call = node.value

    if not (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "load"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "loader"
    ):
        continue

    values = {}

    for keyword in call.keywords:

        if keyword.arg in [
            "stage",
            "role"
        ]:

            values[keyword.arg] = ast.literal_eval(
                keyword.value
            )

    if set(values) == {"stage", "role"}:

        contexts.append(values)

check(
    "Original final-development loading context recovered",
    len(contexts) == 1
)

development_context = contexts[0]

check(
    "Final development loading stage",
    development_context["stage"] == "outer"
)

print(
    "Original development loading context:",
    development_context
)


# ============================================================
# 5. Register final-refit execution scope
# ============================================================

save_json(
    C / "05B_final_classifier_refit_contract.json",
    {
        "research_name": "DSHC",
        "phase": 11,
        "script": "05B",
        "analysis_role": "EXPLORATORY",
        "training_scope": "outer_development_only",
        "weighting_conditions": WEIGHTS,
        "classifier_configurations": CONFIGURATIONS,
        "regularization_C": 10.0,
        "planned_classifier_refits": 6,
        "threshold_selection_performed": False,
        "threshold_register_sha256": sha256(
            configuration_path
        ),
        "development_loader_context": development_context,
        "original_B02_reproduction_required": True,
        "score_reproduction_tolerance": TOLERANCE,
        "gold_operational_inputs": False,
        "heldout_outcome_evaluation": False,
        "reserved_calibration_access": False,
        "primary_classifier_changed": False
    }
)


# ============================================================
# 6. Final development-only fitting
# ============================================================

def fit_final_classifier(
    development,
    fold,
    weighting
):

    global FIT_COUNT
    global BINARY_FIT_COUNT

    started = perf_counter()

    development.require_fit()

    check(
        f"Fold {fold}/{weighting}: training task",
        development.task == "classification"
    )

    check(
        f"Fold {fold}/{weighting}: training feature schema",
        development.targets.columns.tolist()
        == target_names
    )

    profile = training_target_profile(
        development
    )

    transformer = TrainingOnlyTransformer(
        "tfidf"
    )

    x = transformer.fit_transform(
        development
    )

    y = development.targets.to_numpy(
        dtype=int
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

        model = LogisticRegression(
            C=10.0,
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

            model.fit(
                x,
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
            f"Fold {fold}/{weighting}/{j}: binary classes",
            np.array_equal(
                model.classes_,
                [0, 1]
            )
        )

        check(
            f"Fold {fold}/{weighting}/{j}: finite coefficients",
            np.isfinite(model.coef_).all()
            and np.isfinite(model.intercept_).all()
        )

        models[int(j)] = model

    check(
        f"Fold {fold}/{weighting}: transformer training identities",
        {
            str(value)
            for value in transformer._fit_ids
        } == set(
            development.metadata[
                "requirementID"
            ].astype(str)
        )
    )

    check(
        f"Fold {fold}/{weighting}: valid prevalence",
        np.isfinite(prevalence).all()
        and (
            (prevalence >= 0)
            & (prevalence <= 1)
        ).all()
    )

    bundle = {
        "research_name": "DSHC",
        "outer_fold": fold,
        "weighting": weighting,
        "class_weight": WEIGHTS[weighting],
        "selected_C": 10.0,
        "transformer": transformer,
        "models": models,
        "profile": profile,
        "trainable": trainable,
        "training_prevalence": prevalence,
        "target_names": target_names,
        "training_metadata": (
            development.metadata[META]
            .astype(str)
            .reset_index(drop=True)
        ),
        "training_records": development.size,
        "convergence_warnings": warning_targets,
        "analysis_role": "EXPLORATORY"
    }

    FIT_COUNT += 1

    diagnostics = {
        "outer_fold": fold,
        "weighting": weighting,
        "training_records": development.size,
        "trainable_targets": int(trainable.sum()),
        "constant_targets": int((~trainable).sum()),
        "vocabulary_size": int(
            transformer.feature_count
        ),
        "convergence_warnings": len(warning_targets),
        "fit_seconds": perf_counter() - started
    }

    return bundle, diagnostics


models = {}
fit_profiles = []
coefficient_profiles = []

with threadpool_limits(limits=1):

    for fold, (expected, _) in FOLDS.items():

        development = loader.load(
            outer_fold=fold,
            stage=development_context["stage"],
            role=development_context["role"],
            population="primary",
            task="classification"
        )

        check(
            f"Fold {fold}: original development count",
            development.size == expected
        )

        check(
            f"Fold {fold}: correct development role",
            development.role
            == development_context["role"]
        )

        check(
            f"Fold {fold}: primary development population",
            development.outer_fold == fold
            and development.population == "primary"
        )

        reference_path = (
            ERROR / "outputs/validated"
            / f"fold_{fold}"
            / "01_E03_training_features.csv"
        )

        verified_source(
            reference_path,
            inventories
        )

        reference = read_csv(
            reference_path,
            usecols=META
        )

        check(
            f"Fold {fold}: exact development identities",
            development.metadata[META]
            .astype(str)
            .sort_values("requirementID")
            .reset_index(drop=True)
            .equals(
                reference[META]
                .astype(str)
                .sort_values("requirementID")
                .reset_index(drop=True)
            )
        )

        for weighting in WEIGHTS:

            bundle, diagnostics = (
                fit_final_classifier(
                    development,
                    fold,
                    weighting
                )
            )

            path = (
                M / weighting
                / f"05B_{weighting}_outer_{fold:02d}.joblib"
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
                f"Fold {fold}/{weighting}: serialized identity",
                restored["outer_fold"] == fold
                and restored["weighting"] == weighting
                and restored["target_names"] == target_names
            )

            check(
                f"Fold {fold}/{weighting}: serialized trainability",
                np.array_equal(
                    restored["trainable"],
                    bundle["trainable"]
                )
            )

            for j in bundle["models"]:

                check(
                    f"Fold {fold}/{weighting}/{j}: serialized model",
                    np.array_equal(
                        restored["models"][j].coef_,
                        bundle["models"][j].coef_
                    )
                    and np.array_equal(
                        restored["models"][j].intercept_,
                        bundle["models"][j].intercept_
                    )
                )

            models[(fold, weighting)] = restored

            fit_profiles.append(diagnostics)

            print(
                f"Final refit | Fold {fold} | "
                f"{weighting} | "
                f"Records={expected} | PASS"
            )

check(
    "Six final classifier refits completed",
    FIT_COUNT == 6 and len(models) == 6
)

print("\nAll development refits completed.")


# ============================================================
# 7. Read-only held-out operational inference
# ============================================================

text_candidates = list(
    FREEZE.rglob(
        "02_primary_population_candidate.csv"
    )
)

check(
    "Unique frozen primary text source",
    len(text_candidates) == 1
)

text_path = text_candidates[0]

verified_source(
    text_path,
    inventories
)

texts = read_csv(
    text_path,
    usecols=[
        "requirementID",
        "projectID",
        "requirementText"
    ],
    keep_default_na=False
)

check(
    "Frozen primary operational text population",
    len(texts) == 1726
    and texts["requirementID"].is_unique
)

texts = texts.set_index(
    "requirementID"
)


def predict_bundle(
    bundle,
    batch_text,
    metadata,
    fold
):

    check(
        "Final classifier fold identity",
        bundle["outer_fold"] == fold
    )

    check(
        "Final classifier target schema",
        bundle["target_names"] == target_names
    )

    for column in META:

        check(
            f"Fold {fold}/{bundle['weighting']}: held-out isolation {column}",
            set(
                bundle["training_metadata"][column]
                .astype(str)
            ).isdisjoint(
                metadata[column].astype(str)
            )
        )

    x = bundle[
        "transformer"
    ].estimator.transform(batch_text)

    indices = np.flatnonzero(
        bundle["trainable"]
    )

    probabilities = np.empty(
        (
            len(batch_text),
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
        len(batch_text)
    )

    check(
        "Held-out classifier output shape",
        full.shape == (
            len(batch_text),
            49
        )
    )

    check(
        "Held-out probabilities valid",
        np.isfinite(full).all()
        and ((full >= 0) & (full <= 1)).all()
    )

    return full


# ============================================================
# 8. Original B02 reproduction and new predictions
# ============================================================

prediction_frames = []
reproduction_profiles = []
prediction_artifacts = []

probability_columns = [
    f"prob__{name}"
    for name in target_names
]

prediction_columns = [
    f"pred__{name}"
    for name in target_names
]

trainable_columns = [
    f"trainable__{name}"
    for name in target_names
]

prevalence_columns = [
    f"prevalence__{name}"
    for name in target_names
]

for fold, (_, expected) in FOLDS.items():

    path = (
        IND / "outputs/predictions/locked"
        / f"test_outer_{fold:02d}_predictions.csv"
    )

    verified_source(
        path,
        [prediction_inventory]
    )

    locked = read_csv(
        path,
        usecols=[
            *META,
            "outer_fold",
            "role",
            *probability_columns,
            *prediction_columns,
            *trainable_columns,
            *prevalence_columns
        ]
    )

    check(
        f"Fold {fold}: locked test population",
        len(locked) == expected
        and locked["requirementID"].is_unique
        and locked["outer_fold"].eq(fold).all()
        and locked["role"].eq("test").all()
    )

    rows = texts.loc[
        locked["requirementID"].tolist()
    ]

    check(
        f"Fold {fold}: held-out text project alignment",
        rows["projectID"].tolist()
        == locked["projectID"].tolist()
    )

    check(
        f"Fold {fold}: nonempty operational text",
        rows["requirementText"].str.strip().ne("").all()
    )

    batch = rows[
        "requirementText"
    ].tolist()

    probabilities = {}

    for weighting in WEIGHTS:

        probabilities[weighting] = predict_bundle(
            models[(fold, weighting)],
            batch,
            locked[META],
            fold
        )

    unweighted = models[
        (fold, "UNWEIGHTED")
    ]

    reference = locked[
        probability_columns
    ].to_numpy(dtype=float)

    difference = float(
        np.max(
            np.abs(
                probabilities["UNWEIGHTED"]
                - reference
            )
        )
    )

    check(
        f"Fold {fold}: original B02 probability reproduction",
        difference <= TOLERANCE
    )

    original_prediction = threshold_probabilities(
        probabilities["UNWEIGHTED"],
        0.5
    )

    check(
        f"Fold {fold}: original B02 binary prediction reproduction",
        np.array_equal(
            original_prediction,
            locked[prediction_columns].to_numpy(dtype=int)
        )
    )

    check(
        f"Fold {fold}: original trainability reproduction",
        np.all(
            locked[
                trainable_columns
            ].to_numpy(dtype=bool)
            == unweighted["trainable"]
        )
    )

    check(
        f"Fold {fold}: original prevalence reproduction",
        np.allclose(
            locked[
                prevalence_columns
            ].to_numpy(dtype=float),
            unweighted["training_prevalence"],
            atol=TOLERANCE,
            rtol=0
        )
    )

    reproduction_profiles.append({
        "outer_fold": fold,
        "records": expected,
        "maximum_probability_difference": difference,
        "binary_predictions_reproduced": True,
        "trainability_reproduced": True,
        "prevalence_reproduced": True
    })

    # Weighting changes probabilities, but cannot change the
    # training support and prevalence of each target.

    balanced = models[
        (fold, "BALANCED")
    ]

    check(
        f"Fold {fold}: matched weighting target support",
        np.array_equal(
            balanced["trainable"],
            unweighted["trainable"]
        )
        and np.array_equal(
            balanced["training_prevalence"],
            unweighted["training_prevalence"]
        )
    )

    fold_frames = []

    for configuration in CONFIGURATIONS:

        selected = configuration_register.loc[
            configuration_register["outer_fold"].eq(fold)
            & configuration_register[
                "configuration"
            ].eq(configuration)
        ]

        check(
            f"Fold {fold}/{configuration}: unique locked configuration",
            len(selected) == 1
        )

        row = selected.iloc[0]

        weighting = row["weighting"]

        threshold = float(
            row["classification_threshold"]
        )

        bundle = models[(fold, weighting)]

        p = probabilities[weighting]

        if configuration == "B02":

            # Preserve the exact original reference scores.
            p = reference.copy()

        prediction = threshold_probabilities(
            p,
            threshold
        )

        check(
            f"Fold {fold}/{configuration}: binary predictions",
            prediction.shape == (expected, 49)
            and np.isin(prediction, [0, 1]).all()
        )

        metadata = locked[META].copy()

        metadata["outer_fold"] = fold
        metadata["role"] = "test"
        metadata["configuration"] = configuration
        metadata["weighting"] = weighting
        metadata["selected_C"] = 10.0
        metadata["classification_threshold"] = threshold

        metadata["analysis_role"] = (
            "ORIGINAL_REFERENCE"
            if configuration == "B02"
            else "EXPLORATORY"
        )

        values = {}

        for j, name in enumerate(target_names):

            values[f"prob__{name}"] = p[:, j]

            values[f"pred__{name}"] = (
                prediction[:, j]
            )

            values[f"trainable__{name}"] = np.full(
                expected,
                bool(bundle["trainable"][j])
            )

            values[f"prevalence__{name}"] = np.full(
                expected,
                float(
                    bundle["training_prevalence"][j]
                )
            )

        frame = pd.concat(
            [
                metadata.reset_index(drop=True),
                pd.DataFrame(values)
            ],
            axis=1
        )

        fold_frames.append(frame)

    fold_result = pd.concat(
        fold_frames,
        ignore_index=True
    )

    check(
        f"Fold {fold}: complete configuration population",
        len(fold_result) == expected * 4
        and not fold_result.duplicated(
            ["configuration", "requirementID"]
        ).any()
    )

    output_path = (
        P / f"05B_classifier_predictions_outer_{fold:02d}.csv"
    )

    save_csv(
        output_path,
        fold_result
    )

    prediction_artifacts.append(output_path)

    prediction_frames.append(fold_result)

    print(
        f"Fold {fold} | B02 reproduction={difference:.3e} | "
        f"Predictions={len(fold_result)} | PASS"
    )


# ============================================================
# 9. Lock complete prediction artifacts
# ============================================================

all_predictions = pd.concat(
    prediction_frames,
    ignore_index=True
)

check(
    "Complete held-out prediction records",
    len(all_predictions) == 1726 * 4
)

check(
    "Unique configuration-fold-requirement identities",
    not all_predictions.duplicated(
        [
            "configuration",
            "outer_fold",
            "requirementID"
        ]
    ).any()
)

for identity in CONFIGURATIONS:

    frame = all_predictions.loc[
        all_predictions["configuration"].eq(identity)
    ]

    check(
        f"{identity}: complete held-out population",
        len(frame) == 1726
        and frame["requirementID"].is_unique
    )

check(
    "No gold outcomes in prediction files",
    not any(
        column.startswith("gold_")
        for column in all_predictions.columns
    )
    and "child_exact_set_error"
    not in all_predictions.columns
)

check(
    "Original B02 reproduction complete",
    len(reproduction_profiles) == 3
)

prediction_lock = (
    V / "05B_classifier_prediction_lock.json"
)

save_json(
    prediction_lock,
    {
        "research_name": "DSHC",
        "phase": 11,
        "script": "05B",
        "status": "PREDICTIONS_LOCKED",
        "analysis_role": "EXPLORATORY",
        "heldout_requirements": 1726,
        "classifier_configurations": 4,
        "prediction_records": len(all_predictions),
        "completed_outer_folds": [1, 2, 3],
        "threshold_register_sha256": sha256(
            configuration_path
        ),
        "gold_outcomes_loaded": False,
        "exported_artifacts": [
            {
                "path": relative(path),
                "sha256": sha256(path)
            }
            for path in prediction_artifacts
        ]
    }
)

lock_hash = sha256(
    prediction_lock
)


# ============================================================
# 10. Export refit and validation records
# ============================================================

save_csv(
    T / "05B_final_classifier_fit_profiles.csv",
    pd.DataFrame(fit_profiles)
)

save_csv(
    T / "05B_B02_reproduction_profiles.csv",
    pd.DataFrame(reproduction_profiles)
)

for item in read_json(
    prediction_lock
)["exported_artifacts"]:

    check(
        f"Prediction artifact lock: {item['path']}",
        sha256(resolve(item["path"]))
        == item["sha256"]
    )

for path, digest in SOURCES.items():

    check(
        f"Inherited source preserved: {path}",
        sha256(ROOT / path) == digest
    )

for path, digest in closure_inventory.items():

    check(
        f"Original scientific closure preserved: {relative(path)}",
        sha256(path) == digest
    )

check(
    "Prediction completion lock preserved",
    sha256(prediction_lock) == lock_hash
)

save_csv(
    V / "05B_final_refit_validation_checks.csv",
    pd.DataFrame(CHECKS)
)

manifest = {
    "research_name": "DSHC",
    "phase": 11,
    "script": "05B",
    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),
    "analysis_role": "EXPLORATORY",
    "classifier_refits": FIT_COUNT,
    "binary_logistic_fits": BINARY_FIT_COUNT,
    "serialized_classifier_bundles": len(models),
    "original_B02_reproductions": 3,
    "maximum_B02_probability_difference": max(
        row["maximum_probability_difference"]
        for row in reproduction_profiles
    ),
    "classifier_configurations": 4,
    "development_slots": 2573,
    "heldout_requirements": 1726,
    "prediction_records": len(all_predictions),
    "locked_prediction_artifacts": 3,
    "prediction_lock_sha256": lock_hash,
    "gold_outcomes_loaded": False,
    "heldout_performance_evaluated": False,
    "thresholds_changed": False,
    "primary_classifier_changed": False,
    "frozen_artifacts_modified": False,
    "original_phase10_preserved": True,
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
    V / "05B_final_classifier_refit_manifest.json"
)

manifest_path.write_text(
    json.dumps(
        manifest,
        indent=2
    ) + "\n"
)


# ============================================================
# 11. Final summary
# ============================================================

print("\n" + "=" * 72)
print("05B | FINAL CLASSIFIER REFIT SUMMARY")
print("=" * 72)

print(
    "Final classifier refits        :",
    FIT_COUNT
)

print(
    "Binary logistic fits           :",
    BINARY_FIT_COUNT
)

print(
    "Serialized classifier bundles  :",
    len(models)
)

print("Original B02 reproductions     : 3/3")

print(
    "Maximum B02 probability diff   :",
    f"{manifest['maximum_B02_probability_difference']:.3e}"
)

print("Classifier configurations       : 4")
print("Development slots               : 2573")
print("Held-out requirements           : 1726")

print(
    "Locked prediction records       :",
    len(all_predictions)
)

print("Locked prediction files         : 3")

print(
    "Convergence warnings            :",
    sum(
        row["convergence_warnings"]
        for row in fit_profiles
    )
)

print(
    "Validation checks               :",
    len(CHECKS)
)

print(
    "Failed validation checks        :",
    manifest["failed_validation_checks"]
)

print("\nFINAL CLASSIFIER FIT PROFILES")

print(
    pd.DataFrame(
        fit_profiles
    ).to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nORIGINAL B02 REPRODUCTION")

print(
    pd.DataFrame(
        reproduction_profiles
    ).to_string(index=False)
)

print("\nRESEARCH STATUS")
print("Final classifier refitting    : COMPLETED")
print("Original B02 reproduction     : PASS")
print("Alternative predictions       : LOCKED")
print("Classification thresholds     : PRESERVED")
print("Held-out gold outcomes loaded : NO")
print("Held-out performance evaluated: NO")
print("Research role                 : EXPLORATORY")
print("Original Phase 10 conclusions : PRESERVED")
print("Frozen artifacts modified     : NO")

print("\nPREDICTION LOCK CHECKSUM")
print(lock_hash)

print("\nMANIFEST CHECKSUM")
print(sha256(manifest_path))

print("\n" + "=" * 72)
print("05B | FINAL CLASSIFIER REFITTING COMPLETED")
print("=" * 72)
