import sys
import json
import hashlib
import importlib.util

from pathlib import Path
from time import perf_counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ============================================================
# 11A2B | CONFIGURATION
# ============================================================

START = perf_counter()

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
ADV = ROOT / "experiments/advanced_research"

SCRIPTS = ADV / "scripts"
CONFIGS = ADV / "configs"
VALIDATED = ADV / "outputs/validated"
TABLES = ADV / "outputs/tables"

CONTRACT_PATH = (
    CONFIGS
    / "10B_transformer_empirical_training_contract.json"
)

LOADER_PATH = (
    SCRIPTS
    / "10C_guarded_transformer_development_loader.py"
)

TRAINING_LOCK = (
    VALIDATED
    / "11A2A_distilbert_tuning_prediction_lock.json"
)

TRAINING_MANIFEST = (
    VALIDATED
    / "11A2A_distilbert_hyperparameter_training_manifest.json"
)

EXPECTED_HASHES = {

    CONTRACT_PATH:
        "625d244033888073b452b5fc7f643173c"
        "544f2b45dc8c8a2c0d5b0819d5d3bd3",

    LOADER_PATH:
        "509d36adfde247d4261f5d654af4a75c8"
        "f87b5cb22000b27859f3b4830b6f283",

    TRAINING_LOCK:
        "51fc6d531b80d74d801f860d98a7e599"
        "1f5ba019655dbc7872b51e52ec67ba38",

    TRAINING_MANIFEST:
        "7f36034ea9fff1846200d821d504f340"
        "fe79c477cfde21d448df8cb58065ddca"
}

GRID = [

    0.01, 0.02, 0.03, 0.04,

    0.05, 0.075, 0.10, 0.15,

    0.20, 0.25, 0.30, 0.35,

    0.40, 0.45, 0.50, 0.55,

    0.60, 0.65, 0.70, 0.75,

    0.80, 0.85, 0.90, 0.95,

    0.975, 0.99
]

CONFIGURATIONS = {

    "C01": (1e-5, "UNWEIGHTED"),

    "C02": (
        1e-5,
        "CLIPPED_NEGATIVE_TO_POSITIVE_RATIO"
    ),

    "C03": (2e-5, "UNWEIGHTED"),

    "C04": (
        2e-5,
        "CLIPPED_NEGATIVE_TO_POSITIVE_RATIO"
    )
}

STRATEGIES = [

    "FIXED_0_5",

    "GLOBAL_TUNED",

    "LEVEL_SPECIFIC_TUNED",

    "REGULARIZED_PER_LABEL"
]

MINIMUM_POSITIVE_SUPPORT = 10
MINIMUM_NEGATIVE_SUPPORT = 10

REGULARIZATION = 0.5
TOL = 1e-12

CHECKS = 0

SCORE_RECORDS = []
CONFIGURATION_RECORDS = []
SELECTED_RECORDS = []
THRESHOLD_RECORDS = []

OUTPUTS = {

    "evaluations": (
        TABLES
        / "11A2B_A06_threshold_evaluations.csv"
    ),

    "configurations": (
        TABLES
        / "11A2B_A06_configuration_results.csv"
    ),

    "selected": (
        TABLES
        / "11A2B_A06_selected_configurations.csv"
    ),

    "thresholds": (
        TABLES
        / "11A2B_A06_selected_thresholds.csv"
    ),

    "lock": (
        VALIDATED
        / "11A2B_A06_configuration_selection_lock.json"
    ),

    "manifest": (
        VALIDATED
        / "11A2B_distilbert_configuration_selection_manifest.json"
    )
}


# ============================================================
# VALIDATION UTILITIES
# ============================================================

def require(name, condition):

    global CHECKS

    CHECKS += 1

    if not condition:
        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:

        for block in iter(
            lambda: stream.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def verify(path, expected):

    require(
        f"Available file: {path.name}",
        path.is_file()
    )

    require(
        f"Verified checksum: {path.name}",
        sha256(path) == expected
    )


def verify_artifact(record):

    path = ROOT / record["path"]

    verify(
        path,
        record["sha256"]
    )

    require(
        "Original artifact size",
        path.stat().st_size
        == record["size_bytes"]
    )

    return path


def artifact(path):

    return {

        "path": str(path.relative_to(ROOT)),

        "sha256": sha256(path),

        "size_bytes": path.stat().st_size
    }


def save_json(path, data):

    with path.open(
        "x",
        encoding="utf-8"
    ) as stream:

        json.dump(
            data,
            stream,
            indent=2
        )

        stream.write("\n")


def save_csv(path, records):

    with path.open(
        "x",
        encoding="utf-8"
    ) as stream:

        pd.DataFrame(records).to_csv(
            stream,
            index=False
        )


def check_isolation(first, second):

    for name in [

        "requirementID",

        "projectID",

        "leakage_group"
    ]:

        require(

            f"Partition isolation: {name}",

            set(first[name]).isdisjoint(
                second[name]
            )
        )


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def f1_metrics(gold, predicted):

    gold = np.asarray(
        gold,
        dtype=bool
    )

    predicted = np.asarray(
        predicted,
        dtype=bool
    )

    require(

        "Metric matrix alignment",

        gold.shape == predicted.shape
    )

    tp = np.sum(
        gold & predicted,
        axis=0
    )

    fp = np.sum(
        ~gold & predicted,
        axis=0
    )

    fn = np.sum(
        gold & ~predicted,
        axis=0
    )

    denominator = (
        2 * tp + fp + fn
    )

    per_label = np.divide(

        2 * tp,

        denominator,

        out=np.zeros(
            len(tp),
            dtype=float
        ),

        where=denominator > 0
    )

    total = denominator.sum()

    micro_f1 = (

        2 * tp.sum() / total

        if total > 0

        else 0.0
    )

    return {

        "micro_f1": float(micro_f1),

        "macro_f1": float(
            per_label.mean()
        )
    }


def evaluate_threshold(
    gold,
    probabilities,
    threshold
):

    predictions = (
        probabilities >= threshold
    )

    parent = f1_metrics(

        gold[:, :9],

        predictions[:, :9]
    )

    child = f1_metrics(

        gold[:, 9:],

        predictions[:, 9:]
    )

    return {

        "parent_micro_f1":
            parent["micro_f1"],

        "parent_macro_f1":
            parent["macro_f1"],

        "child_micro_f1":
            child["micro_f1"],

        "child_macro_f1":
            child["macro_f1"]
    }


# ============================================================
# DETERMINISTIC SELECTION RULES
# ============================================================

def best_threshold(scores):

    maximum = max(

        score

        for threshold, score in scores
    )

    tied = [

        threshold

        for threshold, score in scores

        if abs(score - maximum) <= TOL
    ]

    return min(

        tied,

        key=lambda threshold: (

            round(abs(threshold - 0.5), 12),

            -threshold
        )
    )


def select_configuration(records):

    best_micro = max(

        row["mean_child_micro_f1"]

        for row in records
    )

    tied_micro = [

        row

        for row in records

        if abs(

            row["mean_child_micro_f1"]

            - best_micro

        ) <= TOL
    ]

    best_macro = max(

        row["mean_child_macro_f1"]

        for row in tied_micro
    )

    candidates = [

        row

        for row in tied_micro

        if abs(

            row["mean_child_macro_f1"]

            - best_macro

        ) <= TOL
    ]

    return min(

        candidates,

        key=lambda row: (

            row["learning_rate"],

            row["weighting"] != "UNWEIGHTED"
        )
    )


# ============================================================
# VERIFY ORIGINAL RESEARCH ARTIFACTS
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("11A2B | DISTILBERT CONFIGURATION SELECTION")
print("=" * 72)

for path, checksum in EXPECTED_HASHES.items():

    verify(path, checksum)

for path in OUTPUTS.values():

    require(

        f"New output artifact: {path.name}",

        not path.exists()
    )

require(

    "Approved threshold grid",

    len(GRID) == 26

    and len(set(GRID)) == 26

    and 0.5 in GRID
)

lock = json.loads(
    TRAINING_LOCK.read_text()
)

training_manifest = json.loads(
    TRAINING_MANIFEST.read_text()
)

require(

    "Complete tuning population",

    lock["successful_tuning_fits"]

    == training_manifest["successful_tuning_fits"]

    == 144
)

require(

    "Training manifest lock alignment",

    training_manifest["training_lock_sha256"]

    == sha256(TRAINING_LOCK)
)

require(

    "No previous threshold selection",

    lock["threshold_selection_performed"]
    is False
)

print("\nOriginal tuning prediction lock: VERIFIED")
print("Approved transformer protocol: VERIFIED")
print("Guarded development loader: VERIFIED")


# ============================================================
# LOAD GUARDED DEVELOPMENT INTERFACE
# ============================================================

spec = importlib.util.spec_from_file_location(

    "dshc_transformer_guard",

    LOADER_PATH
)

loader_module = importlib.util.module_from_spec(
    spec
)

sys.modules[spec.name] = loader_module

spec.loader.exec_module(loader_module)

GuardedTransformerLoader = (
    loader_module.GuardedTransformerLoader
)


# ============================================================
# REGISTER LOCKED TUNING PREDICTIONS
# ============================================================

jobs = {}

for entry in lock["jobs"]:

    job = entry["job"]

    key = (

        job["outer_fold"],

        job["crossfit_fold"],

        job["tuning_fold"],

        job["configuration_id"]
    )

    require(
        "Unique tuning prediction context",
        key not in jobs
    )

    require(
        "A06 tuning model",
        job["model_id"] == "A06"
    )

    require(
        "Approved tuning seed",
        job["seed"] == 42
    )

    require(

        "Approved hyperparameter configuration",

        (

            job["learning_rate"],

            job["weighting"]

        ) == CONFIGURATIONS[
            job["configuration_id"]
        ]
    )

    verify_artifact(
        entry["job_lock"]
    )

    verify_artifact(
        entry["probabilities"]
    )

    verify_artifact(
        entry["alignment"]
    )

    jobs[key] = entry

require(

    "144 verified tuning prediction jobs",

    len(jobs) == 144
)


# ============================================================
# LOAD MATCHED LOCKED VALIDATION PREDICTIONS
# ============================================================

def load_predictions(
    entry,
    validation,
    training,
    target_names
):

    probability_path = verify_artifact(

        entry["probabilities"]
    )

    alignment_path = verify_artifact(

        entry["alignment"]
    )

    alignment = pd.read_csv(

        alignment_path,

        dtype=str,

        keep_default_na=False
    )

    metadata = validation.metadata.reset_index(
        drop=True
    )

    for field in [

        "requirementID",

        "projectID",

        "leakage_group"
    ]:

        require(

            f"Validation prediction alignment: {field}",

            alignment[field].tolist()

            == metadata[field].astype(str).tolist()
        )

    require(

        "Prediction row order",

        np.array_equal(

            alignment[
                "prediction_row_index"
            ].astype(int).to_numpy(),

            np.arange(len(metadata))
        )
    )

    with np.load(

        probability_path,

        allow_pickle=False

    ) as archive:

        probabilities = archive[
            "probabilities"
        ].copy()

        require(

            "Original 49-target order",

            archive["target_columns"].tolist()

            == target_names
        )

        trainable = archive["trainable"]

        prevalence = archive[
            "training_prevalence"
        ]

        training_gold = (
            training.targets.to_numpy(
                dtype=int
            )
        )

        positive = training_gold.sum(
            axis=0
        )

        expected_trainable = (

            (positive > 0)

            & (positive < len(training_gold))
        )

        require(

            "Training target mask reproduced",

            np.array_equal(

                trainable,

                expected_trainable
            )
        )

        require(

            "Training prevalence reproduced",

            np.allclose(

                prevalence,

                positive / len(training_gold),

                rtol=0,

                atol=1e-7
            )
        )

        require(

            "Constant target fallback reproduced",

            np.all(

                probabilities[:, ~expected_trainable]

                == prevalence[~expected_trainable]
            )
        )

    require(

        "Validation probability dimensions",

        probabilities.shape == (
            len(metadata),
            49
        )
    )

    require(

        "Finite valid probabilities",

        np.isfinite(probabilities).all()

        and (

            (probabilities >= 0)

            & (probabilities <= 1)

        ).all()
    )

    return probabilities


# ============================================================
# REGISTER FOUR THRESHOLD STRATEGIES
# ============================================================

def register_thresholds(
    selected,
    observations,
    scope_batch,
    target_names,
    context
):

    global_threshold = selected[
        "selected_global_threshold"
    ]

    parent_scores = []

    for threshold in GRID:

        values = [

            evaluate_threshold(

                observation["gold"],

                observation["probabilities"],

                threshold

            )["parent_micro_f1"]

            for observation in observations
        ]

        parent_scores.append((

            threshold,

            float(np.mean(values))
        ))

    parent_threshold = best_threshold(
        parent_scores
    )

    pooled_gold = np.concatenate([

        item["gold"]

        for item in observations

    ], axis=0)

    pooled_probabilities = np.concatenate([

        item["probabilities"]

        for item in observations

    ], axis=0)

    scope_gold = scope_batch.targets.to_numpy(
        dtype=int
    )

    positive = scope_gold.sum(axis=0)

    negative = len(scope_gold) - positive

    require(

        "Complete pooled tuning population",

        len(pooled_gold) == len(scope_gold)
    )

    require(

        "Pooled target support reconciliation",

        np.array_equal(

            pooled_gold.sum(axis=0),

            positive
        )
    )

    for index, target in enumerate(target_names):

        level = (

            "parent"

            if index < 9

            else "child"
        )

        level_threshold = (

            parent_threshold

            if index < 9

            else global_threshold
        )

        trainable = bool(

            positive[index] > 0

            and negative[index] > 0
        )

        supported = bool(

            positive[index] >= MINIMUM_POSITIVE_SUPPORT

            and negative[index] >= MINIMUM_NEGATIVE_SUPPORT
        )

        label_optimum = None

        regularized = level_threshold

        label_status = "LEVEL_FALLBACK"

        if not trainable:

            label_status = "CONSTANT_TARGET"

        elif supported:

            label_scores = []

            for threshold in GRID:

                metric = f1_metrics(

                    pooled_gold[
                        :, index:index + 1
                    ],

                    pooled_probabilities[
                        :, index:index + 1
                    ] >= threshold
                )

                label_scores.append((

                    threshold,

                    metric["micro_f1"]
                ))

            label_optimum = best_threshold(
                label_scores
            )

            regularized = (

                REGULARIZATION
                * label_optimum

                + (1 - REGULARIZATION)
                * level_threshold
            )

            label_status = "REGULARIZED_LABEL"

        thresholds = {

            "FIXED_0_5": 0.5,

            "GLOBAL_TUNED": global_threshold,

            "LEVEL_SPECIFIC_TUNED": level_threshold,

            "REGULARIZED_PER_LABEL": regularized
        }

        for strategy, threshold in thresholds.items():

            require(

                "Valid selected threshold",

                0 < threshold < 1
            )

            THRESHOLD_RECORDS.append({

                **context,

                "model_id": "A06",

                "configuration_id": (
                    selected["configuration_id"]
                ),

                "learning_rate": (
                    selected["learning_rate"]
                ),

                "weighting": selected["weighting"],

                "selection_seed": 42,

                "strategy": strategy,

                "target_index": index,

                "target": target,

                "level": level,

                "threshold": float(threshold),

                "trainable": trainable,

                "development_positive_support": int(
                    positive[index]
                ),

                "development_negative_support": int(
                    negative[index]
                ),

                "label_optimal_threshold": (

                    label_optimum

                    if strategy == "REGULARIZED_PER_LABEL"

                    else None
                ),

                "threshold_status": (

                    label_status

                    if strategy == "REGULARIZED_PER_LABEL"

                    else strategy
                )
            })

    return parent_threshold


# ============================================================
# SCOPE-SPECIFIC CONFIGURATION SELECTION
# ============================================================

def tune_scope(
    loader,
    outer_fold,
    crossfit_fold=None
):

    final_refit = crossfit_fold is None

    scope = (

        "final_refit_tuning"

        if final_refit

        else "nested_tuning"
    )

    context = {

        "outer_fold": outer_fold,

        "crossfit_fold": crossfit_fold,

        "scope": scope
    }

    scope_batch = loader.load_fit(

        "outer" if final_refit else "crossfit",

        crossfit_fold=crossfit_fold
    )

    scope_batch.require_fit()

    target_names = list(
        scope_batch.targets.columns
    )

    require(

        "49 registered classification targets",

        len(target_names) == 49
    )

    scope_ids = (

        scope_batch.metadata[
            "requirementID"
        ].astype(str).tolist()
    )

    scope_gold = scope_batch.targets.to_numpy(
        dtype=int
    )

    scope_lookup = {

        identifier: scope_gold[index]

        for index, identifier in enumerate(
            scope_ids
        )
    }

    observations = {

        config_id: []

        for config_id in CONFIGURATIONS
    }

    seen_validation = []

    for tuning_fold in [1, 2, 3]:

        training = loader.load_fit(

            scope,

            crossfit_fold=crossfit_fold,

            tuning_fold=tuning_fold
        )

        validation = loader.load_validation(

            scope,

            crossfit_fold=crossfit_fold,

            tuning_fold=tuning_fold
        )

        training.require_fit()

        check_isolation(

            training.metadata,

            validation.metadata
        )

        require(

            "Training taxonomy alignment",

            list(training.targets.columns)

            == target_names
        )

        require(

            "Validation taxonomy alignment",

            list(validation.targets.columns)

            == target_names
        )

        training_ids = set(

            training.metadata[
                "requirementID"
            ].astype(str)
        )

        validation_ids = (

            validation.metadata[
                "requirementID"
            ].astype(str).tolist()
        )

        require(

            "Complete scope partition",

            training_ids.union(
                validation_ids
            ) == set(scope_ids)
        )

        require(

            "Nonoverlapping tuning validation folds",

            set(seen_validation).isdisjoint(
                validation_ids
            )
        )

        seen_validation.extend(
            validation_ids
        )

        gold = validation.targets.to_numpy(
            dtype=int
        )

        require(

            "Binary validation targets",

            np.isin(gold, [0, 1]).all()
        )

        require(

            "Original validation label alignment",

            np.array_equal(

                gold,

                np.asarray([

                    scope_lookup[item]

                    for item in validation_ids
                ])
            )
        )

        for config_id in CONFIGURATIONS:

            key = (

                outer_fold,

                crossfit_fold,

                tuning_fold,

                config_id
            )

            require(
                "Required tuning prediction available",
                key in jobs
            )

            entry = jobs[key]

            require(

                "Registered tuning scope",

                entry["job"]["stage"] == scope
            )

            probabilities = load_predictions(

                entry,

                validation,

                training,

                target_names
            )

            observations[config_id].append({

                "tuning_fold": tuning_fold,

                "gold": gold,

                "probabilities": probabilities
            })

    require(

        "Complete nonoverlapping tuning coverage",

        len(seen_validation) == len(scope_ids)

        and set(seen_validation) == set(scope_ids)
    )

    results = []

    for config_id, configuration in CONFIGURATIONS.items():

        rate, weighting = configuration

        data = observations[config_id]

        require(

            "Three matched tuning folds",

            len(data) == 3
        )

        means = {}

        for threshold in GRID:

            rows = []

            for observation in data:

                metrics = evaluate_threshold(

                    observation["gold"],

                    observation["probabilities"],

                    threshold
                )

                SCORE_RECORDS.append({

                    **context,

                    "model_id": "A06",

                    "configuration_id": config_id,

                    "learning_rate": rate,

                    "weighting": weighting,

                    "tuning_fold": (
                        observation["tuning_fold"]
                    ),

                    "threshold": threshold,

                    **metrics
                })

                rows.append(metrics)

            means[threshold] = {

                field: float(np.mean([

                    row[field]

                    for row in rows
                ]))

                for field in rows[0]
            }

        selected_threshold = best_threshold([

            (

                threshold,

                metrics["child_micro_f1"]
            )

            for threshold, metrics in means.items()
        ])

        selected_metrics = means[
            selected_threshold
        ]

        results.append({

            **context,

            "model_id": "A06",

            "configuration_id": config_id,

            "learning_rate": rate,

            "weighting": weighting,

            "selection_seed": 42,

            "selected_global_threshold": (
                selected_threshold
            ),

            "mean_child_micro_f1": (

                selected_metrics["child_micro_f1"]
            ),

            "mean_child_macro_f1": (

                selected_metrics["child_macro_f1"]
            ),

            "mean_parent_micro_f1": (

                selected_metrics["parent_micro_f1"]
            ),

            "fixed_05_child_micro_f1": (

                means[0.5]["child_micro_f1"]
            ),

            "threshold_tuning_gain": (

                selected_metrics["child_micro_f1"]

                - means[0.5]["child_micro_f1"]
            )
        })

    selected = select_configuration(
        results
    ).copy()

    selected["selected_parent_threshold"] = (
        register_thresholds(

            selected,

            observations[
                selected["configuration_id"]
            ],

            scope_batch,

            target_names,

            context
        )
    )

    SELECTED_RECORDS.append(
        selected
    )

    for row in results:

        CONFIGURATION_RECORDS.append({

            **row,

            "selected": (

                row["configuration_id"]

                == selected["configuration_id"]
            )
        })

    scope_name = (

        "FINAL"

        if final_refit

        else f"CF{crossfit_fold}"
    )

    print(

        f"Outer {outer_fold} | "

        f"{scope_name} | "

        f"{selected['configuration_id']} | "

        f"Threshold={selected['selected_global_threshold']:.3f} | "

        f"Micro-F1={selected['mean_child_micro_f1']:.6f}",

        flush=True
    )


# ============================================================
# EXECUTE ALL 12 TUNING SCOPES
# ============================================================

print("\nStarting locked prediction evaluation")

for outer in [1, 2, 3]:

    loader = GuardedTransformerLoader(

        "A06",

        outer
    )

    for crossfit in [1, 2, 3]:

        tune_scope(

            loader,

            outer,

            crossfit_fold=crossfit
        )

    tune_scope(

        loader,

        outer,

        crossfit_fold=None
    )


# ============================================================
# VERIFY COMPLETE EXPERIMENTAL ACCOUNTING
# ============================================================

require(

    "Expected threshold evaluations",

    len(SCORE_RECORDS) == 3744
)

require(

    "Expected configuration comparisons",

    len(CONFIGURATION_RECORDS) == 48
)

require(

    "Expected selected configurations",

    len(SELECTED_RECORDS) == 12
)

require(

    "Expected selected threshold records",

    len(THRESHOLD_RECORDS) == 2352
)

selected_frame = pd.DataFrame(
    SELECTED_RECORDS
)

threshold_frame = pd.DataFrame(
    THRESHOLD_RECORDS
)

require(

    "Unique threshold registration",

    not threshold_frame.duplicated(

        subset=[

            "outer_fold",

            "crossfit_fold",

            "scope",

            "strategy",

            "target_index"
        ]

    ).any()
)

require(

    "Complete threshold strategy register",

    set(threshold_frame["strategy"])

    == set(STRATEGIES)
)

require(

    "One selected configuration per scope",

    pd.DataFrame(

        CONFIGURATION_RECORDS

    )["selected"].sum() == 12
)


# ============================================================
# SAVE SELECTION ARTIFACTS
# ============================================================

save_csv(

    OUTPUTS["evaluations"],

    SCORE_RECORDS
)

save_csv(

    OUTPUTS["configurations"],

    CONFIGURATION_RECORDS
)

save_csv(

    OUTPUTS["selected"],

    SELECTED_RECORDS
)

save_csv(

    OUTPUTS["thresholds"],

    THRESHOLD_RECORDS
)

selection_lock = {

    "research_name": "DSHC",

    "phase": 13,

    "stage": "11A2B",

    "model_id": "A06",

    "analysis_role": "EXPLORATORY",

    "selection_seed": 42,

    "repeat_training_seeds": [

        42, 123, 2026
    ],

    "source_prediction_lock_sha256": (
        sha256(TRAINING_LOCK)
    ),

    "selected_configurations": (
        artifact(OUTPUTS["selected"])
    ),

    "selected_thresholds": (
        artifact(OUTPUTS["thresholds"])
    ),

    "threshold_strategies": STRATEGIES,

    "threshold_grid": GRID,

    "threshold_reselection_for_repeat_seeds": False,

    "primary_classifier_selected": False,

    "outer_test_outcomes_accessed": False
}

save_json(

    OUTPUTS["lock"],

    selection_lock
)

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "stage": "11A2B",

    "model_id": "A06",

    "analysis_role": "EXPLORATORY",

    "script": Path(__file__).name,

    "script_sha256": sha256(
        Path(__file__)
    ),

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "selection_seed": 42,

    "verified_tuning_prediction_jobs": 144,

    "threshold_evaluations": len(
        SCORE_RECORDS
    ),

    "configuration_comparisons": len(
        CONFIGURATION_RECORDS
    ),

    "selected_configurations": len(
        SELECTED_RECORDS
    ),

    "registered_thresholds": len(
        THRESHOLD_RECORDS
    ),

    "selection_lock_sha256": (
        sha256(OUTPUTS["lock"])
    ),

    "additional_empirical_training": False,

    "heldout_outcomes_accessed": False,

    "primary_classifier_selected": False,

    "frozen_artifacts_modified": False,

    "validation_checks": CHECKS,

    "failed_validation_checks": 0,

    "execution_seconds": (
        perf_counter() - START
    ),

    "verified_inputs": {

        str(path.relative_to(ROOT)): checksum

        for path, checksum in EXPECTED_HASHES.items()
    },

    "exported_artifacts": [

        artifact(path)

        for name, path in OUTPUTS.items()

        if name != "manifest"
    ]
}

save_json(

    OUTPUTS["manifest"],

    manifest
)


# ============================================================
# COMPACT FINAL REPORT
# ============================================================

print("\n" + "=" * 72)
print("11A2B | FINAL CONFIGURATION SELECTION SUMMARY")
print("=" * 72)

print("Verified tuning prediction jobs : 144")
print("Threshold evaluations           : 3744")
print("Configuration comparisons       : 48")
print("Selected configurations         : 12")
print("Threshold strategies            : 4")
print("Registered thresholds           : 2352")

print(

    "Validation checks               :",

    CHECKS
)

print("Failed validation checks        : 0")

print("\nSELECTED CONFIGURATION COUNTS")

print(

    selected_frame[
        "configuration_id"
    ].value_counts().sort_index().to_string()
)

print("\nFINAL-REFIT TUNING RESULTS")

final_results = selected_frame[

    selected_frame["scope"]

    == "final_refit_tuning"
]

print(

    final_results[[

        "outer_fold",

        "configuration_id",

        "selected_global_threshold",

        "mean_child_micro_f1",

        "mean_child_macro_f1"

    ]].to_string(

        index=False,

        float_format=lambda value: (
            f"{value:.6f}"
        )
    )
)

print(

    "\nMean final-refit tuning micro-F1:",

    f"{final_results['mean_child_micro_f1'].mean():.6f}"
)

print("\nRESEARCH STATUS")
print("A06 configuration selection     : COMPLETED")
print("Threshold optimization          : COMPLETED")
print("Selected thresholds             : LOCKED")
print("Three-seed cross-fitting         : READY")
print("Additional model training       : NO")
print("Outer test outcomes accessed     : NO")
print("Primary classifier selected      : NO")
print("Frozen artifacts modified        : NO")

print("\nSELECTION LOCK CHECKSUM")

print(
    sha256(OUTPUTS["lock"])
)

print("\nMANIFEST CHECKSUM")

print(
    sha256(OUTPUTS["manifest"])
)

print("=" * 72)
print("11A2B | DISTILBERT CONFIGURATION SELECTION COMPLETED")
print("=" * 72)
