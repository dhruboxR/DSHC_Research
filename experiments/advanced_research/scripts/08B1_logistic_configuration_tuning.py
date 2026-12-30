from pathlib import Path
from datetime import datetime, timezone
from itertools import product
from collections import Counter
from time import perf_counter

import gc
import hashlib
import importlib.util
import json
import os
import sys
import warnings


# ============================================================
# 0. RESOURCE RESTRICTIONS
# ============================================================

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from scipy.sparse import hstack

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[3]

ADV = ROOT / "experiments/advanced_research"

S = ADV / "scripts"
C = ADV / "configs"
T = ADV / "outputs/tables"
V = ADV / "outputs/validated"

BASE = ROOT / "experiments/baselines/scripts"

MANIFEST = (

    V / "08B1_logistic_configuration_tuning_manifest.json"
)

OUTPUTS = {

    "fits":
        T / "08B1_logistic_fit_diagnostics.csv",

    "scores":
        T / "08B1_logistic_threshold_evaluations.csv",

    "configurations":
        T / "08B1_logistic_configuration_results.csv",

    "selected":
        T / "08B1_logistic_selected_configurations.csv",

    "thresholds":
        T / "08B1_logistic_selected_thresholds.csv"
}

SOURCES = {}

FIT_RECORDS = []
SCORE_RECORDS = []
CONFIGURATION_RECORDS = []
SELECTED_RECORDS = []
THRESHOLD_RECORDS = []

FOLDS = [1, 2, 3]

TOL = 1e-12


def require(name, condition):

    if not condition:

        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(

            lambda: file.read(1024 * 1024),

            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def register(path):

    path = Path(path).resolve()

    require(

        f"Source file exists: {path.name}",

        path.is_file()
    )

    digest = sha256(path)

    require(

        f"Source unchanged: {path.name}",

        str(path) not in SOURCES

        or SOURCES[str(path)] == digest
    )

    SOURCES[str(path)] = digest

    return path


def verify(path, expected):

    path = register(path)

    require(

        f"Checksum verified: {path.name}",

        SOURCES[str(path)] == expected
    )

    return path


def json_document(path):

    return json.loads(
        path.read_text()
    )


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("08B1 | OPTIMIZED TF-IDF LOGISTIC CONFIGURATION TUNING")
print("=" * 72)

STARTED = perf_counter()

require(

    "Stage not previously completed",

    not MANIFEST.exists()

    and not any(

        path.exists()

        for path in OUTPUTS.values()
    )
)


# ============================================================
# 1. APPROVED PROTOCOL AND GUARDED LOADER
# ============================================================

previous_path = verify(

    V / "08A3_guarded_development_loader_manifest.json",

    "cc447de984267285cae94c27567c4b4009d8dd768f05a4642040e52918143e6f"
)

previous = json_document(
    previous_path
)

require(

    "Guarded loader verification complete",

    previous["verified_batch_contexts"] == 21

    and previous["prohibited_operations_rejected"] == 15
)

for artifact in previous[
    "exported_artifacts"
]:

    verify(

        ROOT / artifact["path"],

        artifact["sha256"]
    )

approval = json_document(

    verify(

        C / "07D_approved_experimental_protocol.json",

        "d4c37d4e2288d3949e74c803d7a12b8ffef85a2ca5fd267b66303ace48c9e01a"
    )
)

require(

    "A01 development training authorized",

    approval["model_authorizations"]["A01"][
        "development_training"
    ]
)

require(

    "Held-out outcomes prohibited",

    not approval["global_restrictions"][
        "heldout_outcome_access_authorized"
    ]
)

protocol = json_document(

    verify(

        C / "07C_model_specific_protocol.json",

        "734a2d7e4b199c92492858e4878ad881385e0f284d9eb526ce18769a77a13399"
    )
)

loader_path = (

    S / "08A3_guarded_development_loader.py"
).resolve()

registered = {

    digest

    for name, digest in previous[
        "source_artifacts"
    ].items()

    if Path(name).resolve() == loader_path
}

require(

    "Unique guarded loader checksum",

    len(registered) == 1
)

verify(

    loader_path,

    next(iter(registered))
)

spec = importlib.util.spec_from_file_location(

    "dshc_guarded_development_loader",

    loader_path
)

module = importlib.util.module_from_spec(spec)

sys.modules[spec.name] = module

spec.loader.exec_module(module)

GuardedDevelopmentLoader = (

    module.GuardedDevelopmentLoader
)

utility_path = verify(

    BASE / "dshc_training_preprocessing.py",

    "e441a16b75738267e5c8447fc793d86a3fb94e9da602560485000b93c2bdee84"
)

sys.path.insert(

    0,

    str(BASE)
)

import dshc_training_preprocessing as preprocessing

require(

    "Verified preprocessing module imported",

    Path(preprocessing.__file__).resolve()

    == utility_path.resolve()
)

print("Approved protocol integrity: PASS")
print("Guarded loader integrity: PASS")
print("Original target handling: VERIFIED")


# ============================================================
# 2. RECOVER REGISTERED SEARCH SPACE
# ============================================================

TRADITIONAL = protocol["traditional_models"]

THRESHOLD_POLICY = protocol[
    "threshold_optimization"
]

GRID = THRESHOLD_POLICY["grid"]

CONFIGS = [

    {

        "C": float(c),

        "weighting": (

            "UNWEIGHTED"

            if weighting is None

            else "BALANCED"
        ),

        "representation": representation
    }

    for c, weighting, representation in product(

        TRADITIONAL["regularization_C"],

        TRADITIONAL["class_weight"],

        TRADITIONAL["representations"]
    )
]

require(

    "Registered configuration count",

    len(CONFIGS) == 20
)

require(

    "Registered threshold count",

    len(GRID) == 26
)

print("Classifier configurations:", len(CONFIGS))
print("Threshold candidates:", len(GRID))
print("Expected pipeline fits: 720")


def config_key(config):

    return (

        config["C"],

        config["weighting"],

        config["representation"]
    )


# ============================================================
# 3. TRAINING-ONLY TF-IDF REPRESENTATION
# ============================================================

def vectorizer_from_policy(policy):

    params = dict(policy)

    params["ngram_range"] = tuple(

        params["ngram_range"]
    )

    return TfidfVectorizer(**params)


def build_representations(fit, validation):

    fit.require_fit()

    require(

        "Training and validation fold aligned",

        fit.outer_fold == validation.outer_fold
    )

    require(

        "Training and validation requirements disjoint",

        set(

            fit.metadata["requirementID"]

        ).isdisjoint(

            validation.metadata["requirementID"]
        )
    )

    require(

        "Training and validation projects disjoint",

        set(

            fit.metadata["projectID"]

        ).isdisjoint(

            validation.metadata["projectID"]
        )
    )

    require(

        "Training and validation leakage groups disjoint",

        set(

            fit.metadata["leakage_group"]

        ).isdisjoint(

            validation.metadata["leakage_group"]
        )
    )

    word = vectorizer_from_policy(

        TRADITIONAL["word_tfidf"]
    )

    character = vectorizer_from_policy(

        TRADITIONAL["character_tfidf"]
    )

    word_fit = word.fit_transform(

        fit.text.tolist()
    )

    word_validation = word.transform(

        validation.text.tolist()
    )

    char_fit = character.fit_transform(

        fit.text.tolist()
    )

    char_validation = character.transform(

        validation.text.tolist()
    )

    combined_fit = normalize(

        hstack(

            [word_fit, char_fit],

            format="csr"
        ),

        norm="l2",

        copy=False
    )

    combined_validation = normalize(

        hstack(

            [word_validation, char_validation],

            format="csr"
        ),

        norm="l2",

        copy=False
    )

    return {

        "WORD_ONLY": (

            word_fit,

            word_validation
        ),

        "WORD_AND_CHARACTER": (

            combined_fit,

            combined_validation
        )
    }


# ============================================================
# 4. LOGISTIC REGRESSION FITTING
# ============================================================

def fit_and_predict(

    fit,

    validation,

    matrices,

    config,

    scope,

    outer_fold,

    crossfit_fold,

    tuning_fold
):

    fit.require_fit()

    started = perf_counter()

    x_fit, x_validation = matrices[

        config["representation"]
    ]

    profile = preprocessing.training_target_profile(

        fit
    )

    mask = profile["trainable"].to_numpy(

        dtype=bool
    )

    y_fit = fit.targets.to_numpy(

        dtype=int
    )

    columns = np.flatnonzero(mask)

    predicted = np.empty(

        (validation.size, len(columns)),

        dtype=float
    )

    weighting = (

        None

        if config["weighting"] == "UNWEIGHTED"

        else "balanced"
    )

    with warnings.catch_warnings(record=True) as captured:

        warnings.simplefilter("always")

        for position, target_index in enumerate(columns):

            classifier = LogisticRegression(

                C=config["C"],

                solver=TRADITIONAL[
                    "logistic_regression"
                ]["solver"],

                penalty="l2",

                max_iter=TRADITIONAL[
                    "logistic_regression"
                ]["max_iter"],

                class_weight=weighting,

                random_state=42
            )

            classifier.fit(

                x_fit,

                y_fit[:, target_index]
            )

            positive_column = np.flatnonzero(

                classifier.classes_ == 1
            )

            require(

                "Unique positive probability column",

                len(positive_column) == 1
            )

            predicted[:, position] = (

                classifier.predict_proba(

                    x_validation

                )[:, positive_column[0]]
            )

    probabilities = (

        preprocessing.restore_full_probabilities(

            predicted,

            profile,

            validation.size
        )
    )

    require(

        "Complete 49-target probabilities",

        probabilities.shape == (

            validation.size,

            49
        )
    )

    warning_categories = Counter(

        item.category.__name__

        for item in captured
    )

    convergence_count = sum(

        issubclass(

            item.category,

            ConvergenceWarning
        )

        for item in captured
    )

    FIT_RECORDS.append({

        "model_id": "A01",

        "scope": scope,

        "outer_fold": outer_fold,

        "crossfit_fold": crossfit_fold,

        "tuning_fold": tuning_fold,

        **config,

        "training_records": fit.size,

        "validation_records": validation.size,

        "feature_dimensions": x_fit.shape[1],

        "binary_models_fitted": len(columns),

        "constant_targets": 49 - len(columns),

        "convergence_warnings": convergence_count,

        "warning_categories": json.dumps(

            dict(warning_categories),

            sort_keys=True
        ),

        "fit_seconds": perf_counter() - started
    })

    return probabilities


# ============================================================
# 5. CLASSIFICATION METRICS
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

    denominator = 2 * tp + fp + fn

    label_f1 = np.divide(

        2 * tp,

        denominator,

        out=np.zeros(

            len(tp),

            dtype=float
        ),

        where=denominator > 0
    )

    total = denominator.sum()

    micro = (

        float(2 * tp.sum() / total)

        if total > 0

        else 0.0
    )

    return {

        "micro_f1": micro,

        "macro_f1": float(label_f1.mean())
    }


def evaluate_threshold(gold, probabilities, threshold):

    predicted = probabilities >= threshold

    parent = f1_metrics(

        gold[:, :9],

        predicted[:, :9]
    )

    child = f1_metrics(

        gold[:, 9:],

        predicted[:, 9:]
    )

    return {

        "parent_micro_f1": parent["micro_f1"],

        "parent_macro_f1": parent["macro_f1"],

        "child_micro_f1": child["micro_f1"],

        "child_macro_f1": child["macro_f1"]
    }


# ============================================================
# 6. DETERMINISTIC THRESHOLD SELECTION
# ============================================================

def best_threshold(scores):

    maximum = max(

        score for threshold, score in scores
    )

    candidates = [

        threshold

        for threshold, score in scores

        if maximum - score <= TOL
    ]

    return min(

        candidates,

        key=lambda threshold: (

            round(abs(threshold - 0.5), 12),

            -threshold
        )
    )


def select_configuration(records):

    best_micro = max(

        record["mean_child_micro_f1"]

        for record in records
    )

    candidates = [

        record

        for record in records

        if best_micro

        - record["mean_child_micro_f1"] <= TOL
    ]

    best_macro = max(

        record["mean_child_macro_f1"]

        for record in candidates
    )

    candidates = [

        record

        for record in candidates

        if best_macro

        - record["mean_child_macro_f1"] <= TOL
    ]

    return min(

        candidates,

        key=lambda record: (

            record["C"],

            record["weighting"] != "UNWEIGHTED",

            record["representation"] != "WORD_ONLY"
        )
    )


# ============================================================
# 7. FOUR THRESHOLD STRATEGIES
# ============================================================

def register_threshold_strategies(

    observations,

    selected,

    scope_batch,

    context
):

    gold = np.concatenate(

        [

            item["gold"]

            for item in observations
        ],

        axis=0
    )

    probabilities = np.concatenate(

        [

            item["probabilities"]

            for item in observations
        ],

        axis=0
    )

    observed_ids = [

        requirement

        for item in observations

        for requirement in item["ids"]
    ]

    require(

        "Threshold tuning validation IDs unique",

        len(observed_ids) == len(set(observed_ids))
    )

    require(

        "Threshold tuning population complete",

        set(observed_ids)

        == set(scope_batch.metadata["requirementID"])
    )

    profile = preprocessing.training_target_profile(

        scope_batch
    )

    global_threshold = selected[

        "selected_global_threshold"
    ]

    parent_scores = []

    for threshold in GRID:

        mean_score = np.mean([

            evaluate_threshold(

                item["gold"],

                item["probabilities"],

                threshold

            )["parent_micro_f1"]

            for item in observations
        ])

        parent_scores.append((

            threshold,

            float(mean_score)
        ))

    parent_threshold = best_threshold(

        parent_scores
    )

    # The global selection objective is child micro-F1.
    # Therefore the child-level threshold is identical
    # to the selected global threshold.

    child_threshold = global_threshold

    minimum_positive = THRESHOLD_POLICY[

        "per_label_minimum_positive_support"
    ]

    minimum_negative = THRESHOLD_POLICY[

        "per_label_minimum_negative_support"
    ]

    shrinkage = THRESHOLD_POLICY[

        "per_label_shrinkage"
    ]

    for index, target in enumerate(

        scope_batch.targets.columns
    ):

        level = (

            "PARENT"

            if index < 9

            else "CHILD"
        )

        level_threshold = (

            parent_threshold

            if index < 9

            else child_threshold
        )

        positive = int(

            gold[:, index].sum()
        )

        negative = len(gold) - positive

        trainable = bool(

            profile.iloc[index]["trainable"]
        )

        label_optimal = None

        per_label = level_threshold

        status = "INSUFFICIENT_LABEL_SUPPORT"

        if not trainable:

            status = "CONSTANT_TARGET_NOT_TUNED"

        elif (

            positive >= minimum_positive

            and negative >= minimum_negative

        ):

            label_scores = []

            for threshold in GRID:

                result = f1_metrics(

                    gold[:, index:index + 1],

                    probabilities[:, index:index + 1]

                    >= threshold
                )

                label_scores.append((

                    threshold,

                    result["micro_f1"]
                ))

            label_optimal = best_threshold(

                label_scores
            )

            per_label = (

                shrinkage * label_optimal

                + (1 - shrinkage) * level_threshold
            )

            status = "REGULARIZED_LABEL_THRESHOLD"

        strategies = {

            "FIXED_0_5": 0.5,

            "GLOBAL_TUNED": global_threshold,

            "LEVEL_SPECIFIC_TUNED": level_threshold,

            "REGULARIZED_PER_LABEL": per_label
        }

        for strategy, threshold in strategies.items():

            require(

                "Valid classification threshold",

                0 < threshold < 1
            )

            THRESHOLD_RECORDS.append({

                "model_id": "A01",

                **context,

                "strategy": strategy,

                "target_index": index,

                "target": target,

                "level": level,

                "threshold": float(threshold),

                "development_positive_support": positive,

                "development_negative_support": negative,

                "trainable": trainable,

                "label_optimal_threshold": (

                    label_optimal

                    if strategy == "REGULARIZED_PER_LABEL"

                    else None
                ),

                "threshold_status": (

                    "CONSTANT_TARGET_NOT_TUNED"

                    if not trainable

                    else status

                    if strategy == "REGULARIZED_PER_LABEL"

                    else "REGISTERED"
                )
            })


# ============================================================
# 8. NESTED CONFIGURATION TUNING
# ============================================================

def tune_scope(loader, outer_fold, crossfit_fold=None):

    final_refit = crossfit_fold is None

    scope = (

        "final_refit_tuning"

        if final_refit

        else "nested_tuning"
    )

    stage = scope

    fit_role = (

        "refit_tuning_fit"

        if final_refit

        else "tuning_fit"
    )

    validation_role = (

        "refit_tuning_validation"

        if final_refit

        else "tuning_validation"
    )

    context = {

        "scope": scope,

        "outer_fold": outer_fold,

        "crossfit_fold": crossfit_fold
    }

    observations = {

        config_key(config): []

        for config in CONFIGS
    }

    print(

        f"\nOuter={outer_fold} | "

        f"Scope={scope} | "

        f"Crossfit={crossfit_fold}",

        flush=True
    )

    for tuning_fold in FOLDS:

        started = perf_counter()

        fit = loader.load(

            stage=stage,

            role=fit_role,

            crossfit_fold=crossfit_fold,

            tuning_fold=tuning_fold
        )

        validation = loader.load(

            stage=stage,

            role=validation_role,

            crossfit_fold=crossfit_fold,

            tuning_fold=tuning_fold
        )

        representations = build_representations(

            fit,

            validation
        )

        gold = validation.targets.to_numpy(

            dtype=int
        )

        for config in CONFIGS:

            probabilities = fit_and_predict(

                fit,

                validation,

                representations,

                config,

                scope,

                outer_fold,

                crossfit_fold,

                tuning_fold
            )

            observations[config_key(config)].append({

                "tuning_fold": tuning_fold,

                "ids": validation.metadata[
                    "requirementID"
                ].tolist(),

                "gold": gold,

                "probabilities": probabilities
            })

        print(

            f"  Tuning fold {tuning_fold} | "

            f"Fit={fit.size} | "

            f"Validation={validation.size} | "

            f"Configurations=20/20 | "

            f"Seconds={perf_counter() - started:.2f}",

            flush=True
        )

        del fit, validation, representations

        gc.collect()

    results = []

    for config in CONFIGS:

        data = observations[

            config_key(config)
        ]

        require(

            "Three tuning folds evaluated",

            len(data) == 3
        )

        mean_metrics = {}

        for threshold in GRID:

            scores = []

            for item in data:

                metrics = evaluate_threshold(

                    item["gold"],

                    item["probabilities"],

                    threshold
                )

                SCORE_RECORDS.append({

                    "model_id": "A01",

                    **context,

                    **config,

                    "tuning_fold": item["tuning_fold"],

                    "threshold": threshold,

                    **metrics
                })

                scores.append(metrics)

            mean_metrics[threshold] = {

                name: float(np.mean([

                    score[name]

                    for score in scores

                ]))

                for name in scores[0]
            }

        selected_threshold = best_threshold([

            (

                threshold,

                metrics["child_micro_f1"]
            )

            for threshold, metrics in mean_metrics.items()
        ])

        result = {

            "model_id": "A01",

            **context,

            **config,

            "selected_global_threshold":
                selected_threshold,

            "mean_child_micro_f1":

                mean_metrics[selected_threshold][
                    "child_micro_f1"
                ],

            "mean_child_macro_f1":

                mean_metrics[selected_threshold][
                    "child_macro_f1"
                ],

            "fixed_05_child_micro_f1":

                mean_metrics[0.5][
                    "child_micro_f1"
                ]
        }

        result["threshold_tuning_gain"] = (

            result["mean_child_micro_f1"]

            - result["fixed_05_child_micro_f1"]
        )

        results.append(result)

    selected = select_configuration(

        results
    )

    for result in results:

        CONFIGURATION_RECORDS.append({

            **result,

            "selected":

                config_key(result)

                == config_key(selected)
        })

    SELECTED_RECORDS.append(

        selected.copy()
    )

    if final_refit:

        scope_batch = loader.load(

            stage="outer",

            role="train"
        )

    else:

        scope_batch = loader.load(

            stage="crossfit",

            role="crossfit_fit",

            crossfit_fold=crossfit_fold
        )

    register_threshold_strategies(

        observations[config_key(selected)],

        selected,

        scope_batch,

        context
    )

    print(

        "  SELECTED | "

        f"C={selected['C']} | "

        f"{selected['weighting']} | "

        f"{selected['representation']} | "

        f"Threshold={selected['selected_global_threshold']} | "

        f"Child micro-F1={selected['mean_child_micro_f1']:.6f}",

        flush=True
    )

    del scope_batch, observations

    gc.collect()


# ============================================================
# 9. EXECUTE ALL DEVELOPMENT TUNING SCOPES
# ============================================================

with threadpool_limits(limits=2):

    for outer_fold in FOLDS:

        loader = GuardedDevelopmentLoader(

            outer_fold
        )

        for crossfit_fold in FOLDS:

            tune_scope(

                loader,

                outer_fold,

                crossfit_fold
            )

        tune_scope(

            loader,

            outer_fold,

            crossfit_fold=None
        )

        for path, digest in loader.sources.items():

            require(

                "Source file checksum consistency",

                path not in SOURCES

                or SOURCES[path] == digest
            )

            SOURCES[path] = digest

        del loader

        gc.collect()


# ============================================================
# 10. FINAL VALIDATION
# ============================================================

fits = pd.DataFrame(FIT_RECORDS)

scores = pd.DataFrame(SCORE_RECORDS)

configurations = pd.DataFrame(

    CONFIGURATION_RECORDS
)

selected = pd.DataFrame(

    SELECTED_RECORDS
)

thresholds = pd.DataFrame(

    THRESHOLD_RECORDS
)

require(

    "Complete approved classifier fit count",

    len(fits) == 720
)

require(

    "Complete threshold evaluation count",

    len(scores) == 18720
)

require(

    "Complete configuration comparison count",

    len(configurations) == 240
)

require(

    "Twelve development selection scopes",

    len(selected) == 12
)

require(

    "Exactly one configuration selected per scope",

    int(configurations["selected"].sum()) == 12
)

require(

    "Complete threshold strategy register",

    len(thresholds) == 12 * 4 * 49
)

require(

    "Thresholds finite and within valid range",

    np.isfinite(thresholds["threshold"]).all()

    and thresholds["threshold"].between(

        0,

        1,

        inclusive="neither"

    ).all()
)

require(

    "All classification scores finite",

    np.isfinite(

        scores[

            [

                "parent_micro_f1",

                "parent_macro_f1",

                "child_micro_f1",

                "child_macro_f1"
            ]

        ].to_numpy()

    ).all()
)


# ============================================================
# 11. EXPORT DEVELOPMENT TUNING ARTIFACTS
# ============================================================

frames = {

    "fits": fits,

    "scores": scores,

    "configurations": configurations,

    "selected": selected,

    "thresholds": thresholds
}

for name, frame in frames.items():

    path = OUTPUTS[name]

    require(

        f"Output not previously generated: {path.name}",

        not path.exists()
    )

    frame.to_csv(

        path,

        index=False
    )

register(Path(__file__))

elapsed = perf_counter() - STARTED

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "script": "08B1_logistic_configuration_tuning",

    "model_id": "A01",

    "analysis_role": "EXPLORATORY",

    "classifier_configurations": 20,

    "threshold_candidates": 26,

    "classifier_pipeline_fits": len(fits),

    "binary_logistic_fits": int(

        fits["binary_models_fitted"].sum()
    ),

    "threshold_evaluations": len(scores),

    "configuration_comparisons": len(configurations),

    "selected_configurations": len(selected),

    "registered_thresholds": len(thresholds),

    "convergence_warnings": int(

        fits["convergence_warnings"].sum()
    ),

    "development_only_training": True,

    "model_training_performed": True,

    "oof_predictions_generated": False,

    "final_classifier_refitting_performed": False,

    "heldout_outcome_analysis_performed": False,

    "heldout_predictions_generated": False,

    "frozen_artifacts_modified": False,

    "execution_seconds": elapsed,

    "source_artifacts": SOURCES,

    "exported_artifacts": [

        {

            "path": str(path.relative_to(ROOT)),

            "sha256": sha256(path)
        }

        for path in OUTPUTS.values()
    ]
}

MANIFEST.write_text(

    json.dumps(

        manifest,

        indent=2
    ) + "\n"
)


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)

print("08B1 | FINAL LOGISTIC TUNING SUMMARY")

print("=" * 72)

print("Classifier configurations      :", len(CONFIGS))

print("Classifier pipeline fits       :", len(fits))

print("Binary logistic fits           :",

      manifest["binary_logistic_fits"])

print("Threshold evaluations          :", len(scores))

print("Configuration comparisons      :", len(configurations))

print("Selected configurations        :", len(selected))

print("Registered thresholds          :", len(thresholds))

print("Convergence warnings           :",

      manifest["convergence_warnings"])

print("Execution seconds              :", round(elapsed, 2))

print("\nSELECTED DEVELOPMENT CONFIGURATIONS")

print(

    selected[

        [

            "outer_fold",

            "crossfit_fold",

            "scope",

            "C",

            "weighting",

            "representation",

            "selected_global_threshold",

            "mean_child_micro_f1",

            "mean_child_macro_f1",

            "threshold_tuning_gain"
        ]

    ].to_string(

        index=False,

        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nRESEARCH STATUS")

print("A01 configuration tuning      : COMPLETED")

print("Threshold strategies          : REGISTERED")

print("Model selection               : DEVELOPMENT ONLY")

print("Cross-fitted OOF predictions  : PENDING")

print("Final classifier refitting    : PENDING")

print("Held-out predictions          : NOT GENERATED")

print("Held-out outcome analysis     : NO")

print("Risk of historical outcome reuse: EXPLORATORY DESIGN")

print("Frozen artifacts modified     : NO")

print("\nManifest checksum:")

print(sha256(MANIFEST))

print("=" * 72)

print("08B1 | LOGISTIC CONFIGURATION TUNING COMPLETED")

print("=" * 72)
