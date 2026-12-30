from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

import gc
import hashlib
import importlib.util
import json
import os
import sys
import warnings


os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

sys.dont_write_bytecode = True

import joblib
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
P = ADV / "outputs/predictions"
M = ADV / "models/classification/A01"

BASE = ROOT / "experiments/baselines/scripts"

LOCK = V / "08B2_A01_development_oof_lock.json"

MANIFEST = (

    V / "08B2_logistic_crossfitted_predictions_manifest.json"
)

FIT_TABLE = T / "08B2_A01_crossfit_profiles.csv"

METRIC_TABLE = T / "08B2_A01_development_oof_metrics.csv"

SOURCES = {}

MODEL_ARTIFACTS = []
PREDICTION_ARTIFACTS = []
FIT_RECORDS = []
METRIC_RECORDS = []

FOLDS = [1, 2, 3]

VARIANTS = {

    "A01_F05": "FIXED_0_5",

    "A01_GT": "GLOBAL_TUNED",

    "A01_LT": "LEVEL_SPECIFIC_TUNED",

    "A01_PL": "REGULARIZED_PER_LABEL"
}


def require(name, condition):

    if not condition:

        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(

            lambda: file.read(1024 * 1024),

            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def register(path):

    path = Path(path).resolve()

    require(

        f"Source exists: {path.name}",

        path.is_file()
    )

    digest = sha256(path)

    require(

        f"Source checksum consistency: {path.name}",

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


def artifact(path):

    return {

        "path": str(path.relative_to(ROOT)),

        "sha256": sha256(path)
    }


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("08B2 | LOGISTIC CROSS-FITTED DEVELOPMENT PREDICTIONS")
print("=" * 72)

STARTED = perf_counter()

require(

    "Stage not previously completed",

    not any(

        path.exists()

        for path in [

            LOCK,

            MANIFEST,

            FIT_TABLE,

            METRIC_TABLE
        ]
    )
)


# ============================================================
# 1. INHERITED TUNING PROVENANCE
# ============================================================

previous_path = verify(

    V / "08B1_logistic_configuration_tuning_manifest.json",

    "e96d4825be5be4e305d8f0d2c94b44dfc36f4a386cfb4760ac6988d4cada52a7"
)

previous = json.loads(
    previous_path.read_text()
)

require(

    "Complete previous configuration tuning",

    previous["classifier_pipeline_fits"] == 720

    and previous["selected_configurations"] == 12

    and previous["registered_thresholds"] == 2352
)

require(

    "Previous training development-only",

    previous["development_only_training"]
)

for item in previous["exported_artifacts"]:

    verify(

        ROOT / item["path"],

        item["sha256"]
    )

approval_path = verify(

    C / "07D_approved_experimental_protocol.json",

    "d4c37d4e2288d3949e74c803d7a12b8ffef85a2ca5fd267b66303ace48c9e01a"
)

approval = json.loads(
    approval_path.read_text()
)

require(

    "A01 authorized",

    approval["model_authorizations"]["A01"][
        "development_training"
    ]
)

require(

    "Held-out inference remains prohibited",

    not approval["global_restrictions"][
        "heldout_inference_authorized"
    ]
)

protocol_path = verify(

    C / "07C_model_specific_protocol.json",

    "734a2d7e4b199c92492858e4878ad881385e0f284d9eb526ce18769a77a13399"
)

protocol = json.loads(
    protocol_path.read_text()
)

TRADITIONAL = protocol["traditional_models"]

selected = pd.read_csv(

    T / "08B1_logistic_selected_configurations.csv"
)

threshold_register = pd.read_csv(

    T / "08B1_logistic_selected_thresholds.csv"
)

require(

    "Complete selected configurations",

    len(selected) == 12
)

require(

    "Complete threshold register",

    len(threshold_register) == 2352
)

print("Selected model configuration integrity: PASS")


# ============================================================
# 2. RECOVER VERIFIED DEVELOPMENT LOADER
# ============================================================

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

    "Unique registered loader checksum",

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

sys.path.insert(0, str(BASE))

import dshc_training_preprocessing as preprocessing

require(

    "Verified target handling module",

    Path(preprocessing.__file__).resolve()

    == utility_path.resolve()
)

print("Guarded loader and target utilities: VERIFIED")


# ============================================================
# 3. PREPARE OUTPUT DESTINATIONS
# ============================================================

prediction_paths = {

    fold: P / (

        f"08B2_A01_outer_{fold:02d}_"
        "development_oof_predictions.csv"
    )

    for fold in FOLDS
}

model_paths = {

    (outer, crossfit): M / (

        f"08B2_A01_outer_{outer:02d}_"
        f"crossfit_{crossfit:02d}.joblib"
    )

    for outer in FOLDS

    for crossfit in FOLDS
}

require(

    "No previous prediction or model artifacts",

    not any(

        path.exists()

        for path in [

            *prediction_paths.values(),

            *model_paths.values()
        ]
    )
)

P.mkdir(

    parents=True,

    exist_ok=True
)

M.mkdir(

    parents=True,

    exist_ok=True
)


# ============================================================
# 4. RECOVER SELECTED CONFIGURATION
# ============================================================

def get_configuration(outer_fold, crossfit_fold):

    rows = selected.loc[

        selected["scope"].eq("nested_tuning")

        & selected["outer_fold"].eq(outer_fold)

        & selected["crossfit_fold"].eq(crossfit_fold)
    ]

    require(

        "Unique crossfit configuration",

        len(rows) == 1
    )

    record = rows.iloc[0]

    return {

        "C": float(record["C"]),

        "weighting": str(record["weighting"]),

        "representation": str(record["representation"])
    }


def get_thresholds(

    outer_fold,

    crossfit_fold,

    targets,

    profile
):

    vectors = {}

    for variant, strategy in VARIANTS.items():

        rows = threshold_register.loc[

            threshold_register["scope"].eq(
                "nested_tuning"
            )

            & threshold_register["outer_fold"].eq(
                outer_fold
            )

            & threshold_register["crossfit_fold"].eq(
                crossfit_fold
            )

            & threshold_register["strategy"].eq(
                strategy
            )

        ].sort_values("target_index")

        require(

            f"{variant}: 49 target thresholds",

            len(rows) == 49
        )

        require(

            f"{variant}: taxonomy order reproduced",

            rows["target"].tolist() == targets

            and rows["target_index"].tolist()

            == list(range(49))
        )

        expected_trainable = (

            rows["trainable"]

            .astype(str)

            .str.lower()

            .eq("true")

            .to_numpy()
        )

        require(

            f"{variant}: trainability reproduced",

            np.array_equal(

                expected_trainable,

                profile["trainable"].to_numpy(
                    dtype=bool
                )
            )
        )

        vector = rows["threshold"].to_numpy(

            dtype=float
        )

        require(

            f"{variant}: threshold range valid",

            np.isfinite(vector).all()

            and ((vector > 0) & (vector < 1)).all()
        )

        vectors[variant] = vector

    return vectors


# ============================================================
# 5. TEXT-ONLY VALIDATION LOADING
# ============================================================

def recover_holdout_text(loader, crossfit_fold):

    metadata = loader.partition(

        stage="crossfit",

        role="crossfit_holdout",

        crossfit_fold=crossfit_fold
    )

    texts = loader.selected_rows(

        "validated",

        loader.population_file,

        metadata["requirementID"].tolist(),

        [

            "requirementID",

            "projectID",

            "requirementText"
        ]
    )

    require(

        "Holdout requirement alignment",

        texts["requirementID"].tolist()

        == metadata["requirementID"].tolist()
    )

    require(

        "Holdout project alignment",

        texts["projectID"].tolist()

        == metadata["projectID"].tolist()
    )

    require(

        "Nonblank holdout text",

        texts["requirementText"].str.strip().ne("").all()
    )

    # No crossfit holdout target values are returned.

    return metadata, texts["requirementText"].tolist()


# ============================================================
# 6. REFIT CLASSIFIER WITH SELECTED CONFIGURATION
# ============================================================

def build_vectorizer(policy):

    params = dict(policy)

    params["ngram_range"] = tuple(

        params["ngram_range"]
    )

    return TfidfVectorizer(**params)


def train_and_predict(fit, metadata, texts, config):

    fit.require_fit()

    for field in [

        "requirementID",

        "projectID",

        "leakage_group"
    ]:

        require(

            f"Crossfit {field} boundary",

            set(

                fit.metadata[field]

            ).isdisjoint(

                metadata[field]
            )
        )

    word = build_vectorizer(

        TRADITIONAL["word_tfidf"]
    )

    x_fit = word.fit_transform(

        fit.text.tolist()
    )

    x_validation = word.transform(texts)

    character = None

    if config["representation"] == "WORD_AND_CHARACTER":

        character = build_vectorizer(

            TRADITIONAL["character_tfidf"]
        )

        char_fit = character.fit_transform(

            fit.text.tolist()
        )

        char_validation = character.transform(texts)

        x_fit = normalize(

            hstack(

                [x_fit, char_fit],

                format="csr"
            ),

            norm="l2",

            copy=False
        )

        x_validation = normalize(

            hstack(

                [x_validation, char_validation],

                format="csr"
            ),

            norm="l2",

            copy=False
        )

    else:

        require(

            "Registered word-only representation",

            config["representation"] == "WORD_ONLY"
        )

    profile = preprocessing.training_target_profile(fit)

    mask = profile["trainable"].to_numpy(

        dtype=bool
    )

    targets = np.flatnonzero(mask)

    y = fit.targets.to_numpy(dtype=int)

    probabilities = np.empty(

        (len(metadata), len(targets)),

        dtype=float
    )

    classifiers = {}

    weighting = (

        None

        if config["weighting"] == "UNWEIGHTED"

        else "balanced"
    )

    with warnings.catch_warnings(record=True) as captured:

        warnings.simplefilter("always")

        for position, target_index in enumerate(targets):

            model = LogisticRegression(

                C=config["C"],

                solver="liblinear",

                penalty="l2",

                max_iter=2000,

                class_weight=weighting,

                random_state=42
            )

            model.fit(

                x_fit,

                y[:, target_index]
            )

            positive_column = np.flatnonzero(

                model.classes_ == 1
            )

            require(

                "One positive probability column",

                len(positive_column) == 1
            )

            probabilities[:, position] = (

                model.predict_proba(

                    x_validation

                )[:, positive_column[0]]
            )

            classifiers[int(target_index)] = model

    restored = preprocessing.restore_full_probabilities(

        probabilities,

        profile,

        len(metadata)
    )

    require(

        "Probability matrix dimensions",

        restored.shape == (len(metadata), 49)
    )

    convergence = sum(

        issubclass(

            item.category,

            ConvergenceWarning
        )

        for item in captured
    )

    return {

        "word_vectorizer": word,

        "character_vectorizer": character,

        "classifiers": classifiers,

        "profile": profile,

        "probabilities": restored,

        "feature_dimensions": x_fit.shape[1],

        "convergence_warnings": convergence
    }


# ============================================================
# 7. CONSTRUCT FOUR MATCHED PREDICTION VARIANTS
# ============================================================

def prediction_frames(

    metadata,

    probabilities,

    profile,

    thresholds,

    targets,

    outer_fold,

    crossfit_fold,

    config
):

    frames = []

    trainability = profile["trainable"].to_numpy(

        dtype=int
    )

    prevalence = profile[

        "training_prevalence"

    ].to_numpy(

        dtype=float
    )

    n = len(metadata)

    for variant, vector in thresholds.items():

        predicted = (

            probabilities >= vector[None, :]

        ).astype(int)

        fields = {

            "outer_fold": np.full(n, outer_fold),

            "crossfit_fold": np.full(n, crossfit_fold),

            "configuration": [variant] * n,

            "analysis_role": ["EXPLORATORY"] * n,

            "role": ["development_oof"] * n,

            "classification_C": np.full(n, config["C"]),

            "weighting": [config["weighting"]] * n,

            "representation":
                [config["representation"]] * n
        }

        for index, target in enumerate(targets):

            fields[f"prob__{target}"] = (

                probabilities[:, index]
            )

            fields[f"pred__{target}"] = (

                predicted[:, index]
            )

            fields[f"threshold__{target}"] = (

                np.full(n, vector[index])
            )

            fields[f"trainable__{target}"] = (

                np.full(n, trainability[index])
            )

            fields[f"prevalence__{target}"] = (

                np.full(n, prevalence[index])
            )

        frame = pd.concat(

            [

                metadata.reset_index(drop=True),

                pd.DataFrame(fields)
            ],

            axis=1
        )

        frames.append(frame)

    return frames


# ============================================================
# 8. GENERATE DEVELOPMENT OOF PREDICTIONS
# ============================================================

print("\nStarting cross-fitted classifier training")

with threadpool_limits(limits=2):

    for outer_fold in FOLDS:

        loader = GuardedDevelopmentLoader(

            outer_fold
        )

        fold_predictions = []

        targets = loader.target_columns

        for crossfit_fold in FOLDS:

            started = perf_counter()

            config = get_configuration(

                outer_fold,

                crossfit_fold
            )

            fit = loader.load(

                stage="crossfit",

                role="crossfit_fit",

                crossfit_fold=crossfit_fold
            )

            metadata, texts = recover_holdout_text(

                loader,

                crossfit_fold
            )

            result = train_and_predict(

                fit,

                metadata,

                texts,

                config
            )

            vectors = get_thresholds(

                outer_fold,

                crossfit_fold,

                targets,

                result["profile"]
            )

            bundle = {

                "model_id": "A01",

                "outer_fold": outer_fold,

                "crossfit_fold": crossfit_fold,

                "configuration": config,

                "target_columns": targets,

                "threshold_vectors": vectors,

                "training_requirement_ids":

                    fit.metadata["requirementID"].tolist(),

                "word_vectorizer":

                    result["word_vectorizer"],

                "character_vectorizer":

                    result["character_vectorizer"],

                "classifiers":

                    result["classifiers"],

                "training_target_profile":

                    result["profile"]
            }

            model_path = model_paths[

                (outer_fold, crossfit_fold)
            ]

            joblib.dump(

                bundle,

                model_path,

                compress=3
            )

            MODEL_ARTIFACTS.append(

                artifact(model_path)
            )

            fold_predictions.extend(

                prediction_frames(

                    metadata,

                    result["probabilities"],

                    result["profile"],

                    vectors,

                    targets,

                    outer_fold,

                    crossfit_fold,

                    config
                )
            )

            FIT_RECORDS.append({

                "outer_fold": outer_fold,

                "crossfit_fold": crossfit_fold,

                **config,

                "training_records": fit.size,

                "holdout_records": len(metadata),

                "binary_models_fitted":

                    len(result["classifiers"]),

                "feature_dimensions":

                    result["feature_dimensions"],

                "convergence_warnings":

                    result["convergence_warnings"],

                "fit_seconds":

                    perf_counter() - started
            })

            print(

                f"Outer {outer_fold} | "

                f"Crossfit {crossfit_fold} | "

                f"Fit={fit.size} | "

                f"OOF={len(metadata)} | PASS",

                flush=True
            )

            del fit, result, bundle, vectors

            gc.collect()

        frame = pd.concat(

            fold_predictions,

            ignore_index=True
        )

        for variant in VARIANTS:

            subset = frame.loc[

                frame["configuration"].eq(variant)
            ]

            require(

                f"Outer {outer_fold}/{variant}: "

                "complete development coverage",

                set(subset["requirementID"])

                == loader.allowed_ids

                and subset["requirementID"].is_unique
            )

        path = prediction_paths[outer_fold]

        frame.to_csv(

            path,

            index=False
        )

        PREDICTION_ARTIFACTS.append(

            artifact(path)
        )

        print(

            f"Outer {outer_fold} | "

            f"Prediction slots={len(frame)} | "

            "LOCK READY"
        )

        for path, digest in loader.sources.items():

            require(

                "Training source checksum consistency",

                path not in SOURCES

                or SOURCES[path] == digest
            )

            SOURCES[path] = digest

        del loader, frame, fold_predictions

        gc.collect()


# ============================================================
# 9. LOCK DEVELOPMENT PREDICTIONS BEFORE GOLD ALIGNMENT
# ============================================================

fits = pd.DataFrame(FIT_RECORDS)

require(

    "Nine crossfit classifier refits",

    len(fits) == 9
)

require(

    "Original development slots reproduced",

    fits["holdout_records"].sum() == 2573
)

require(

    "Nine serialized model bundles",

    len(MODEL_ARTIFACTS) == 9
)

require(

    "Three prediction files",

    len(PREDICTION_ARTIFACTS) == 3
)

fits.to_csv(

    FIT_TABLE,

    index=False
)

lock_document = {

    "research_name": "DSHC",

    "phase": 13,

    "model_id": "A01",

    "prediction_scope": "DEVELOPMENT_OOF",

    "analysis_role": "EXPLORATORY",

    "development_slots": 2573,

    "configuration_variants": list(VARIANTS),

    "prediction_records": 10292,

    "crossfit_holdout_targets_used_for_own_fit": False,

    "crossfit_holdout_targets_used_for_own_tuning": False,

    "crossfit_holdout_targets_aligned_for_evaluation_before_lock":
        False,

    "prediction_artifacts": PREDICTION_ARTIFACTS,

    "model_artifacts": MODEL_ARTIFACTS
}

LOCK.write_text(

    json.dumps(

        lock_document,

        indent=2
    ) + "\n"
)

lock_checksum = sha256(LOCK)

print("\nDevelopment OOF prediction lock: CREATED")

print("Lock checksum:", lock_checksum)


# ============================================================
# 10. DEVELOPMENT OOF METRIC UTILITIES
# ============================================================

def classification_metrics(gold, predicted):

    gold = np.asarray(gold, dtype=bool)

    predicted = np.asarray(predicted, dtype=bool)

    tp = np.sum(gold & predicted, axis=0)

    fp = np.sum(~gold & predicted, axis=0)

    fn = np.sum(gold & ~predicted, axis=0)

    denominator = 2 * tp + fp + fn

    label_f1 = np.divide(

        2 * tp,

        denominator,

        out=np.zeros(len(tp), dtype=float),

        where=denominator > 0
    )

    precision_denominator = (tp + fp).sum()

    recall_denominator = (tp + fn).sum()

    return {

        "micro_precision": (

            float(tp.sum() / precision_denominator)

            if precision_denominator > 0

            else 0.0
        ),

        "micro_recall": (

            float(tp.sum() / recall_denominator)

            if recall_denominator > 0

            else 0.0
        ),

        "micro_f1": (

            float(2 * tp.sum() / denominator.sum())

            if denominator.sum() > 0

            else 0.0
        ),

        "macro_f1": float(label_f1.mean()),

        "exact_set_accuracy":

            float(np.all(gold == predicted, axis=1).mean()),

        "empty_prediction_rate":

            float((predicted.sum(axis=1) == 0).mean())
    }


def evaluate(gold, predicted, context):

    parent = classification_metrics(

        gold[:, :9],

        predicted[:, :9]
    )

    child = classification_metrics(

        gold[:, 9:],

        predicted[:, 9:]
    )

    return {

        **context,

        "records": len(gold),

        **{

            f"parent_{key}": value

            for key, value in parent.items()
        },

        **{

            f"child_{key}": value

            for key, value in child.items()
        }
    }


# ============================================================
# 11. ALIGN DEVELOPMENT OUTCOMES AFTER LOCK
# ============================================================

pooled = {

    variant: []

    for variant in VARIANTS
}

print("\nEvaluating locked development OOF predictions")

for outer_fold in FOLDS:

    require(

        "Prediction lock unchanged",

        sha256(LOCK) == lock_checksum
    )

    path = prediction_paths[outer_fold]

    expected = next(

        item["sha256"]

        for item in PREDICTION_ARTIFACTS

        if ROOT / item["path"] == path
    )

    verify(path, expected)

    frame = pd.read_csv(

        path,

        dtype={

            "requirementID": str,

            "projectID": str,

            "leakage_group": str
        },

        float_precision="round_trip"
    )

    loader = GuardedDevelopmentLoader(

        outer_fold
    )

    gold_batch = loader.load(

        stage="outer",

        role="train"
    )

    targets = loader.target_columns

    gold_table = pd.concat(

        [

            gold_batch.metadata.reset_index(drop=True),

            gold_batch.targets.reset_index(drop=True)
        ],

        axis=1

    ).set_index("requirementID")

    for variant in VARIANTS:

        subset = frame.loc[

            frame["configuration"].eq(variant)

        ].copy()

        require(

            "Development OOF identity alignment",

            subset["requirementID"].is_unique

            and set(subset["requirementID"])

            == set(gold_table.index)
        )

        aligned = gold_table.loc[

            subset["requirementID"].tolist()
        ]

        for column in [

            "projectID",

            "leakage_group"
        ]:

            require(

                f"Outcome {column} alignment",

                aligned[column].tolist()

                == subset[column].tolist()
            )

        gold = aligned[targets].to_numpy(

            dtype=int
        )

        predicted = subset[

            [

                f"pred__{target}"

                for target in targets
            ]

        ].to_numpy(dtype=int)

        probabilities = subset[

            [

                f"prob__{target}"

                for target in targets
            ]

        ].to_numpy(dtype=float)

        threshold_values = subset[

            [

                f"threshold__{target}"

                for target in targets
            ]

        ].to_numpy(dtype=float)

        require(

            "Locked predictions reproduce thresholds",

            np.array_equal(

                predicted,

                (

                    probabilities >= threshold_values

                ).astype(int)
            )
        )

        METRIC_RECORDS.append(

            evaluate(

                gold,

                predicted,

                {

                    "scope": "OUTER_DEVELOPMENT_OOF",

                    "outer_fold": outer_fold,

                    "crossfit_fold": None,

                    "configuration": variant
                }
            )
        )

        for crossfit_fold in FOLDS:

            mask = subset["crossfit_fold"].eq(

                crossfit_fold

            ).to_numpy()

            METRIC_RECORDS.append(

                evaluate(

                    gold[mask],

                    predicted[mask],

                    {

                        "scope": "CROSSFIT_HOLDOUT",

                        "outer_fold": outer_fold,

                        "crossfit_fold": crossfit_fold,

                        "configuration": variant
                    }
                )
            )

        pooled[variant].append((

            gold,

            predicted
        ))

    for path, digest in loader.sources.items():

        require(

            "Evaluation source consistency",

            path not in SOURCES

            or SOURCES[path] == digest
        )

        SOURCES[path] = digest

    print(

        f"Outer {outer_fold} | "

        "Gold alignment=PASS | "

        "Threshold reproduction=PASS"
    )

    del loader, frame, gold_batch, gold_table

    gc.collect()

for variant, items in pooled.items():

    gold = np.concatenate(

        [item[0] for item in items],

        axis=0
    )

    predicted = np.concatenate(

        [item[1] for item in items],

        axis=0
    )

    require(

        "Complete pooled development slots",

        len(gold) == 2573
    )

    METRIC_RECORDS.append(

        evaluate(

            gold,

            predicted,

            {

                "scope": "POOLED_DEVELOPMENT_SLOTS",

                "outer_fold": None,

                "crossfit_fold": None,

                "configuration": variant
            }
        )
    )


# ============================================================
# 12. FINAL VALIDATION AND EXPORT
# ============================================================

metrics = pd.DataFrame(METRIC_RECORDS)

require(

    "Complete metric profiles",

    len(metrics) == 52
)

require(

    "Prediction lock preserved",

    sha256(LOCK) == lock_checksum
)

for item in [

    *MODEL_ARTIFACTS,

    *PREDICTION_ARTIFACTS
]:

    require(

        "Locked artifact unchanged",

        sha256(ROOT / item["path"])

        == item["sha256"]
    )

metrics.to_csv(

    METRIC_TABLE,

    index=False
)

register(Path(__file__))

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "script": "08B2_logistic_crossfitted_predictions",

    "model_id": "A01",

    "analysis_role": "EXPLORATORY",

    "crossfit_classifier_refits": 9,

    "binary_logistic_fits": int(

        fits["binary_models_fitted"].sum()
    ),

    "serialized_model_bundles": 9,

    "development_slots": 2573,

    "configuration_variants": 4,

    "prediction_records": 10292,

    "metric_profiles": len(metrics),

    "convergence_warnings": int(

        fits["convergence_warnings"].sum()
    ),

    "prediction_lock_sha256": lock_checksum,

    "development_only_training": True,

    "final_classifier_refitting_performed": False,

    "outer_test_predictions_generated": False,

    "outer_test_outcomes_analyzed": False,

    "frozen_artifacts_modified": False,

    "execution_seconds": perf_counter() - STARTED,

    "source_artifacts": SOURCES,

    "exported_artifacts": [

        artifact(LOCK),

        artifact(FIT_TABLE),

        artifact(METRIC_TABLE),

        *MODEL_ARTIFACTS,

        *PREDICTION_ARTIFACTS
    ]
}

MANIFEST.write_text(

    json.dumps(

        manifest,

        indent=2
    ) + "\n"
)


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)

print("08B2 | FINAL LOGISTIC OOF SUMMARY")

print("=" * 72)

print("Crossfit classifier refits      : 9")

print("Binary logistic fits            :",

      manifest["binary_logistic_fits"])

print("Serialized model bundles        : 9")

print("Development slots               : 2573")

print("Threshold variants              : 4")

print("Locked prediction records       : 10292")

print("Metric profiles                 :", len(metrics))

print("Convergence warnings            :",

      manifest["convergence_warnings"])

print("Execution seconds               :",

      round(manifest["execution_seconds"], 2))

print("\nPOOLED DEVELOPMENT OOF PERFORMANCE")

print(

    metrics.loc[

        metrics["scope"].eq(

            "POOLED_DEVELOPMENT_SLOTS"
        ),

        [

            "configuration",

            "records",

            "child_micro_precision",

            "child_micro_recall",

            "child_micro_f1",

            "child_macro_f1",

            "child_exact_set_accuracy",

            "child_empty_prediction_rate"
        ]

    ].to_string(

        index=False,

        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nFOLD-SPECIFIC CHILD MICRO-F1")

print(

    metrics.loc[

        metrics["scope"].eq(

            "OUTER_DEVELOPMENT_OOF"
        )

    ].pivot(

        index="outer_fold",

        columns="configuration",

        values="child_micro_f1"

    ).to_string(

        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nRESEARCH STATUS")

print("A01 cross-fitted predictions  : COMPLETED")

print("Development prediction lock  : VERIFIED")

print("Four threshold variants      : EVALUATED")

print("Final classifier refitting   : PENDING")

print("Outer test predictions       : NOT GENERATED")

print("Outer test outcome analysis  : NO")

print("Frozen artifacts modified    : NO")

print("\nManifest checksum:")

print(sha256(MANIFEST))

print("=" * 72)

print("08B2 | LOGISTIC OOF EVALUATION COMPLETED")

print("=" * 72)
