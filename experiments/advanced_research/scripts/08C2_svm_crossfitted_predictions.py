from pathlib import Path
import os
import sys
import ast
import json
import time
import hashlib
import warnings
import importlib.util

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import joblib

from scipy.sparse import hstack

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning


# ============================================================
# 08C2 | PATHS AND EXPERIMENTAL CONSTANTS
# ============================================================

START = time.perf_counter()

ROOT = Path(__file__).resolve().parents[3]

ADV = ROOT / "experiments/advanced_research"

S = ADV / "scripts"
V = ADV / "outputs/validated"
T = ADV / "outputs/tables"
P = ADV / "outputs/predictions"

M = ADV / "models/classification/A02"

BASE = ROOT / "experiments/baselines/scripts"

FOLDS = [1, 2, 3]

KEYS = [
    "requirementID",
    "projectID",
    "leakage_group"
]

VARIANTS = {
    "A02_F05": "FIXED_0_5",
    "A02_GT": "GLOBAL_TUNED",
    "A02_LT": "LEVEL_SPECIFIC_TUNED",
    "A02_PL": "REGULARIZED_PER_LABEL"
}

MANIFEST = V / "08C2_svm_crossfitted_predictions_manifest.json"

LOCK = V / "08C2_A02_development_oof_lock.json"

METRICS = T / "08C2_A02_development_oof_metrics.csv"

PROFILES = T / "08C2_A02_crossfit_profiles.csv"

CALIBRATION = T / "08C2_A02_calibration_target_profiles.csv"

SAVED = []
VERIFIED = {}
CHECKS = 0


# ============================================================
# 1. VALIDATION AND PROVENANCE UTILITIES
# ============================================================

def require(name, condition):

    global CHECKS

    CHECKS += 1

    if not bool(condition):
        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def relative(path):

    return str(Path(path).resolve().relative_to(ROOT))


def verify(path, expected):

    path = Path(path).resolve()

    require(
        f"File exists: {path}",
        path.is_file()
    )

    require(
        f"Checksum verified: {path.name}",
        sha256(path) == expected
    )

    VERIFIED[relative(path)] = expected

    return path


def artifact(path):

    return {
        "path": relative(path),
        "sha256": sha256(path)
    }


def save_json(path, document):

    with path.open("x", encoding="utf-8") as handle:

        json.dump(
            document,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )

    SAVED.append(path)


def save_csv(path, frame):

    frame.to_csv(
        path,
        index=False,
        mode="x"
    )

    SAVED.append(path)


def read_json(path):

    return json.loads(path.read_text())


def is_digest(value):

    return (
        isinstance(value, str)
        and len(value) == 64
        and all(
            char in "0123456789abcdef"
            for char in value.lower()
        )
    )


def recover_inventory(document):

    inventory = {}

    def add(path, digest):

        if not isinstance(path, str):
            return

        if not is_digest(digest):
            return

        inventory.setdefault(
            path,
            set()
        ).add(digest)

    def walk(value):

        if isinstance(value, dict):

            if "path" in value and "sha256" in value:

                add(
                    value["path"],
                    value["sha256"]
                )

            for key, item in value.items():

                if isinstance(item, str):

                    if is_digest(item):

                        add(key, item)

                    sibling = value.get(
                        f"{key}_sha256"
                    )

                    if sibling is not None:
                        add(item, sibling)

                elif isinstance(item, dict):

                    if "sha256" in item:
                        add(key, item["sha256"])

                    walk(item)

                elif isinstance(item, list):

                    walk(item)

        elif isinstance(value, list):

            for item in value:
                walk(item)

    walk(document)

    return inventory


def verified_source(path, inventories):

    path = Path(path).resolve()

    expected = set()

    for inventory in inventories:

        for name, digests in inventory.items():

            candidate = Path(name)

            if (
                candidate == path

                or (ROOT / candidate).resolve() == path

                or (ADV / candidate).resolve() == path

                or (
                    len(candidate.parts) == 1
                    and candidate.name == path.name
                )
            ):

                expected.update(digests)

    require(
        f"Unique registered checksum: {relative(path)}",
        len(expected) == 1
    )

    return verify(
        path,
        next(iter(expected))
    )


def extract_functions(path, names):

    tree = ast.parse(path.read_text())

    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in names
    ]

    require(
        f"Verified function set: {path.name}",
        {node.name for node in functions} == set(names)
    )

    module = ast.Module(
        body=functions,
        type_ignores=[]
    )

    exec(
        compile(module, str(path), "exec"),
        globals()
    )


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("08C2 | SVM CROSS-FITTED DEVELOPMENT PREDICTIONS")
print("=" * 72)


# ============================================================
# 2. PREVENT ACCIDENTAL ARTIFACT OVERWRITING
# ============================================================

for directory in [V, T, P, M]:
    directory.mkdir(parents=True, exist_ok=True)

destinations = [
    MANIFEST,
    LOCK,
    METRICS,
    PROFILES,
    CALIBRATION
]

for fold in FOLDS:

    destinations.append(
        P / (
            f"08C2_A02_outer_{fold:02d}"
            "_development_oof_predictions.csv"
        )
    )

    for crossfit in FOLDS:

        destinations.append(
            M / (
                f"08C2_A02_outer_{fold:02d}"
                f"_crossfit_{crossfit:02d}.joblib"
            )
        )

for path in destinations:

    require(
        f"Output does not already exist: {path.name}",
        not path.exists()
    )


# ============================================================
# 3. VERIFY INHERITED RESEARCH ARTIFACTS
# ============================================================

expected_manifests = {

    "07C_model_specific_protocol_manifest.json":
        "33f20a96143a9b1a54d1f6515a562fd26"
        "c75f7d5085bb25e235ca40066550cac",

    "08A3_guarded_development_loader_manifest.json":
        "cc447de984267285cae94c27567c4b400"
        "9d8dd768f05a4642040e52918143e6f",

    "08B1_logistic_configuration_tuning_manifest.json":
        "e96d4825be5be4e305d8f0d2c94b44dfc"
        "36f4a386cfb4760ac6988d4cada52a7",

    "08B2_logistic_crossfitted_predictions_manifest.json":
        "bf30b300899dcdd351b4953db5b16f5bc"
        "155121bf4bc83fa15afe8eb9302d1cb",

    "08C1_svm_configuration_tuning_manifest.json":
        "7dde35abe6f6d9fcd4b905e0bad1964e"
        "a0524c10876bde3a101284bfef28585a"
}

inventories = []

for filename, digest in expected_manifests.items():

    path = verify(
        V / filename,
        digest
    )

    inventories.append(
        recover_inventory(
            read_json(path)
        )
    )

print("\nInherited experimental provenance: PASS")


# ============================================================
# 4. RECOVER ORIGINAL MODEL PROTOCOL
# ============================================================

protocol_digest = (
    "734a2d7e4b199c92492858e4878ad8813"
    "85e0f284d9eb526ce18769a77a13399"
)

protocol_candidates = [

    path

    for path in (ADV / "configs").rglob("*.json")

    if sha256(path) == protocol_digest
]

require(
    "Unique original model-specific protocol",
    len(protocol_candidates) == 1
)

protocol = read_json(
    verify(
        protocol_candidates[0],
        protocol_digest
    )
)


def find_tfidf_policy(value):

    results = []

    if isinstance(value, dict):

        if {
            "word_tfidf",
            "character_tfidf"
        } <= set(value):

            results.append(value)

        for item in value.values():
            results.extend(find_tfidf_policy(item))

    elif isinstance(value, list):

        for item in value:
            results.extend(find_tfidf_policy(item))

    return results


policies = {

    json.dumps(
        item,
        sort_keys=True
    )

    for item in find_tfidf_policy(protocol)
}

require(
    "Unique TF-IDF representation protocol",
    len(policies) == 1
)

TRADITIONAL = json.loads(
    next(iter(policies))
)

approved_digest = (
    "d4c37d4e2288d3949e74c803d7a12b8ff"
    "ef85a2ca5fd267b66303ace48c9e01a"
)

approved_candidates = [

    path

    for path in (ADV / "configs").rglob("*.json")

    if sha256(path) == approved_digest
]

require(
    "Unique approved development protocol",
    len(approved_candidates) == 1
)

verify(
    approved_candidates[0],
    approved_digest
)

print("Original approved protocol: VERIFIED")


# ============================================================
# 5. RECOVER VERIFIED TRAINING UTILITIES
# ============================================================

b1_source = verified_source(
    S / "08B1_logistic_configuration_tuning.py",
    inventories
)

b2_source = verified_source(
    S / "08B2_logistic_crossfitted_predictions.py",
    inventories
)

c1_source = verified_source(
    S / "08C1_svm_configuration_tuning.py",
    inventories
)

loader_source = verified_source(
    S / "08A3_guarded_development_loader.py",
    inventories
)

extract_functions(

    b1_source,

    ["vectorizer_from_policy"]
)

extract_functions(

    b2_source,

    ["recover_holdout_text"]
)

extract_functions(

    c1_source,

    ["build_pair"]
)

sys.path.insert(
    0,
    str(BASE)
)

sys.path.insert(
    0,
    str(S)
)

preprocessing_source = verify(

    BASE / "dshc_training_preprocessing.py",

    "e441a16b75738267e5c8447fc793d86a3"
    "fb94e9da602560485000b93c2bdee84"
)

from dshc_training_preprocessing import (
    training_target_profile,
    restore_full_probabilities
)

spec = importlib.util.spec_from_file_location(
    "dshc_guarded_loader_08c2",
    loader_source
)

loader_module = importlib.util.module_from_spec(spec)

sys.modules[spec.name] = loader_module

spec.loader.exec_module(loader_module)

GuardedDevelopmentLoader = (
    loader_module.GuardedDevelopmentLoader
)

print("Original representation utilities: VERIFIED")
print("Guarded development loader: VERIFIED")


# ============================================================
# 6. RECOVER SELECTED SVM CONFIGURATIONS
# ============================================================

def find_registered_table(filename):

    matches = list(
        ADV.rglob(filename)
    )

    require(
        f"Unique input table: {filename}",
        len(matches) == 1
    )

    return verified_source(
        matches[0],
        inventories
    )


selected = pd.read_csv(

    find_registered_table(
        "08C1_svm_selected_configurations.csv"
    )
)

registered_thresholds = pd.read_csv(

    find_registered_table(
        "08C1_svm_selected_thresholds.csv"
    )
)


def get_configuration(outer_fold, crossfit_fold):

    subset = selected.loc[

        selected["outer_fold"].eq(outer_fold)

        & selected["crossfit_fold"].eq(crossfit_fold)

        & selected["scope"].eq("nested_tuning")
    ]

    require(
        "Unique nested SVM configuration",
        len(subset) == 1
    )

    row = subset.iloc[0]

    config = {

        "C": float(row["C"]),

        "weighting": str(row["weighting"]),

        "representation": str(row["representation"])
    }

    require(
        "Approved SVM regularization",
        config["C"] in [0.01, 0.1, 1, 10, 100]
    )

    require(
        "Approved weighting",
        config["weighting"] in [
            "UNWEIGHTED",
            "BALANCED"
        ]
    )

    require(
        "Approved representation",
        config["representation"] in [
            "WORD_ONLY",
            "WORD_AND_CHARACTER"
        ]
    )

    return config


def get_thresholds(outer_fold, crossfit_fold, targets):

    subset = registered_thresholds.loc[

        registered_thresholds["outer_fold"].eq(outer_fold)

        & registered_thresholds["crossfit_fold"].eq(crossfit_fold)

        & registered_thresholds["scope"].eq("nested_tuning")
    ]

    result = {}

    for configuration, strategy in VARIANTS.items():

        frame = subset.loc[
            subset["strategy"].eq(strategy)
        ].copy()

        require(
            f"Complete threshold strategy: {strategy}",
            len(frame) == 49
            and frame["target"].is_unique
            and set(frame["target"]) == set(targets)
        )

        values = (

            frame.set_index("target")

            .loc[targets, "threshold"]

            .to_numpy(dtype=float)
        )

        require(
            "Valid threshold values",
            np.isfinite(values).all()
            and ((values > 0) & (values < 1)).all()
        )

        if configuration == "A02_F05":

            require(
                "Original fixed threshold",
                np.allclose(values, 0.5)
            )

        result[configuration] = values

    return result


print("Selected SVM configurations: VERIFIED")
print("Selected classification thresholds: VERIFIED")


# ============================================================
# 7. GROUP-ISOLATED SVM CALIBRATION
# ============================================================

def extract_text(batch):

    for name in ["text", "texts"]:

        if hasattr(batch, name):

            values = getattr(batch, name)

            if values is not None:
                return list(values)

    raise RuntimeError(
        "Original batch text attribute unavailable"
    )


def check_isolation(first, second):

    for key in KEYS:

        require(
            f"Partition isolation: {key}",
            set(first[key]).isdisjoint(
                set(second[key])
            )
        )


def svm_model(config):

    return LinearSVC(

        C=config["C"],

        class_weight=(
            "balanced"
            if config["weighting"] == "BALANCED"
            else None
        ),

        penalty="l2",

        loss="squared_hinge",

        dual="auto",

        tol=1e-4,

        max_iter=10000,

        random_state=42
    )


def sigmoid_model():

    return LogisticRegression(

        C=1.0,

        penalty="l2",

        solver="liblinear",

        max_iter=2000,

        random_state=42
    )


def fit_model(model, features, target):

    with warnings.catch_warnings(record=True) as captured:

        warnings.simplefilter(
            "always",
            ConvergenceWarning
        )

        model.fit(
            features,
            target
        )

    convergence = sum(

        issubclass(
            item.category,
            ConvergenceWarning
        )

        for item in captured
    )

    require(
        "Binary model orientation",
        np.array_equal(
            model.classes_,
            [0, 1]
        )
    )

    return convergence


def margin(model, features):

    values = np.asarray(

        model.decision_function(features),

        dtype=float
    )

    require(
        "Finite SVM decision scores",
        np.isfinite(values).all()
    )

    return values


def fit_full_representation(
    training_text,
    validation_text,
    representation
):

    word = vectorizer_from_policy(
        TRADITIONAL["word_tfidf"]
    )

    word_train = word.fit_transform(
        training_text
    )

    word_test = word.transform(
        validation_text
    )

    character = None

    if representation == "WORD_ONLY":

        return (
            word_train,
            word_test,
            word,
            character
        )

    character = vectorizer_from_policy(
        TRADITIONAL["character_tfidf"]
    )

    char_train = character.fit_transform(
        training_text
    )

    char_test = character.transform(
        validation_text
    )

    full_train = normalize(
        hstack(
            [word_train, char_train],
            format="csr"
        ),
        norm="l2",
        copy=False
    )

    full_test = normalize(
        hstack(
            [word_test, char_test],
            format="csr"
        ),
        norm="l2",
        copy=False
    )

    return (
        full_train,
        full_test,
        word,
        character
    )


calibration_rows = []
profile_rows = []


def train_and_predict(
    fit,
    metadata,
    texts,
    config,
    outer_fold,
    crossfit_fold
):

    fit.require_fit()

    training_metadata = fit.metadata.reset_index(
        drop=True
    )

    check_isolation(
        training_metadata,
        metadata
    )

    training_text = extract_text(fit)

    y = fit.targets.to_numpy(dtype=int)

    targets = list(fit.targets.columns)

    require(
        "Original 49-target training shape",
        y.shape == (len(training_text), 49)
    )

    require(
        "Binary training targets",
        np.isin(y, [0, 1]).all()
    )

    profile = training_target_profile(fit)

    trainable = profile["trainable"].to_numpy(
        dtype=bool
    )

    (
        full_train,
        full_test,
        word,
        character
    ) = fit_full_representation(

        training_text,

        texts,

        config["representation"]
    )

    groups = training_metadata[
        "leakage_group"
    ].to_numpy()

    internal = []

    if len(set(groups)) >= 3:

        splitter = GroupKFold(
            n_splits=3
        )

        seen = np.zeros(
            len(y),
            dtype=int
        )

        for internal_fit, internal_validation in splitter.split(

            np.zeros(len(y)),

            groups=groups
        ):

            check_isolation(

                training_metadata.iloc[internal_fit],

                training_metadata.iloc[internal_validation]
            )

            representations = build_pair(

                [
                    training_text[i]
                    for i in internal_fit
                ],

                [
                    training_text[i]
                    for i in internal_validation
                ]
            )

            x_fit, x_validation = representations[
                config["representation"]
            ]

            internal.append({

                "fit_indices": internal_fit,

                "validation_indices": internal_validation,

                "x_fit": x_fit,

                "x_validation": x_validation
            })

            seen[internal_validation] += 1

        require(
            "Internal calibration OOF coverage",
            np.all(seen == 1)
        )

    probabilities = np.zeros(

        (
            len(texts),
            int(trainable.sum())
        ),

        dtype=float
    )

    classifiers = {}
    calibrators = {}
    fallbacks = {}

    counts = {

        "calibrated_targets": 0,

        "calibration_fallback_targets": 0,

        "constant_targets": 0,

        "internal_svm_fits": 0,

        "full_svm_fits": 0,

        "sigmoid_calibrator_fits": 0,

        "convergence_warnings": 0
    }

    position = 0

    for j, target_name in enumerate(targets):

        target = y[:, j]

        positives = int(target.sum())

        negatives = len(target) - positives

        warning_count = 0

        fallback_probability = None

        reason = ""

        if not trainable[j]:

            status = "ORIGINAL_CONSTANT_TARGET"

            fallback_probability = float(
                target.mean()
            )

            counts["constant_targets"] += 1

        else:

            calibration_possible = (

                len(internal) == 3

                and all(

                    len(
                        np.unique(
                            target[item["fit_indices"]]
                        )
                    ) == 2

                    for item in internal
                )
            )

            if not calibration_possible:

                status = "CALIBRATION_FALLBACK"

                reason = (
                    "INSUFFICIENT_GROUP_ISOLATED_CLASS_SUPPORT"
                )

                fallback_probability = (

                    (positives + 1)

                    / (len(target) + 2)
                )

                probabilities[:, position] = (
                    fallback_probability
                )

                fallbacks[j] = fallback_probability

                counts[
                    "calibration_fallback_targets"
                ] += 1

            else:

                status = "CALIBRATED"

                internal_margins = np.full(
                    len(target),
                    np.nan
                )

                for item in internal:

                    model = svm_model(config)

                    warning_count += fit_model(

                        model,

                        item["x_fit"],

                        target[item["fit_indices"]]
                    )

                    internal_margins[
                        item["validation_indices"]
                    ] = margin(

                        model,

                        item["x_validation"]
                    )

                    counts["internal_svm_fits"] += 1

                require(
                    "Complete internal OOF margins",
                    np.isfinite(internal_margins).all()
                )

                calibrator = sigmoid_model()

                warning_count += fit_model(

                    calibrator,

                    internal_margins.reshape(-1, 1),

                    target
                )

                final_svm = svm_model(config)

                warning_count += fit_model(

                    final_svm,

                    full_train,

                    target
                )

                validation_margin = margin(

                    final_svm,

                    full_test
                )

                probabilities[:, position] = (

                    calibrator.predict_proba(

                        validation_margin.reshape(-1, 1)

                    )[:, 1]
                )

                classifiers[j] = final_svm

                calibrators[j] = calibrator

                counts["calibrated_targets"] += 1

                counts["full_svm_fits"] += 1

                counts["sigmoid_calibrator_fits"] += 1

            position += 1

        counts["convergence_warnings"] += warning_count

        calibration_rows.append({

            "outer_fold": outer_fold,

            "crossfit_fold": crossfit_fold,

            "target_index": j,

            "target": target_name,

            "training_records": len(target),

            "positive_records": positives,

            "negative_records": negatives,

            "calibration_status": status,

            "fallback_reason": reason,

            "fallback_probability": fallback_probability,

            "convergence_warnings": warning_count
        })

    require(
        "Complete calibrated target reconstruction",
        position == int(trainable.sum())
    )

    require(
        "Full calibration accounting",
        counts["calibrated_targets"]
        + counts["calibration_fallback_targets"]
        + counts["constant_targets"] == 49
    )

    require(
        "Internal calibration fit accounting",
        counts["internal_svm_fits"]

        == 3 * counts["full_svm_fits"]
    )

    require(
        "Sigmoid model accounting",
        counts["full_svm_fits"]

        == counts["sigmoid_calibrator_fits"]
    )

    full_probabilities = restore_full_probabilities(

        probabilities,

        profile,

        len(texts)
    )

    require(
        "Complete probability matrix",
        full_probabilities.shape == (len(texts), 49)

        and np.isfinite(full_probabilities).all()

        and (
            (full_probabilities >= 0)
            & (full_probabilities <= 1)
        ).all()
    )

    bundle = {

        "model_id": "A02",

        "outer_fold": outer_fold,

        "crossfit_fold": crossfit_fold,

        "configuration": config,

        "target_columns": targets,

        "training_requirement_ids":
            training_metadata[
                "requirementID"
            ].tolist(),

        "word_vectorizer": word,

        "character_vectorizer": character,

        "classifiers": classifiers,

        "calibrators": calibrators,

        "calibration_fallbacks": fallbacks,

        "training_target_profile": profile,

        "calibration_profiles": counts
    }

    return (

        full_probabilities,

        profile,

        bundle,

        counts
    )


# ============================================================
# 8. CONSTRUCT OPERATIONAL PREDICTION RECORDS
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

    trainable = profile[
        "trainable"
    ].to_numpy(dtype=bool)

    prevalence = profile[
        "training_prevalence"
    ].to_numpy(dtype=float)

    for configuration, vector in thresholds.items():

        predictions = (

            probabilities >= vector[None, :]

        ).astype(int)

        columns = {

            "outer_fold": outer_fold,

            "crossfit_fold": crossfit_fold,

            "configuration": configuration,

            "role": "development_oof",

            "partition_role": "crossfit_holdout",

            "analysis_role": "EXPLORATORY",

            "classification_C": config["C"],

            "weighting": config["weighting"],

            "representation": config["representation"]
        }

        for j, target in enumerate(targets):

            columns[f"prob__{target}"] = probabilities[:, j]

            columns[f"pred__{target}"] = predictions[:, j]

            columns[f"threshold__{target}"] = vector[j]

            columns[f"trainable__{target}"] = trainable[j]

            columns[f"prevalence__{target}"] = prevalence[j]

        features = pd.DataFrame(

            columns,

            index=range(len(metadata))
        )

        frames.append(

            pd.concat(

                [

                    metadata[KEYS].reset_index(drop=True),

                    features
                ],

                axis=1
            )
        )

    return pd.concat(
        frames,
        ignore_index=True
    )


# ============================================================
# 9. GENERATE CROSS-FITTED DEVELOPMENT PREDICTIONS
# ============================================================

print("\nStarting cross-fitted calibrated SVM training")

prediction_files = []

model_files = []

development_counts = {
    1: 860,
    2: 934,
    3: 779
}

all_targets = None

for outer_fold in FOLDS:

    loader = GuardedDevelopmentLoader(
        outer_fold
    )

    outer_frames = []

    for crossfit_fold in FOLDS:

        started = time.perf_counter()

        fit = loader.load(

            stage="crossfit",

            role="crossfit_fit",

            crossfit_fold=crossfit_fold
        )

        metadata, texts = recover_holdout_text(

            loader,

            crossfit_fold
        )

        config = get_configuration(

            outer_fold,

            crossfit_fold
        )

        targets = list(
            fit.targets.columns
        )

        if all_targets is None:
            all_targets = targets

        require(
            "Consistent original target order",
            targets == all_targets
            and len(targets) == 49
        )

        thresholds = get_thresholds(

            outer_fold,

            crossfit_fold,

            targets
        )

        (
            probabilities,
            profile,
            bundle,
            counts
        ) = train_and_predict(

            fit,

            metadata,

            texts,

            config,

            outer_fold,

            crossfit_fold
        )

        bundle["threshold_vectors"] = thresholds

        model_path = M / (

            f"08C2_A02_outer_{outer_fold:02d}"

            f"_crossfit_{crossfit_fold:02d}.joblib"
        )

        joblib.dump(

            bundle,

            model_path,

            compress=3
        )

        SAVED.append(model_path)

        model_files.append(model_path)

        frame = prediction_frames(

            metadata,

            probabilities,

            profile,

            thresholds,

            targets,

            outer_fold,

            crossfit_fold,

            config
        )

        outer_frames.append(frame)

        profile_rows.append({

            "outer_fold": outer_fold,

            "crossfit_fold": crossfit_fold,

            "training_records": len(fit.targets),

            "holdout_records": len(metadata),

            **config,

            **counts,

            "execution_seconds":
                time.perf_counter() - started
        })

        print(

            f"Outer {outer_fold} | "

            f"Crossfit {crossfit_fold} | "

            f"Fit={len(fit.targets)} | "

            f"OOF={len(metadata)} | "

            f"Calibrated={counts['calibrated_targets']} | "

            f"Fallback={counts['calibration_fallback_targets']} | "

            "PASS"
        )

    outer = pd.concat(

        outer_frames,

        ignore_index=True
    )

    require(

        "Complete outer development predictions",

        len(outer)

        == development_counts[outer_fold] * 4
    )

    require(

        "Unique prediction records per configuration",

        not outer.duplicated(

            [

                "requirementID",

                "configuration"
            ]

        ).any()
    )

    for configuration in VARIANTS:

        subset = outer.loc[

            outer["configuration"].eq(configuration)
        ]

        require(

            "Complete development configuration coverage",

            len(subset) == development_counts[outer_fold]
        )

    path = P / (

        f"08C2_A02_outer_{outer_fold:02d}"

        "_development_oof_predictions.csv"
    )

    save_csv(
        path,
        outer
    )

    prediction_files.append(path)

    print(

        f"Outer {outer_fold} | "

        f"Prediction records={len(outer)} | LOCK READY"
    )


# ============================================================
# 10. LOCK PREDICTIONS BEFORE OUTCOME EVALUATION
# ============================================================

profiles = pd.DataFrame(profile_rows)

calibration = pd.DataFrame(calibration_rows)

require(
    "Nine completed crossfit models",
    len(model_files) == 9
)

require(
    "Complete calibration profiles",
    len(calibration) == 9 * 49
)

save_csv(
    PROFILES,
    profiles
)

save_csv(
    CALIBRATION,
    calibration
)

lock_document = {

    "stage": "08C2",

    "model_id": "A02",

    "analysis_role": "EXPLORATORY",

    "development_slots": 2573,

    "prediction_records": 10292,

    "target_dimensions": 49,

    "threshold_variants": list(VARIANTS),

    "crossfit_holdout_used_for_own_training": False,

    "crossfit_holdout_targets_used_for_calibration": False,

    "holdout_targets_loaded_before_prediction_lock": False,

    "outer_test_outcomes_accessed": False,

    "artifacts": [

        artifact(path)

        for path in (

            prediction_files

            + model_files

            + [PROFILES, CALIBRATION]
        )
    ]
}

save_json(
    LOCK,
    lock_document
)

lock_digest = sha256(LOCK)

verify(
    LOCK,
    lock_digest
)

for item in lock_document["artifacts"]:

    verify(

        ROOT / item["path"],

        item["sha256"]
    )

print("\nSVM development OOF predictions: LOCKED")

print(
    "Lock checksum:",
    lock_digest
)


# ============================================================
# 11. CLASSIFICATION EVALUATION UTILITIES
# ============================================================

def classification_metrics(gold, predicted):

    gold = np.asarray(gold, dtype=int)

    predicted = np.asarray(
        predicted,
        dtype=int
    )

    require(
        "Classification matrix alignment",
        gold.shape == predicted.shape
    )

    tp = (
        (gold == 1)
        & (predicted == 1)
    ).sum(axis=0)

    fp = (
        (gold == 0)
        & (predicted == 1)
    ).sum(axis=0)

    fn = (
        (gold == 1)
        & (predicted == 0)
    ).sum(axis=0)

    precision_denominator = tp.sum() + fp.sum()

    recall_denominator = tp.sum() + fn.sum()

    micro_denominator = (

        2 * tp.sum()

        + fp.sum()

        + fn.sum()
    )

    denominators = (
        2 * tp + fp + fn
    )

    label_f1 = np.divide(

        2 * tp,

        denominators,

        out=np.zeros(
            len(tp),
            dtype=float
        ),

        where=denominators > 0
    )

    return {

        "micro_precision": float(

            tp.sum() / precision_denominator

            if precision_denominator else 0
        ),

        "micro_recall": float(

            tp.sum() / recall_denominator

            if recall_denominator else 0
        ),

        "micro_f1": float(

            2 * tp.sum() / micro_denominator

            if micro_denominator else 0
        ),

        "macro_f1": float(label_f1.mean()),

        "exact_set_accuracy": float(

            np.all(gold == predicted, axis=1).mean()
        ),

        "empty_prediction_rate": float(

            (predicted.sum(axis=1) == 0).mean()
        )
    }


def evaluate(gold, predicted, context):

    result = {

        **context,

        "records": len(gold),

        "analysis_role": "EXPLORATORY"
    }

    for name, start, end in [

        ("parent", 0, 9),

        ("child", 9, 49),

        ("all", 0, 49)
    ]:

        values = classification_metrics(

            gold[:, start:end],

            predicted[:, start:end]
        )

        for metric, value in values.items():

            result[f"{name}_{metric}"] = value

    return result


# ============================================================
# 12. EVALUATE LOCKED DEVELOPMENT OUTCOMES
# ============================================================

print("\nEvaluating locked SVM development predictions")

metric_rows = []

pooled = {

    configuration: {

        "gold": [],

        "predicted": []
    }

    for configuration in VARIANTS
}

for outer_fold, path in zip(
    FOLDS,
    prediction_files
):

    expected_digest = next(

        item["sha256"]

        for item in lock_document["artifacts"]

        if item["path"] == relative(path)
    )

    verify(
        path,
        expected_digest
    )

    frame = pd.read_csv(

        path,

        dtype={key: str for key in KEYS}
    )

    loader = GuardedDevelopmentLoader(
        outer_fold
    )

    # Only permitted outer DEVELOPMENT targets are accessed.
    # Outer test and reserved calibration roles are not loaded.

    development = loader.load(

        stage="outer",

        role="train"
    )

    require(

        "Development gold target order",

        list(development.targets.columns)
        == all_targets
    )

    gold_table = development.targets.copy()

    gold_table.index = (

        development.metadata["requirementID"]

        .astype(str)

        .tolist()
    )

    require(
        "Unique development gold IDs",
        gold_table.index.is_unique
    )

    for configuration in VARIANTS:

        subset = frame.loc[

            frame["configuration"].eq(configuration)

        ].reset_index(drop=True)

        require(

            "Complete development gold alignment",

            set(subset["requirementID"])

            == set(gold_table.index)
        )

        gold = gold_table.loc[

            subset["requirementID"],

            all_targets

        ].to_numpy(dtype=int)

        probabilities = subset[

            [f"prob__{target}" for target in all_targets]

        ].to_numpy(dtype=float)

        predictions = subset[

            [f"pred__{target}" for target in all_targets]

        ].to_numpy(dtype=int)

        thresholds = subset[

            [f"threshold__{target}" for target in all_targets]

        ].to_numpy(dtype=float)

        require(

            "Locked threshold reproduction",

            np.array_equal(

                predictions,

                (probabilities >= thresholds).astype(int)
            )
        )

        for crossfit_fold in FOLDS:

            mask = subset[

                "crossfit_fold"

            ].eq(crossfit_fold).to_numpy()

            metric_rows.append(

                evaluate(

                    gold[mask],

                    predictions[mask],

                    {

                        "configuration": configuration,

                        "scope": "CROSSFIT",

                        "outer_fold": outer_fold,

                        "crossfit_fold": crossfit_fold
                    }
                )
            )

        metric_rows.append(

            evaluate(

                gold,

                predictions,

                {

                    "configuration": configuration,

                    "scope": "OUTER",

                    "outer_fold": outer_fold,

                    "crossfit_fold": None
                }
            )
        )

        pooled[configuration]["gold"].append(gold)

        pooled[configuration]["predicted"].append(
            predictions
        )

    print(

        f"Outer {outer_fold} | "

        "Gold alignment=PASS | "

        "Threshold reproduction=PASS"
    )

for configuration, values in pooled.items():

    gold = np.concatenate(
        values["gold"],
        axis=0
    )

    predicted = np.concatenate(
        values["predicted"],
        axis=0
    )

    require(

        "Pooled development prediction slots",

        len(gold) == 2573
    )

    metric_rows.append(

        evaluate(

            gold,

            predicted,

            {

                "configuration": configuration,

                "scope": "POOLED",

                "outer_fold": None,

                "crossfit_fold": None
            }
        )
    )

metrics = pd.DataFrame(metric_rows)

require(
    "Complete classification metric profiles",
    len(metrics) == 52
)

save_csv(
    METRICS,
    metrics
)


# ============================================================
# 13. FINAL SCIENTIFIC MANIFEST
# ============================================================

for item in lock_document["artifacts"]:

    verify(

        ROOT / item["path"],

        item["sha256"]
    )

require(
    "Original prediction lock preserved",
    sha256(LOCK) == lock_digest
)

elapsed = time.perf_counter() - START

count_columns = [

    "calibrated_targets",

    "calibration_fallback_targets",

    "constant_targets",

    "internal_svm_fits",

    "full_svm_fits",

    "sigmoid_calibrator_fits",

    "convergence_warnings"
]

totals = {

    name: int(profiles[name].sum())

    for name in count_columns
}

manifest_document = {

    "stage": "08C2",

    "description":
        "Calibrated SVM cross-fitted development predictions",

    "model_id": "A02",

    "analysis_role": "EXPLORATORY",

    "outer_folds": 3,

    "crossfit_classifier_refits": 9,

    "serialized_model_bundles": 9,

    "development_slots": 2573,

    "threshold_variants": 4,

    "locked_prediction_records": 10292,

    "metric_profiles": len(metrics),

    "calibration_target_profiles": len(calibration),

    "calibration_summary": totals,

    "execution_seconds": elapsed,

    "validation_checks": CHECKS,

    "failed_validation_checks": 0,

    "prediction_lock_sha256": lock_digest,

    "heldout_predictions_generated": False,

    "outer_test_outcomes_accessed": False,

    "crossfit_predictions_locked_before_evaluation": True,

    "frozen_artifacts_modified": False,

    "verified_inputs": VERIFIED,

    "source_script": artifact(
        Path(__file__).resolve()
    ),

    "artifacts": [

        artifact(path)

        for path in SAVED
    ]
}

save_json(

    MANIFEST,

    manifest_document
)


# ============================================================
# 14. TERMINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)

print("08C2 | FINAL CALIBRATED SVM OOF SUMMARY")

print("=" * 72)

print("Crossfit classifier refits      : 9")

print("Serialized model bundles        : 9")

print("Development slots               : 2573")

print("Threshold variants              : 4")

print("Locked prediction records       : 10292")

print("Metric profiles                 :", len(metrics))

print("Calibration target profiles     :", len(calibration))

print("Calibrated targets              :", totals["calibrated_targets"])

print("Calibration fallback targets    :", totals["calibration_fallback_targets"])

print("Constant targets                :", totals["constant_targets"])

print("Internal SVM fits               :", totals["internal_svm_fits"])

print("Full-partition SVM fits          :", totals["full_svm_fits"])

print("Sigmoid calibrator fits          :", totals["sigmoid_calibrator_fits"])

print("Convergence warnings             :", totals["convergence_warnings"])

print(f"Execution seconds                : {elapsed:.2f}")

print("Validation checks                :", CHECKS)

print("Failed validation checks         : 0")


print("\nPOOLED DEVELOPMENT OOF PERFORMANCE")

columns = [

    "configuration",

    "records",

    "child_micro_precision",

    "child_micro_recall",

    "child_micro_f1",

    "child_macro_f1",

    "child_exact_set_accuracy",

    "child_empty_prediction_rate"
]

print(

    metrics.loc[

        metrics["scope"].eq("POOLED"),

        columns

    ].to_string(

        index=False,

        float_format=lambda value: f"{value:.6f}"
    )
)


print("\nFOLD-SPECIFIC CHILD MICRO-F1")

print(

    metrics.loc[

        metrics["scope"].eq("OUTER")

    ].pivot(

        index="outer_fold",

        columns="configuration",

        values="child_micro_f1"

    ).to_string(

        float_format=lambda value: f"{value:.6f}"
    )
)


print("\nCALIBRATION STATUS DISTRIBUTION")

print(

    calibration["calibration_status"]

    .value_counts()

    .to_string()
)

print("\nRESEARCH STATUS")

print("A02 cross-fitted predictions     : COMPLETED")

print("Group-isolated calibration       : COMPLETED")

print("Development prediction lock      : VERIFIED")

print("Four threshold variants          : EVALUATED")

print("Final classifier refitting       : PENDING")

print("Outer test predictions           : NOT GENERATED")

print("Outer test outcome analysis      : NO")

print("Independent external evaluation  : NOT APPROVED")

print("Research role                    : EXPLORATORY")

print("Frozen artifacts modified        : NO")

print("\nPREDICTION LOCK CHECKSUM")

print(lock_digest)

print("\nMANIFEST CHECKSUM")

print(sha256(MANIFEST))

print("=" * 72)

print("08C2 | CALIBRATED SVM OOF EVALUATION COMPLETED")

print("=" * 72)
