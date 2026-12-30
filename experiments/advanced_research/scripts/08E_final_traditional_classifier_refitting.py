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
# 08E | PATHS AND EXPERIMENTAL CONSTANTS
# ============================================================

START = time.perf_counter()

ROOT = Path(__file__).resolve().parents[3]

ADV = ROOT / "experiments/advanced_research"

S = ADV / "scripts"
V = ADV / "outputs/validated"
T = ADV / "outputs/tables"

M = ADV / "models/classification"

BASE = ROOT / "experiments/baselines/scripts"

MODELS = ["A01", "A02"]

FOLDS = [1, 2, 3]

KEYS = [
    "requirementID",
    "projectID",
    "leakage_group"
]

STRATEGIES = {

    "F05": "FIXED_0_5",

    "GT": "GLOBAL_TUNED",

    "LT": "LEVEL_SPECIFIC_TUNED",

    "PL": "REGULARIZED_PER_LABEL"
}

DEVELOPMENT_COUNTS = {

    1: 860,

    2: 934,

    3: 779
}

MANIFEST = (

    V / "08E_final_traditional_classifier_refitting_manifest.json"
)

LOCK = (

    V / "08E_traditional_classifier_training_lock.json"
)

REGISTER = (

    T / "08E_final_traditional_classifier_register.csv"
)

PROFILES = (

    T / "08E_final_traditional_model_profiles.csv"
)

THRESHOLD_REGISTER = (

    T / "08E_final_traditional_threshold_register.csv"
)

TARGET_PROFILES = (

    T / "08E_final_traditional_target_profiles.csv"
)

SAVED = []
VERIFIED = {}
CHECKS = 0

calibration_rows = []

SYNTHETIC_TEXT = [

    "The system shall record a status message."
]

SYNTHETIC_METADATA = pd.DataFrame({

    "requirementID": ["__08E_SYNTHETIC_REQUIREMENT__"],

    "projectID": ["__08E_SYNTHETIC_PROJECT__"],

    "leakage_group": ["__08E_SYNTHETIC_COMPONENT__"]
})


# ============================================================
# 1. INITIAL INTEGRITY UTILITIES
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


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("08E | FINAL TRADITIONAL CLASSIFIER REFITTING")
print("=" * 72)


# ============================================================
# 2. VERIFY ORIGINAL TRAINING IMPLEMENTATION
# ============================================================

c2_manifest_path = (

    V / "08C2_svm_crossfitted_predictions_manifest.json"
)

require(

    "Original SVM training manifest integrity",

    sha256(c2_manifest_path)

    == (
        "3809da9a16285a1454652ea1ef920e7e9"
        "fb8d27bcd5907aa8e23a935e15d8116"
    )
)

c2_manifest = json.loads(

    c2_manifest_path.read_text()
)

c2_source = (

    S / "08C2_svm_crossfitted_predictions.py"
)

require(

    "Verified SVM implementation",

    sha256(c2_source)

    == c2_manifest["source_script"]["sha256"]
)

utility_names = {

    "require",

    "sha256",

    "relative",

    "verify",

    "artifact",

    "save_json",

    "save_csv",

    "read_json",

    "is_digest",

    "recover_inventory",

    "verified_source",

    "extract_functions",

    "find_tfidf_policy",

    "extract_text",

    "check_isolation",

    "svm_model",

    "sigmoid_model",

    "fit_model",

    "margin",

    "fit_full_representation",

    "train_and_predict"
}

tree = ast.parse(
    c2_source.read_text()
)

functions = [

    node

    for node in tree.body

    if isinstance(node, ast.FunctionDef)

    and node.name in utility_names
]

require(

    "Complete original training utility set",

    {node.name for node in functions}

    == utility_names
)

exec(

    compile(

        ast.Module(

            body=functions,

            type_ignores=[]
        ),

        str(c2_source),

        "exec"
    ),

    globals()
)

# Preserve the original SVM function under a distinct name.

train_svm = train_and_predict

verify(

    c2_source,

    c2_manifest["source_script"]["sha256"]
)


# ============================================================
# 3. PROTECT EXISTING OUTPUTS
# ============================================================

for directory in [

    T,

    V,

    M / "A01",

    M / "A02"
]:

    directory.mkdir(

        parents=True,

        exist_ok=True
    )

destinations = [

    MANIFEST,

    LOCK,

    REGISTER,

    PROFILES,

    THRESHOLD_REGISTER,

    TARGET_PROFILES
]

for model in MODELS:

    for fold in FOLDS:

        destinations.append(

            M / model / (

                f"08E_{model}_outer_{fold:02d}"

                "_final.joblib"
            )
        )

for path in destinations:

    require(

        f"Output not previously generated: {path.name}",

        not path.exists()
    )


# ============================================================
# 4. VERIFY INHERITED RESEARCH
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
        "a0524c10876bde3a101284bfef28585a",

    "08C2_svm_crossfitted_predictions_manifest.json":
        "3809da9a16285a1454652ea1ef920e7e9"
        "fb8d27bcd5907aa8e23a935e15d8116",

    "08D_traditional_classifier_comparison_manifest.json":
        "93b61281f07c606e94167f8a369fe915e"
        "459a7203020617bc30113f8cba19013"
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

verify(

    V / "08B2_A01_development_oof_lock.json",

    "ba50fcd93d0436be16901853beb5d5e5f"
    "14d5cfa044c5b12bca5b0fe71dfea32"
)

verify(

    V / "08C2_A02_development_oof_lock.json",

    "190fd6403a84ae6ae0a68dedfd1be8cc3"
    "8e855c89d42f0734b6648626acd0dc9"
)

print("\nInherited tuning and OOF provenance: PASS")


# ============================================================
# 5. RECOVER APPROVED MODEL POLICY
# ============================================================

def find_config(digest):

    matches = [

        path

        for path in (ADV / "configs").rglob("*.json")

        if sha256(path) == digest
    ]

    require(

        "Unique approved configuration",

        len(matches) == 1
    )

    return verify(

        matches[0],

        digest
    )


policy_path = find_config(

    "734a2d7e4b199c92492858e4878ad8813"
    "85e0f284d9eb526ce18769a77a13399"
)

find_config(

    "d4c37d4e2288d3949e74c803d7a12b8ff"
    "ef85a2ca5fd267b66303ace48c9e01a"
)

policy = read_json(policy_path)

tfidf_policies = {

    json.dumps(item, sort_keys=True)

    for item in find_tfidf_policy(policy)
}

require(

    "Unique original TF-IDF policy",

    len(tfidf_policies) == 1
)

TRADITIONAL = json.loads(

    next(iter(tfidf_policies))
)

b1_source = verified_source(

    S / "08B1_logistic_configuration_tuning.py",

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

    c1_source,

    ["build_pair"]
)

verify(

    BASE / "dshc_training_preprocessing.py",

    "e441a16b75738267e5c8447fc793d86a3"
    "fb94e9da602560485000b93c2bdee84"
)

sys.path.insert(0, str(BASE))

sys.path.insert(0, str(S))

from dshc_training_preprocessing import (

    training_target_profile,

    restore_full_probabilities
)

spec = importlib.util.spec_from_file_location(

    "dshc_guarded_loader_08e",

    loader_source
)

loader_module = importlib.util.module_from_spec(spec)

sys.modules[spec.name] = loader_module

spec.loader.exec_module(loader_module)

GuardedDevelopmentLoader = (

    loader_module.GuardedDevelopmentLoader
)

print("Original approved model protocol: VERIFIED")

print("Original guarded development loader: VERIFIED")


# ============================================================
# 6. RECOVER FINAL-REFIT CONFIGURATIONS
# ============================================================

def find_registered_table(filename):

    matches = list(

        ADV.rglob(filename)
    )

    require(

        f"Unique source table: {filename}",

        len(matches) == 1
    )

    return verified_source(

        matches[0],

        inventories
    )


configuration_tables = {}

threshold_tables = {}

for model, prefix in [

    ("A01", "08B1_logistic"),

    ("A02", "08C1_svm")
]:

    configuration_tables[model] = pd.read_csv(

        find_registered_table(

            f"{prefix}_selected_configurations.csv"
        )
    )

    threshold_tables[model] = pd.read_csv(

        find_registered_table(

            f"{prefix}_selected_thresholds.csv"
        )
    )


def get_final_configuration(model, fold):

    frame = configuration_tables[model]

    subset = frame.loc[

        frame["outer_fold"].eq(fold)

        & frame["scope"].eq("final_refit_tuning")
    ]

    require(

        "Unique development-selected final configuration",

        len(subset) == 1
    )

    row = subset.iloc[0]

    config = {

        "C": float(row["C"]),

        "weighting": str(row["weighting"]),

        "representation": str(row["representation"])
    }

    require(

        "Approved regularization value",

        config["C"] in [0.01, 0.1, 1, 10, 100]
    )

    require(

        "Approved classifier weighting",

        config["weighting"]

        in ["UNWEIGHTED", "BALANCED"]
    )

    require(

        "Approved TF-IDF representation",

        config["representation"]

        in ["WORD_ONLY", "WORD_AND_CHARACTER"]
    )

    return config


def get_final_thresholds(model, fold, targets):

    frame = threshold_tables[model]

    subset = frame.loc[

        frame["outer_fold"].eq(fold)

        & frame["scope"].eq("final_refit_tuning")
    ]

    require(

        "Complete registered final thresholds",

        len(subset) == 196
    )

    vectors = {}

    for suffix, strategy in STRATEGIES.items():

        rows = subset.loc[

            subset["strategy"].eq(strategy)
        ]

        require(

            "Registered final threshold target alignment",

            len(rows) == 49

            and rows["target"].is_unique

            and set(rows["target"]) == set(targets)
        )

        vector = (

            rows.set_index("target")

            .loc[targets, "threshold"]

            .to_numpy(dtype=float)
        )

        require(

            "Finite registered thresholds",

            np.isfinite(vector).all()

            and ((vector > 0) & (vector < 1)).all()
        )

        if suffix == "F05":

            require(

                "Fixed threshold preserved",

                np.allclose(vector, 0.5)
            )

        vectors[f"{model}_{suffix}"] = vector

    return vectors


print("Final-refit configuration register: VERIFIED")

print("Final-refit threshold register: VERIFIED")


# ============================================================
# 7. FINAL LOGISTIC REGRESSION REFITTING
# ============================================================

def train_logistic(fit, config, fold):

    fit.require_fit()

    training_text = extract_text(fit)

    targets = list(fit.targets.columns)

    y = fit.targets.to_numpy(dtype=int)

    profile = training_target_profile(fit)

    trainable = profile["trainable"].to_numpy(
        dtype=bool
    )

    require(

        "Complete logistic training targets",

        y.shape == (len(training_text), 49)

        and np.isin(y, [0, 1]).all()
    )

    (

        x_train,

        x_synthetic,

        word,

        character

    ) = fit_full_representation(

        training_text,

        SYNTHETIC_TEXT,

        config["representation"]
    )

    classifiers = {}

    probabilities = np.zeros(

        (1, int(trainable.sum())),

        dtype=float
    )

    target_rows = []

    position = 0

    convergence = 0

    for j, target in enumerate(targets):

        positives = int(y[:, j].sum())

        negatives = len(y) - positives

        warning_count = 0

        if trainable[j]:

            model = LogisticRegression(

                C=config["C"],

                class_weight=(

                    "balanced"

                    if config["weighting"] == "BALANCED"

                    else None
                ),

                solver="liblinear",

                penalty="l2",

                max_iter=2000,

                random_state=42
            )

            warning_count = fit_model(

                model,

                x_train,

                y[:, j]
            )

            probabilities[:, position] = (

                model.predict_proba(x_synthetic)[:, 1]
            )

            classifiers[j] = model

            position += 1

            status = "FITTED_LOGISTIC"

        else:

            status = "ORIGINAL_CONSTANT_TARGET"

        convergence += warning_count

        target_rows.append({

            "model_id": "A01",

            "outer_fold": fold,

            "target_index": j,

            "target": target,

            "training_records": len(y),

            "positive_records": positives,

            "negative_records": negatives,

            "target_status": status,

            "convergence_warnings": warning_count
        })

    require(

        "Complete logistic model accounting",

        position == len(classifiers)

        == int(trainable.sum())
    )

    full_probabilities = restore_full_probabilities(

        probabilities,

        profile,

        1
    )

    bundle = {

        "model_id": "A01",

        "outer_fold": fold,

        "crossfit_fold": None,

        "configuration": config,

        "target_columns": targets,

        "training_requirement_ids":

            fit.metadata["requirementID"].tolist(),

        "word_vectorizer": word,

        "character_vectorizer": character,

        "classifiers": classifiers,

        "training_target_profile": profile
    }

    counts = {

        "trainable_targets": int(trainable.sum()),

        "constant_targets": int((~trainable).sum()),

        "logistic_fits": len(classifiers),

        "internal_svm_fits": 0,

        "full_svm_fits": 0,

        "sigmoid_calibrator_fits": 0,

        "calibration_fallback_targets": 0,

        "convergence_warnings": convergence
    }

    return (

        full_probabilities,

        bundle,

        counts,

        target_rows
    )


# ============================================================
# 8. SERIALIZED MODEL INFERENCE REPRODUCTION
# ============================================================

def replay_prediction(bundle, texts):

    word_features = (

        bundle["word_vectorizer"].transform(texts)
    )

    character = bundle["character_vectorizer"]

    if character is None:

        features = word_features

    else:

        character_features = character.transform(
            texts
        )

        features = normalize(

            hstack(

                [

                    word_features,

                    character_features
                ],

                format="csr"
            ),

            norm="l2",

            copy=False
        )

    profile = bundle["training_target_profile"]

    trainable = profile["trainable"].to_numpy(
        dtype=bool
    )

    probabilities = np.zeros(

        (

            len(texts),

            int(trainable.sum())
        ),

        dtype=float
    )

    position = 0

    for j in range(49):

        if not trainable[j]:
            continue

        if bundle["model_id"] == "A01":

            probabilities[:, position] = (

                bundle["classifiers"][j]

                .predict_proba(features)[:, 1]
            )

        elif j in bundle["calibration_fallbacks"]:

            probabilities[:, position] = (

                bundle["calibration_fallbacks"][j]
            )

        else:

            decision = margin(

                bundle["classifiers"][j],

                features
            )

            probabilities[:, position] = (

                bundle["calibrators"][j]

                .predict_proba(

                    decision.reshape(-1, 1)

                )[:, 1]
            )

        position += 1

    return restore_full_probabilities(

        probabilities,

        profile,

        len(texts)
    )


# ============================================================
# 9. FINAL DEVELOPMENT REFITTING
# ============================================================

register_rows = []

profile_rows = []

threshold_rows = []

target_rows = []

model_files = []

all_targets = None

print("\nStarting final development refits")

for fold in FOLDS:

    loader = GuardedDevelopmentLoader(fold)

    # Only the authorized complete DEVELOPMENT partition.
    # Outer held-out records and calibration roles are excluded.

    fit = loader.load(

        stage="outer",

        role="train"
    )

    fit.require_fit()

    require(

        "Original development population",

        len(fit.targets) == DEVELOPMENT_COUNTS[fold]
    )

    targets = list(fit.targets.columns)

    if all_targets is None:

        all_targets = targets

    require(

        "Consistent original 49-target taxonomy",

        targets == all_targets

        and len(targets) == 49
    )

    check_isolation(

        fit.metadata,

        SYNTHETIC_METADATA
    )

    for model in MODELS:

        started = time.perf_counter()

        config = get_final_configuration(

            model,

            fold
        )

        thresholds = get_final_thresholds(

            model,

            fold,

            targets
        )

        if model == "A01":

            (

                probability,

                bundle,

                counts,

                rows

            ) = train_logistic(

                fit,

                config,

                fold
            )

            target_rows.extend(rows)

        else:

            initial_profiles = len(calibration_rows)

            (

                probability,

                profile,

                bundle,

                svm_counts

            ) = train_svm(

                fit,

                SYNTHETIC_METADATA,

                SYNTHETIC_TEXT,

                config,

                fold,

                None
            )

            counts = {

                **svm_counts,

                "trainable_targets":

                    int(profile["trainable"].sum()),

                "logistic_fits": 0
            }

            for original in calibration_rows[

                initial_profiles:
            ]:

                row = dict(original)

                row["model_id"] = "A02"

                row["target_status"] = row[
                    "calibration_status"
                ]

                target_rows.append(row)

        bundle["threshold_vectors"] = thresholds

        bundle["training_role"] = "DEVELOPMENT_FINAL_REFIT"

        bundle["analysis_role"] = "EXPLORATORY"

        require(

            "Valid synthetic probability matrix",

            probability.shape == (1, 49)

            and np.isfinite(probability).all()

            and (

                (probability >= 0)

                & (probability <= 1)

            ).all()
        )

        path = M / model / (

            f"08E_{model}_outer_{fold:02d}"

            "_final.joblib"
        )

        joblib.dump(

            bundle,

            path,

            compress=3
        )

        SAVED.append(path)

        model_files.append(path)

        recovered = joblib.load(path)

        reproduced = replay_prediction(

            recovered,

            SYNTHETIC_TEXT
        )

        difference = float(

            np.max(

                np.abs(probability - reproduced)
            )
        )

        require(

            "Serialized synthetic probability reproduction",

            difference <= 1e-12
        )

        require(

            "Serialized target ordering preserved",

            recovered["target_columns"] == targets
        )

        for configuration, vector in thresholds.items():

            require(

                "Serialized threshold reproduction",

                np.array_equal(

                    recovered["threshold_vectors"][configuration],

                    vector
                )
            )

            require(

                "Synthetic decision reproduction",

                np.array_equal(

                    probability >= vector,

                    reproduced >= vector
                )
            )

            register_rows.append({

                "outer_fold": fold,

                "model_id": model,

                "configuration": configuration,

                **config,

                "training_records": len(fit.targets),

                "target_dimensions": 49,

                "model_path": relative(path),

                "model_sha256": sha256(path),

                "analysis_role": "EXPLORATORY"
            })

            for j, target in enumerate(targets):

                threshold_rows.append({

                    "outer_fold": fold,

                    "model_id": model,

                    "configuration": configuration,

                    "target_index": j,

                    "target": target,

                    "level": (

                        "PARENT" if j < 9 else "CHILD"
                    ),

                    "threshold": float(vector[j])
                })

        elapsed = time.perf_counter() - started

        profile_rows.append({

            "outer_fold": fold,

            "model_id": model,

            "training_records": len(fit.targets),

            **config,

            **counts,

            "synthetic_reproduction": True,

            "maximum_reproduction_difference": difference,

            "execution_seconds": elapsed
        })

        print(

            f"Outer {fold} | "

            f"{model} | "

            f"Records={len(fit.targets)} | "

            f"Trainable={counts['trainable_targets']} | "

            f"Constant={counts['constant_targets']} | "

            f"Warnings={counts['convergence_warnings']} | "

            f"Reproduction={difference:.3e} | PASS"
        )

        del bundle

        del recovered


# ============================================================
# 10. EXPORT FINAL MODEL REGISTERS
# ============================================================

register = pd.DataFrame(register_rows)

profiles = pd.DataFrame(profile_rows)

threshold_register = pd.DataFrame(threshold_rows)

target_profiles = pd.DataFrame(target_rows)

require(

    "Six complete final classifier bundles",

    len(model_files) == 6

    and len(profiles) == 6
)

require(

    "Twenty-four final classifier configurations",

    len(register) == 24
)

require(

    "Complete final target thresholds",

    len(threshold_register) == 1176
)

require(

    "Complete final training target profiles",

    len(target_profiles) == 294
)

require(

    "No duplicated final classifier configurations",

    not register.duplicated(

        [

            "outer_fold",

            "configuration"
        ]

    ).any()
)

require(

    "Correct final threshold register identity",

    not threshold_register.duplicated(

        [

            "outer_fold",

            "configuration",

            "target"
        ]

    ).any()
)

require(

    "All serialized models reproduced",

    profiles["synthetic_reproduction"].all()
)

save_csv(

    REGISTER,

    register
)

save_csv(

    PROFILES,

    profiles
)

save_csv(

    THRESHOLD_REGISTER,

    threshold_register
)

save_csv(

    TARGET_PROFILES,

    target_profiles
)


# ============================================================
# 11. FINAL TRADITIONAL MODEL TRAINING LOCK
# ============================================================

lock_document = {

    "stage": "08E",

    "classifier_families": MODELS,

    "outer_folds": FOLDS,

    "analysis_role": "EXPLORATORY",

    "final_model_bundles": 6,

    "classifier_configurations": 24,

    "threshold_entries": 1176,

    "training_target_profiles": 294,

    "training_role": "DEVELOPMENT_FINAL_REFIT",

    "configurations_selected_from_development_only": True,

    "thresholds_selected_from_development_only": True,

    "svm_group_isolated_calibration": True,

    "synthetic_reproduction_completed": True,

    "outer_test_predictions_generated": False,

    "outer_test_outcomes_accessed": False,

    "reserved_calibration_accessed": False,

    "primary_classifier_selected": False,

    "artifacts": [

        artifact(path)

        for path in SAVED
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

print("\nFinal traditional classifier training lock: VERIFIED")


# ============================================================
# 12. FINAL SCIENTIFIC MANIFEST
# ============================================================

for filename, digest in expected_manifests.items():

    verify(

        V / filename,

        digest
    )

elapsed = time.perf_counter() - START

manifest_document = {

    "stage": "08E",

    "description":

        "Final traditional classifier refitting",

    "analysis_role": "EXPLORATORY",

    "classifier_families": 2,

    "outer_folds": 3,

    "final_classifier_bundles": 6,

    "classifier_configurations": 24,

    "registered_thresholds": 1176,

    "training_target_profiles": 294,

    "logistic_binary_fits":

        int(profiles["logistic_fits"].sum()),

    "internal_svm_fits":

        int(profiles["internal_svm_fits"].sum()),

    "full_svm_fits":

        int(profiles["full_svm_fits"].sum()),

    "sigmoid_calibrator_fits":

        int(profiles["sigmoid_calibrator_fits"].sum()),

    "calibration_fallback_targets":

        int(profiles["calibration_fallback_targets"].sum()),

    "convergence_warnings":

        int(profiles["convergence_warnings"].sum()),

    "maximum_synthetic_reproduction_difference":

        float(

            profiles["maximum_reproduction_difference"].max()
        ),

    "validation_checks": CHECKS,

    "failed_validation_checks": 0,

    "execution_seconds": elapsed,

    "training_lock_sha256": lock_digest,

    "outer_test_predictions_generated": False,

    "outer_test_outcomes_accessed": False,

    "reserved_calibration_accessed": False,

    "primary_classifier_selected": False,

    "confirmatory_claims_authorized": False,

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
# 13. FINAL TERMINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)

print("08E | FINAL TRADITIONAL CLASSIFIER SUMMARY")

print("=" * 72)

print("Classifier families             : 2")

print("Final classifier refits         : 6")

print("Serialized classifier bundles   : 6")

print("Registered configurations       : 24")

print("Registered target thresholds    : 1176")

print("Training target profiles        : 294")

print(

    "Binary logistic fits            :",

    manifest_document["logistic_binary_fits"]
)

print(

    "Internal SVM fits               :",

    manifest_document["internal_svm_fits"]
)

print(

    "Full-partition SVM fits         :",

    manifest_document["full_svm_fits"]
)

print(

    "Sigmoid calibrator fits         :",

    manifest_document["sigmoid_calibrator_fits"]
)

print(

    "Calibration fallback targets    :",

    manifest_document["calibration_fallback_targets"]
)

print(

    "Convergence warnings            :",

    manifest_document["convergence_warnings"]
)

print("Synthetic reproduction          : 6/6 PASS")

print(

    "Maximum reproduction difference :",

    f"{manifest_document['maximum_synthetic_reproduction_difference']:.3e}"
)

print(f"Execution seconds               : {elapsed:.2f}")

print("Validation checks               :", CHECKS)

print("Failed validation checks        : 0")


print("\nFINAL MODEL CONFIGURATIONS")

print(

    profiles[

        [

            "outer_fold",

            "model_id",

            "C",

            "weighting",

            "representation",

            "training_records",

            "trainable_targets",

            "constant_targets",

            "calibration_fallback_targets",

            "convergence_warnings"
        ]

    ].to_string(index=False)
)

print("\nFINAL GLOBAL CLASSIFICATION THRESHOLDS")

summary_rows = []

for (fold, model, configuration), subset in (

    threshold_register.groupby(

        [

            "outer_fold",

            "model_id",

            "configuration"
        ]
    )
):

    if not configuration.endswith("_GT"):
        continue

    child = subset.loc[

        subset["level"].eq("CHILD"),

        "threshold"
    ]

    summary_rows.append({

        "outer_fold": fold,

        "model_id": model,

        "configuration": configuration,

        "child_threshold_min": child.min(),

        "child_threshold_max": child.max()
    })

print(

    pd.DataFrame(

        summary_rows

    ).to_string(

        index=False,

        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nRESEARCH STATUS")

print("Traditional classifier tuning     : COMPLETED")

print("Traditional development OOF       : COMPLETED")

print("Traditional comparative analysis  : COMPLETED")

print("Final traditional refitting       : COMPLETED")

print("Final classifier bundles          : LOCKED")

print("Synthetic serialization checks    : PASS")

print("Outer test predictions            : NOT GENERATED")

print("Outer test outcomes accessed      : NO")

print("Reserved calibration accessed     : NO")

print("Primary classifier selected       : NO")

print("Original scientific conclusions   : PRESERVED")

print("Research role                     : EXPLORATORY")

print("Frozen artifacts modified         : NO")

print("\nTRAINING LOCK CHECKSUM")

print(lock_digest)

print("\nMANIFEST CHECKSUM")

print(sha256(MANIFEST))

print("=" * 72)

print("08E | FINAL TRADITIONAL REFITTING COMPLETED")

print("=" * 72)
