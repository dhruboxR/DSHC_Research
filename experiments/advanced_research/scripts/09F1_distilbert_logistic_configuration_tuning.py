from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter
from contextlib import redirect_stdout

import ast
import gc
import hashlib
import importlib.util
import io
import json
import sys
import warnings

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    precision_recall_fscore_support
)


# ============================================================
# DSHC RESEARCH
# PHASE 13 | ADVANCED DSHC RESEARCH
# 09F1 | DISTILBERT LOGISTIC CONFIGURATION TUNING
# ============================================================

STARTED = perf_counter()

ROOT = Path(__file__).resolve().parents[3]
ADV = ROOT / "experiments/advanced_research"

S = ADV / "scripts"
V = ADV / "outputs/validated"
T = ADV / "outputs/tables"

MODEL_ID = "A05"
REPRESENTATION = "DISTILBERT"
DIMENSIONS = 768

FOLDS = (1, 2, 3)
TOL = 1e-12

KEYS = [
    "requirementID",
    "projectID",
    "leakage_group"
]

EXPECTED = {
    1: 860,
    2: 934,
    3: 779
}

CHECKS = []
VERIFIED = {}

FIT_RECORDS = []
SCORE_RECORDS = []
CONFIGURATION_RECORDS = []
SELECTED_RECORDS = []
THRESHOLD_RECORDS = []

EMBEDDINGS = {}
ALIGNMENTS = {}
LOOKUPS = {}

CURRENT_OUTER_FOLD = None

PREFIX = "09F1_distilbert_logistic"

OUTPUTS = {
    "fit_diagnostics":
        T / f"{PREFIX}_fit_diagnostics.csv",

    "threshold_evaluations":
        T / f"{PREFIX}_threshold_evaluations.csv",

    "configuration_results":
        T / f"{PREFIX}_configuration_results.csv",

    "selected_configurations":
        T / f"{PREFIX}_selected_configurations.csv",

    "selected_thresholds":
        T / f"{PREFIX}_selected_thresholds.csv",

    "manifest":
        V / f"{PREFIX}_configuration_tuning_manifest.json"
}


# ============================================================
# VALIDATION UTILITIES
# ============================================================

def require(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed
    })

    if not passed:
        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def relative(path):

    return str(
        Path(path).resolve().relative_to(ROOT)
    )


def verify(path, expected):

    path = Path(path)

    require(
        f"Artifact available: {path.name}",
        path.is_file()
    )

    actual = sha256(path)

    require(
        f"Artifact checksum: {path.name}",
        actual == expected
    )

    VERIFIED[relative(path)] = actual

    return path


def read_json(path):

    with Path(path).open(
        encoding="utf-8"
    ) as file:
        return json.load(file)


def artifact(path):

    return {
        "path": relative(path),
        "sha256": sha256(path),
        "size_bytes": Path(path).stat().st_size
    }


def save_csv(path, records):

    with Path(path).open(
        "x",
        encoding="utf-8"
    ) as file:

        pd.DataFrame(records).to_csv(
            file,
            index=False
        )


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

    entries = []

    def walk(value):

        if isinstance(value, dict):

            path = value.get(
                "path",
                value.get("relative_path")
            )

            digest = value.get(
                "sha256",
                value.get("checksum")
            )

            if (
                isinstance(path, str)
                and is_digest(digest)
            ):
                entries.append((path, digest))

            for key, item in value.items():

                if is_digest(item):
                    entries.append((key, item))

                walk(item)

        elif isinstance(value, list):

            for item in value:
                walk(item)

    walk(document)

    return entries


def verified_source(path, documents):

    path = Path(path).resolve()
    hashes = set()

    for document in documents:

        for name, digest in recover_inventory(document):

            candidate = Path(name)

            possible = (
                [candidate]
                if candidate.is_absolute()
                else [
                    ROOT / candidate,
                    ADV / candidate,
                    ADV / "outputs" / candidate
                ]
            )

            if any(
                item.resolve() == path
                for item in possible
            ):
                hashes.add(digest)

    require(
        f"Unique registered source hash: {path.name}",
        len(hashes) == 1
    )

    return verify(
        path,
        next(iter(hashes))
    )


def import_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    require(
        f"Module specification: {name}",
        spec is not None
        and spec.loader is not None
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module


# ============================================================
# START
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("09F1 | DISTILBERT LOGISTIC CONFIGURATION TUNING")
print("=" * 72)

for path in OUTPUTS.values():

    require(
        f"Output does not already exist: {path.name}",
        not path.exists()
    )


# ============================================================
# INHERITED PROVENANCE
# ============================================================

REGISTER = {

    ADV / "configs/"
    "09B_contextual_empirical_training_contract.json":

        "c415302a8a70d6ad3d038b7f8fb8e0fa"
        "175224a2b206f3f69b97d8925fbf4a14",

    V / "09C2_historical_distilbert_reproduction_manifest.json":

        "59bb91e3ba9f0e8205ae324fa5ea9cc4"
        "86ff50edc49f6433ec66ae8e55f505c0",

    V / "09C3_distilbert_development_embedding_manifest.json":

        "1aae38786b5ec4fb5732a1ded6fb4f052"
        "151555d407676ab413fdeb7cfcaba74",

    V / "09C3_distilbert_development_embedding_lock.json":

        "1c911d4148ee3492d2c006b9cf7f31878"
        "9718395a45d00f82f769179c857867c",

    V / "09D1_minilm_logistic_configuration_tuning_manifest.json":

        "679f7e2755a5bc0c4b7531de43797bcc"
        "ed4d7c0fe1ea74baabb2e82914ac6dfc",

    V / "09D2_A03_development_oof_manifest.json":

        "3156a4003ee15fa209fdac0639b95f770"
        "24185921553a63d254c32023e38c161",

    V / "09E1_minilm_svm_configuration_tuning_manifest.json":

        "9e6ee1dce6d9e44806bcf9a2a6881d24"
        "642a050712f57960b4ed4e2ae837c258",

    V / "09E2_A04_development_oof_manifest.json":

        "6154d69098b4b45ab1116963686e91a9"
        "9ad1a185681d4d4a6f5ea69dad0664c1",

    V / "08E_final_traditional_classifier_refitting_manifest.json":

        "9748d972343ead0c5ab47b3bbb6c73e19"
        "b8d20f549fb6655ec72ca61b9728ec0"
}

DOCUMENTS = {}

for path, digest in REGISTER.items():

    verify(path, digest)

    DOCUMENTS[path.name] = read_json(path)

INVENTORIES = list(DOCUMENTS.values())

contract = DOCUMENTS[
    "09B_contextual_empirical_training_contract.json"
]

reproduction = DOCUMENTS[
    "09C2_historical_distilbert_reproduction_manifest.json"
]

registration = DOCUMENTS[
    "09C3_distilbert_development_embedding_manifest.json"
]

embedding_lock = DOCUMENTS[
    "09C3_distilbert_development_embedding_lock.json"
]

a03_manifest = DOCUMENTS[
    "09D1_minilm_logistic_configuration_tuning_manifest.json"
]

require(
    "Historical reproduction gate",
    reproduction["historical_reproduction_gate"] == "PASS"
)

require(
    "A05 reproduction requirement satisfied",
    reproduction[
        "A05_historical_reproduction_requirement_satisfied"
    ] is True
)

require(
    "A05 development training registration",
    registration["A05_development_training_ready"] is True
)

require(
    "A05 embedding lock authorization",
    embedding_lock["A05_development_training_ready"] is True
)

require(
    "DistilBERT checkpoint revision",
    embedding_lock["checkpoint_revision"]
    == "12040accade4e8a0f71eabdb258fecc2e7e948be"
)

require(
    "Original pooling reproduced",
    embedding_lock["pooling"] == "attention_masked_mean"
)

require(
    "Original extraction settings",
    embedding_lock["maximum_sequence_length"] == 256
    and embedding_lock["batch_size"] == 8
)

require(
    "Frozen encoder",
    embedding_lock["encoder_trainable"] is False
)

require(
    "Registered embedding lock integrity",
    registration["embedding_lock_sha256"]
    == sha256(
        V / "09C3_distilbert_development_embedding_lock.json"
    )
)

print("\nContextual empirical protocol: VERIFIED")
print("Historical DistilBERT reproduction: PASS")
print("DistilBERT development embedding lock: VERIFIED")
print("A05 conditional training requirement: SATISFIED")
print("A03 and A04 artifacts: PRESERVED")


# ============================================================
# MATCHED CLASSIFIER PROTOCOL
# ============================================================

embedding_policy = contract["embedding_models"]

THRESHOLD_POLICY = contract["threshold_optimization"]

require(
    "Approved frozen encoder policy",
    embedding_policy["encoder_trainable"] is False
)

C_VALUES = [
    float(value)
    for value in embedding_policy["regularization_C"]
]

require(
    "Matched regularization candidates",
    C_VALUES == [0.01, 0.1, 1.0, 10.0, 100.0]
)

require(
    "Matched class weighting policy",
    embedding_policy["class_weight"]
    == [None, "balanced"]
)

GRID = a03_manifest["threshold_grid"]

require(
    "Matched threshold candidates",
    len(GRID) == 26
    and 0.5 in GRID
)

CONFIGS = [
    {
        "C": C,
        "weighting": weighting,
        "representation": REPRESENTATION
    }
    for C in C_VALUES
    for weighting in [
        "UNWEIGHTED",
        "BALANCED"
    ]
]


# ============================================================
# GUARDED LOADER AND TARGET UTILITIES
# ============================================================

loader_path = verified_source(
    S / "08A3_guarded_development_loader.py",
    INVENTORIES
)

preprocessing_path = verify(
    ROOT / "experiments/baselines/scripts/"
    "dshc_training_preprocessing.py",
    "e441a16b75738267e5c8447fc793d86a3"
    "fb94e9da602560485000b93c2bdee84"
)

sys.path.insert(
    0,
    str(S)
)

sys.path.insert(
    0,
    str(preprocessing_path.parent)
)

loader_module = import_module(
    "dshc_advanced_guarded_loader",
    loader_path
)

preprocessing = import_module(
    "dshc_training_preprocessing",
    preprocessing_path
)

GuardedDevelopmentLoader = (
    loader_module.GuardedDevelopmentLoader
)

training_target_profile = (
    preprocessing.training_target_profile
)

restore_full_probabilities = (
    preprocessing.restore_full_probabilities
)

threshold_probabilities = (
    preprocessing.threshold_probabilities
)

print("Guarded development loader: VERIFIED")
print("Original target utilities: VERIFIED")


# ============================================================
# RECOVER ORIGINAL TUNING FUNCTIONS
# ============================================================

original_source = verified_source(
    S / "08B1_logistic_configuration_tuning.py",
    INVENTORIES
)

FUNCTIONS = {
    "config_key",
    "f1_metrics",
    "evaluate_threshold",
    "best_threshold",
    "select_configuration",
    "register_threshold_strategies",
    "tune_scope"
}

tree = ast.parse(
    original_source.read_text(
        encoding="utf-8"
    )
)

nodes = [
    node
    for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in FUNCTIONS
]

require(
    "Complete original tuning functions",
    {node.name for node in nodes} == FUNCTIONS
)


class ModelAdaptation(ast.NodeTransformer):

    def visit_Constant(self, node):

        if isinstance(node.value, str):

            value = node.value

            if value == "A01":
                value = MODEL_ID

            value = value.replace(
                "Configurations=20/20",
                "Configurations=10/10"
            )

            return ast.copy_location(
                ast.Constant(value=value),
                node
            )

        return node


module = ast.Module(
    body=nodes,
    type_ignores=[]
)

module = ModelAdaptation().visit(module)

ast.fix_missing_locations(module)

exec(
    compile(
        module,
        str(original_source),
        "exec"
    ),
    globals()
)

print("Matched logistic tuning functions: RECOVERED")


# ============================================================
# LOAD REGISTERED DISTILBERT EMBEDDINGS
# ============================================================

print("\nLoading locked DistilBERT embeddings")

registered_folds = {
    int(item["outer_fold"]): item
    for item in embedding_lock["folds"]
}

require(
    "Complete registered embedding folds",
    set(registered_folds) == set(FOLDS)
)

for fold in FOLDS:

    entry = registered_folds[fold]

    array_record = entry["embeddings"]

    alignment_record = entry["alignment"]

    array_path = verify(
        ROOT / array_record["path"],
        array_record["sha256"]
    )

    alignment_path = verify(
        ROOT / alignment_record["path"],
        alignment_record["sha256"]
    )

    matrix = np.load(
        array_path,
        allow_pickle=False
    )

    alignment = pd.read_csv(
        alignment_path,
        dtype=str,
        keep_default_na=False
    )

    require(
        f"Outer {fold}: embedding dimensions",
        matrix.shape == (
            EXPECTED[fold],
            DIMENSIONS
        )
    )

    require(
        f"Outer {fold}: float32 embeddings",
        matrix.dtype == np.float32
    )

    require(
        f"Outer {fold}: finite embeddings",
        np.isfinite(matrix).all()
    )

    require(
        f"Outer {fold}: alignment length",
        len(alignment) == len(matrix)
    )

    require(
        f"Outer {fold}: unique identities",
        alignment["requirementID"].is_unique
    )

    require(
        f"Outer {fold}: development role",
        alignment["partition_role"].eq(
            "development"
        ).all()
    )

    require(
        f"Outer {fold}: registered fold identity",
        alignment["outer_fold"].astype(int).eq(
            fold
        ).all()
    )

    row_columns = [
        column
        for column in [
            "embedding_row_index",
            "row_index"
        ]
        if column in alignment.columns
    ]

    require(
        "Registered embedding row index",
        len(row_columns) >= 1
    )

    for column in row_columns:

        require(
            "Exact matrix row ordering",
            np.array_equal(
                alignment[column].astype(int).to_numpy(),
                np.arange(len(matrix))
            )
        )

    require(
        f"Outer {fold}: L2-normalized embeddings",
        np.allclose(
            np.linalg.norm(
                matrix.astype(np.float64),
                axis=1
            ),
            1.0,
            atol=1e-6,
            rtol=0
        )
    )

    EMBEDDINGS[fold] = matrix

    ALIGNMENTS[fold] = alignment

    LOOKUPS[fold] = {
        requirement: index
        for index, requirement in enumerate(
            alignment["requirementID"]
        )
    }

    print(
        f"Outer {fold} | "
        f"Shape={matrix.shape} | PASS"
    )


# ============================================================
# DEVELOPMENT FEATURE SELECTION
# ============================================================

def batch_embeddings(batch):

    fold = CURRENT_OUTER_FOLD

    metadata = batch.metadata.copy()

    for column in KEYS:

        metadata[column] = metadata[
            column
        ].astype(str)

    ids = metadata["requirementID"].tolist()

    require(
        "Unique batch identities",
        len(ids) == len(set(ids))
    )

    lookup = LOOKUPS[fold]

    require(
        "Development-only embedding access",
        set(ids).issubset(lookup)
    )

    indices = [
        lookup[identifier]
        for identifier in ids
    ]

    aligned = ALIGNMENTS[fold].iloc[indices]

    for column in KEYS:

        require(
            f"Embedding alignment: {column}",
            metadata[column].tolist()
            == aligned[column].tolist()
        )

    expected_hashes = aligned[
        "text_sha256"
    ].tolist()

    observed_hashes = [
        hashlib.sha256(
            str(text).encode("utf-8")
        ).hexdigest()
        for text in batch.text
    ]

    require(
        "Requirement text integrity",
        expected_hashes == observed_hashes
    )

    return EMBEDDINGS[fold][indices]


def build_representations(fit, validation):

    fit.require_fit()

    for column in KEYS:

        require(
            f"Training-validation isolation: {column}",
            set(
                fit.metadata[column].astype(str)
            ).isdisjoint(
                validation.metadata[column].astype(str)
            )
        )

    return {
        REPRESENTATION: (
            batch_embeddings(fit),
            batch_embeddings(validation)
        )
    }


# ============================================================
# MATCHED LOGISTIC REGRESSION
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

    y = fit.targets.to_numpy(dtype=int)

    profile = training_target_profile(fit)

    require(
        "Original 49-target dimensions",
        y.shape[1] == 49
    )

    require(
        "Binary training targets",
        np.isin(y, [0, 1]).all()
    )

    require(
        "Training-validation target alignment",
        fit.targets.columns.tolist()
        == validation.targets.columns.tolist()
    )

    trainable = profile[
        "trainable"
    ].to_numpy(dtype=bool)

    x_fit, x_validation = matrices[
        config["representation"]
    ]

    require(
        "Feature-target alignment",
        len(x_fit) == len(y)
    )

    probabilities = np.empty(
        (
            len(x_validation),
            int(trainable.sum())
        ),
        dtype=float
    )

    weighting = (
        "balanced"
        if config["weighting"] == "BALANCED"
        else None
    )

    fit_count = 0
    warning_count = 0

    for position, target_index in enumerate(
        np.flatnonzero(trainable)
    ):

        classifier = LogisticRegression(
            C=float(config["C"]),
            penalty="l2",
            solver="liblinear",
            class_weight=weighting,
            max_iter=2000,
            random_state=42
        )

        with warnings.catch_warnings(
            record=True
        ) as observed:

            warnings.simplefilter(
                "always",
                ConvergenceWarning
            )

            classifier.fit(
                x_fit,
                y[:, target_index]
            )

        warning_count += sum(
            issubclass(
                item.category,
                ConvergenceWarning
            )
            for item in observed
        )

        require(
            "Binary class orientation",
            np.array_equal(
                classifier.classes_,
                np.array([0, 1])
            )
        )

        probabilities[:, position] = (
            classifier.predict_proba(
                x_validation
            )[:, 1]
        )

        fit_count += 1

    output = restore_full_probabilities(
        probabilities,
        profile,
        len(x_validation)
    )

    require(
        "Restored probability dimensions",
        output.shape == (
            len(x_validation),
            49
        )
    )

    require(
        "Finite probability matrix",
        np.isfinite(output).all()
    )

    require(
        "Valid probability range",
        ((output >= 0) & (output <= 1)).all()
    )

    FIT_RECORDS.append({

        "model_id": MODEL_ID,

        "scope": scope,

        "outer_fold": outer_fold,

        "crossfit_fold": crossfit_fold,

        "tuning_fold": tuning_fold,

        **config,

        "training_records": len(x_fit),

        "validation_records": len(x_validation),

        "feature_dimensions": DIMENSIONS,

        "trainable_targets": int(trainable.sum()),

        "constant_targets": int((~trainable).sum()),

        "binary_classifier_fits": fit_count,

        "convergence_warnings": warning_count
    })

    return output


# ============================================================
# DISTILBERT DEVELOPMENT TUNING
# ============================================================

print("\nStarting DistilBERT logistic development tuning")
print(f"Configuration candidates: {len(CONFIGS)}")
print(f"Threshold candidates: {len(GRID)}")

for outer_fold in FOLDS:

    CURRENT_OUTER_FOLD = outer_fold

    loader = GuardedDevelopmentLoader(outer_fold)

    for crossfit_fold in [
        1,
        2,
        3,
        None
    ]:

        started = perf_counter()

        with redirect_stdout(io.StringIO()):

            tune_scope(
                loader,
                outer_fold,
                crossfit_fold
            )

        selected = SELECTED_RECORDS[-1]

        scope_label = (
            "FINAL_REFIT"
            if crossfit_fold is None
            else f"CROSSFIT_{crossfit_fold}"
        )

        print(
            f"Outer {outer_fold} | "
            f"{scope_label} | "
            f"C={selected['C']} | "
            f"{selected['weighting']} | "
            f"Threshold={selected['selected_global_threshold']} | "
            f"F1={selected['mean_child_micro_f1']:.6f} | "
            f"Seconds={perf_counter() - started:.2f}",
            flush=True
        )

    del loader

    gc.collect()


# ============================================================
# FINAL RECONCILIATION
# ============================================================

require(
    "Expected classifier pipeline fits",
    len(FIT_RECORDS) == 360
)

require(
    "Expected threshold evaluations",
    len(SCORE_RECORDS) == 9360
)

require(
    "Expected configuration comparisons",
    len(CONFIGURATION_RECORDS) == 120
)

require(
    "Expected selected configurations",
    len(SELECTED_RECORDS) == 12
)

require(
    "Expected registered target thresholds",
    len(THRESHOLD_RECORDS) == 2352
)

for records in [
    FIT_RECORDS,
    SCORE_RECORDS,
    CONFIGURATION_RECORDS,
    SELECTED_RECORDS,
    THRESHOLD_RECORDS
]:

    require(
        "A05 model identity preserved",
        all(
            item.get("model_id") == MODEL_ID
            for item in records
        )
    )

total_fits = sum(
    item["binary_classifier_fits"]
    for item in FIT_RECORDS
)

total_warnings = sum(
    item["convergence_warnings"]
    for item in FIT_RECORDS
)

require(
    "Matched A03 binary classifier fit population",
    total_fits == a03_manifest["binary_logistic_fits"]
)

require(
    "All validation checks passed",
    all(
        item["passed"]
        for item in CHECKS
    )
)


# ============================================================
# SAVE TABLES
# ============================================================

TABLE_RECORDS = {
    "fit_diagnostics":
        FIT_RECORDS,

    "threshold_evaluations":
        SCORE_RECORDS,

    "configuration_results":
        CONFIGURATION_RECORDS,

    "selected_configurations":
        SELECTED_RECORDS,

    "selected_thresholds":
        THRESHOLD_RECORDS
}

for name, records in TABLE_RECORDS.items():

    save_csv(
        OUTPUTS[name],
        records
    )


# ============================================================
# FINAL MANIFEST
# ============================================================

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "script": "09F1",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "analysis_role": "EXPLORATORY",

    "model_id": MODEL_ID,

    "classifier": "DISTILBERT_LOGISTIC_REGRESSION",

    "representation": REPRESENTATION,

    "checkpoint_revision":
        "12040accade4e8a0f71eabdb258fecc2e7e948be",

    "historical_reproduction_gate": "PASS",

    "embedding_dimensions": DIMENSIONS,

    "development_folds": 3,

    "development_slots": 2573,

    "classifier_configurations": len(CONFIGS),

    "classifier_pipeline_fits": len(FIT_RECORDS),

    "binary_logistic_fits": total_fits,

    "threshold_evaluations": len(SCORE_RECORDS),

    "configuration_comparisons":
        len(CONFIGURATION_RECORDS),

    "selected_configurations":
        len(SELECTED_RECORDS),

    "registered_thresholds":
        len(THRESHOLD_RECORDS),

    "convergence_warnings": total_warnings,

    "regularization_candidates": C_VALUES,

    "threshold_grid": GRID,

    "matched_original_tuning_functions":
        sorted(FUNCTIONS),

    "original_tuning_source_sha256":
        sha256(original_source),

    "model_selection_scope": "DEVELOPMENT_ONLY",

    "model_training_performed": True,

    "encoder_parameters_updated": False,

    "new_embeddings_generated": False,

    "outer_test_predictions_generated": False,

    "heldout_outcomes_loaded": False,

    "reserved_calibration_accessed": False,

    "frozen_artifacts_modified": False,

    "validation_checks": len(CHECKS),

    "failed_validation_checks": 0,

    "execution_seconds":
        perf_counter() - STARTED,

    "verified_inputs": VERIFIED,

    "exported_artifacts": [
        artifact(path)
        for name, path in OUTPUTS.items()
        if name != "manifest"
    ]
}

with OUTPUTS["manifest"].open(
    "x",
    encoding="utf-8"
) as file:

    json.dump(
        manifest,
        file,
        indent=2,
        allow_nan=False
    )


# ============================================================
# COMPACT TERMINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("09F1 | FINAL DISTILBERT LOGISTIC TUNING SUMMARY")
print("=" * 72)

print(f"Classifier configurations      : {len(CONFIGS)}")
print(f"Classifier pipeline fits       : {len(FIT_RECORDS)}")
print(f"Binary logistic fits           : {total_fits}")
print(f"Threshold evaluations          : {len(SCORE_RECORDS)}")
print(f"Configuration comparisons      : {len(CONFIGURATION_RECORDS)}")
print(f"Selected configurations        : {len(SELECTED_RECORDS)}")
print(f"Registered thresholds          : {len(THRESHOLD_RECORDS)}")
print(f"Convergence warnings           : {total_warnings}")
print(f"Validation checks              : {len(CHECKS)}")
print("Failed validation checks       : 0")
print(f"Execution seconds              : {perf_counter() - STARTED:.2f}")

selected_df = pd.DataFrame(SELECTED_RECORDS)

final_df = selected_df.loc[
    selected_df["scope"].eq("final_refit_tuning")
]

print("\nFINAL-REFIT DEVELOPMENT CONFIGURATIONS")

print(
    final_df[
        [
            "outer_fold",
            "C",
            "weighting",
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
print("A05 configuration tuning       : COMPLETED")
print("Historical reproduction        : PASS")
print("Threshold strategies           : REGISTERED")
print("Model selection                : DEVELOPMENT ONLY")
print("Cross-fitted OOF predictions    : PENDING")
print("Final classifier refitting      : PENDING")
print("Encoder parameters updated     : NO")
print("Additional embeddings generated : NO")
print("Outer test outcomes accessed   : NO")
print("Research role                  : EXPLORATORY")
print("Frozen artifacts modified      : NO")

print("\nMANIFEST CHECKSUM")
print(sha256(OUTPUTS["manifest"]))

print("=" * 72)
print("09F1 | DISTILBERT LOGISTIC TUNING COMPLETED")
print("=" * 72)
