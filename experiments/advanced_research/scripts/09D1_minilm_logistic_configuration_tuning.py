from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

import ast
import gc
import hashlib
import importlib.util
import io
import json
import sys
import warnings

from contextlib import redirect_stdout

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
# 09D1 | MINILM LOGISTIC CONFIGURATION TUNING
# ============================================================

STARTED = perf_counter()

ROOT = Path(__file__).resolve().parents[3]

ADV = ROOT / "experiments/advanced_research"

S = ADV / "scripts"
V = ADV / "outputs/validated"
T = ADV / "outputs/tables"
E = ADV / "outputs/embeddings"

MODEL_ID = "A03"

FOLDS = (1, 2, 3)

TOL = 1e-12

KEYS = [
    "requirementID",
    "projectID",
    "leakage_group"
]

EXPECTED_RECORDS = {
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
ROW_LOOKUPS = {}

CURRENT_OUTER_FOLD = None


# ============================================================
# OUTPUT REGISTER
# ============================================================

OUTPUTS = {

    "fit_diagnostics":
        T / "09D1_minilm_logistic_fit_diagnostics.csv",

    "threshold_evaluations":
        T / "09D1_minilm_logistic_threshold_evaluations.csv",

    "configuration_results":
        T / "09D1_minilm_logistic_configuration_results.csv",

    "selected_configurations":
        T / "09D1_minilm_logistic_selected_configurations.csv",

    "selected_thresholds":
        T / "09D1_minilm_logistic_selected_thresholds.csv",

    "manifest":
        V / "09D1_minilm_logistic_configuration_tuning_manifest.json"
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


def is_digest(value):

    return (
        isinstance(value, str)
        and len(value) == 64
        and all(
            character in "0123456789abcdef"
            for character in value.lower()
        )
    )


def recover_inventory(document):

    records = []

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

                records.append(
                    (path, digest)
                )

            for key, item in value.items():

                if is_digest(item):

                    records.append(
                        (key, item)
                    )

                walk(item)

        elif isinstance(value, list):

            for item in value:

                walk(item)

    walk(document)

    return records


def verified_source(path, documents):

    path = Path(path).resolve()

    hashes = set()

    for document in documents:

        for name, digest in recover_inventory(
            document
        ):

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


def import_verified_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    require(
        f"Import specification: {name}",
        spec is not None
        and spec.loader is not None
    )

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module


def save_csv(path, records):

    with Path(path).open(
        "x",
        encoding="utf-8"
    ) as file:

        pd.DataFrame(
            records
        ).to_csv(
            file,
            index=False
        )


# ============================================================
# START
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("09D1 | MINILM LOGISTIC CONFIGURATION TUNING")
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

    V / "09B_contextual_empirical_protocol_manifest.json":

        "4081187d7da8ce2524155e367dcc36eaf"
        "91074a48184fcc2faffa96110d85019",

    V / "09C1_minilm_development_embedding_manifest.json":

        "1a928d0e86ca232cb698f0ad2f241fbe5"
        "a10dbab59d2ebca9cda71d13aeb6729",

    V / "09C1_minilm_development_embedding_lock.json":

        "931437192f47f9a7d8cebdb2398192bce"
        "46825f371c0775a1c93e3651ca36cfe",

    V / "09C3_distilbert_development_embedding_manifest.json":

        "1aae38786b5ec4fb5732a1ded6fb4f052"
        "151555d407676ab413fdeb7cfcaba74",

    V / "08B1_logistic_configuration_tuning_manifest.json":

        "e96d4825be5be4e305d8f0d2c94b44df"
        "c36f4a386cfb4760ac6988d4cada52a7",

    V / "08C1_svm_configuration_tuning_manifest.json":

        "7dde35abe6f6d9fcd4b905e0bad1964e"
        "a0524c10876bde3a101284bfef28585a",

    V / "08E_final_traditional_classifier_refitting_manifest.json":

        "9748d972343ead0c5ab47b3bbb6c73e19"
        "b8d20f549fb6655ec72ca61b9728ec0"
}

DOCUMENTS = {}

for path, expected in REGISTER.items():

    verify(
        path,
        expected
    )

    DOCUMENTS[path.name] = read_json(
        path
    )

INVENTORIES = list(
    DOCUMENTS.values()
)

contract = DOCUMENTS[
    "09B_contextual_empirical_training_contract.json"
]

embedding_policy = contract[
    "embedding_models"
]

THRESHOLD_POLICY = contract[
    "threshold_optimization"
]

require(
    "Frozen encoder policy",
    embedding_policy["encoder_trainable"] is False
)

C_VALUES = [
    float(value)
    for value in embedding_policy[
        "regularization_C"
    ]
]

require(
    "Registered regularization candidates",
    C_VALUES == [
        0.01, 0.1, 1.0, 10.0, 100.0
    ]
)

require(
    "Registered weighting policies",
    embedding_policy["class_weight"]
    == [None, "balanced"]
)

GRID = [

    0.01, 0.02, 0.03, 0.04, 0.05,

    0.075, 0.10, 0.15, 0.20, 0.25,

    0.30, 0.35, 0.40, 0.45, 0.50,

    0.55, 0.60, 0.65, 0.70, 0.75,

    0.80, 0.85, 0.90, 0.95, 0.975,

    0.99
]


def contains_grid(value):

    if isinstance(value, list):

        if value == GRID:
            return True

        return any(
            contains_grid(item)
            for item in value
        )

    if isinstance(value, dict):

        return any(
            contains_grid(item)
            for item in value.values()
        )

    return False


require(
    "Threshold grid matches approved protocol",
    contains_grid(THRESHOLD_POLICY)
)

CONFIGS = [

    {
        "C": C,

        "weighting": weighting,

        "representation": "MINILM"
    }

    for C in C_VALUES

    for weighting in [
        "UNWEIGHTED",
        "BALANCED"
    ]
]

require(
    "Ten classifier configurations",
    len(CONFIGS) == 10
)

print("\nApproved contextual protocol: VERIFIED")
print("MiniLM embedding lock: VERIFIED")
print("Traditional tuning provenance: VERIFIED")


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
    str(preprocessing_path.parent)
)

sys.path.insert(
    0,
    str(S)
)

loader_module = import_verified_module(
    "dshc_advanced_guarded_loader",
    loader_path
)

preprocessing = import_verified_module(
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

original_script = verified_source(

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
    original_script.read_text(
        encoding="utf-8"
    )
)

nodes = [

    node

    for node in tree.body

    if isinstance(
        node,
        ast.FunctionDef
    )

    and node.name in FUNCTIONS
]

require(
    "Complete original tuning function recovery",

    {
        node.name
        for node in nodes
    } == FUNCTIONS
)


class ContextualAdaptation(ast.NodeTransformer):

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

module = ContextualAdaptation().visit(
    module
)

ast.fix_missing_locations(
    module
)

exec(

    compile(
        module,
        str(original_script),
        "exec"
    ),

    globals()
)

print("Matched tuning and threshold functions: RECOVERED")


# ============================================================
# LOCKED MINILM REPRESENTATIONS
# ============================================================

print("\nLoading locked MiniLM representations")

for fold in FOLDS:

    suffix = f"{fold:02d}"

    array_path = verified_source(

        E / "MINILM" /
        f"09C1_minilm_outer_{suffix}_development_embeddings.npy",

        INVENTORIES
    )

    alignment_path = verified_source(

        E / "MINILM" /
        f"09C1_minilm_outer_{suffix}_development_alignment.csv",

        INVENTORIES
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

        f"Outer {fold}: expected embedding shape",

        matrix.shape == (
            EXPECTED_RECORDS[fold],
            384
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

        f"Outer {fold}: unique requirement IDs",

        alignment["requirementID"].is_unique
    )

    require(

        f"Outer {fold}: development-only alignment",

        alignment["partition_role"].eq(
            "development"
        ).all()
    )

    require(

        f"Outer {fold}: exact row ordering",

        np.array_equal(

            alignment[
                "embedding_row_index"
            ].astype(int).to_numpy(),

            np.arange(len(matrix))
        )
    )

    require(

        f"Outer {fold}: L2 normalization",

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

    ROW_LOOKUPS[fold] = {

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
# DEVELOPMENT EMBEDDING SELECTION
# ============================================================

def batch_embeddings(batch):

    fold = CURRENT_OUTER_FOLD

    metadata = batch.metadata.copy()

    for column in KEYS:

        metadata[column] = metadata[
            column
        ].astype(str)

    identifiers = metadata[
        "requirementID"
    ].tolist()

    require(

        "Unique batch requirements",

        len(identifiers)
        == len(set(identifiers))
    )

    lookup = ROW_LOOKUPS[fold]

    require(

        "Batch restricted to locked development embeddings",

        set(identifiers).issubset(
            lookup
        )
    )

    indices = [

        lookup[identifier]

        for identifier in identifiers
    ]

    selected_metadata = ALIGNMENTS[
        fold
    ].iloc[indices]

    for column in KEYS:

        require(

            f"Embedding batch alignment: {column}",

            metadata[column].tolist()

            == selected_metadata[
                column
            ].tolist()
        )

    # Verify the actual requirement text when available.

    texts = getattr(
        batch,
        "text",
        None
    )

    if texts is not None:

        text_hashes = [

            hashlib.sha256(
                str(text).encode("utf-8")
            ).hexdigest()

            for text in texts
        ]

        require(

            "Embedding batch text integrity",

            text_hashes

            == selected_metadata[
                "text_sha256"
            ].tolist()
        )

    return EMBEDDINGS[
        fold
    ][indices]


def build_representations(fit, validation):

    for column in KEYS:

        require(

            f"Training-validation isolation: {column}",

            set(
                fit.metadata[column].astype(str)
            ).isdisjoint(

                validation.metadata[
                    column
                ].astype(str)
            )
        )

    x_fit = batch_embeddings(
        fit
    )

    x_validation = batch_embeddings(
        validation
    )

    return {
        "MINILM": (
            x_fit,
            x_validation
        )
    }


# ============================================================
# ONE-VS-REST LOGISTIC CLASSIFICATION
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

    y = fit.targets.to_numpy(
        dtype=int
    )

    profile = training_target_profile(
        fit
    )

    require(

        "Original 49-target dimensions",

        y.shape[1] == 49
    )

    require(

        "Binary training targets",

        np.isin(
            y,
            [0, 1]
        ).all()
    )

    require(

        "Training-validation target alignment",

        fit.targets.columns.tolist()

        == validation.targets.columns.tolist()
    )

    trainable = profile[
        "trainable"
    ].to_numpy(
        dtype=bool
    )

    x_fit, x_validation = matrices[
        config["representation"]
    ]

    require(

        "Feature-target training alignment",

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

    warning_count = 0

    fit_count = 0

    for output_index, target_index in enumerate(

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

                warning.category,

                ConvergenceWarning
            )

            for warning in observed
        )

        require(

            "Binary classifier class orientation",

            np.array_equal(

                classifier.classes_,

                np.array([0, 1])
            )
        )

        probabilities[:, output_index] = (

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

        "Finite output probabilities",

        np.isfinite(output).all()
    )

    require(

        "Valid probability range",

        (
            (output >= 0)
            & (output <= 1)
        ).all()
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

        "trainable_targets": int(
            trainable.sum()
        ),

        "constant_targets": int(
            (~trainable).sum()
        ),

        "binary_classifier_fits": fit_count,

        "convergence_warnings": warning_count
    })

    return output


# ============================================================
# MATCHED DEVELOPMENT TUNING
# ============================================================

print("\nStarting MiniLM logistic development tuning")

print(
    "Configuration candidates:",
    len(CONFIGS)
)

print(
    "Threshold candidates:",
    len(GRID)
)

for outer_fold in FOLDS:

    CURRENT_OUTER_FOLD = outer_fold

    loader = GuardedDevelopmentLoader(
        outer_fold
    )

    for crossfit_fold in [
        1, 2, 3, None
    ]:

        started = perf_counter()

        # Suppress detailed intermediate logs.
        # Validation errors still propagate normally.

        with redirect_stdout(
            io.StringIO()
        ):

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

    "Expected global threshold evaluations",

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

        "A03 model identity preserved",

        all(

            record.get("model_id") == MODEL_ID

            for record in records
        )
    )

require(

    "Zero failed validation checks",

    all(

        item["passed"]

        for item in CHECKS
    )
)

total_binary_fits = sum(

    record["binary_classifier_fits"]

    for record in FIT_RECORDS
)

total_warnings = sum(

    record["convergence_warnings"]

    for record in FIT_RECORDS
)


# ============================================================
# SAVE RESULT TABLES
# ============================================================

save_csv(
    OUTPUTS["fit_diagnostics"],
    FIT_RECORDS
)

save_csv(
    OUTPUTS["threshold_evaluations"],
    SCORE_RECORDS
)

save_csv(
    OUTPUTS["configuration_results"],
    CONFIGURATION_RECORDS
)

save_csv(
    OUTPUTS["selected_configurations"],
    SELECTED_RECORDS
)

save_csv(
    OUTPUTS["selected_thresholds"],
    THRESHOLD_RECORDS
)


# ============================================================
# FINAL MANIFEST
# ============================================================

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "script": "09D1",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "analysis_role": "EXPLORATORY",

    "model_id": MODEL_ID,

    "classifier": "MINILM_LOGISTIC_REGRESSION",

    "checkpoint_revision":
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",

    "embedding_dimensions": 384,

    "development_folds": 3,

    "development_slots": 2573,

    "classifier_configurations": len(CONFIGS),

    "classifier_pipeline_fits": len(
        FIT_RECORDS
    ),

    "binary_logistic_fits": total_binary_fits,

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

    "convergence_warnings": total_warnings,

    "regularization_candidates": C_VALUES,

    "threshold_grid": GRID,

    "matched_original_tuning_functions":
        sorted(FUNCTIONS),

    "original_tuning_source_sha256":
        sha256(original_script),

    "model_selection_scope": "DEVELOPMENT_ONLY",

    "encoder_parameters_updated": False,

    "new_embeddings_generated": False,

    "model_training_performed": True,

    "outer_test_predictions_generated": False,

    "heldout_outcomes_loaded": False,

    "reserved_calibration_accessed": False,

    "frozen_artifacts_modified": False,

    "validation_checks": len(CHECKS),

    "failed_validation_checks": sum(

        not item["passed"]

        for item in CHECKS
    ),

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
# FINAL COMPACT SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("09D1 | FINAL MINILM LOGISTIC TUNING SUMMARY")
print("=" * 72)

print("Classifier configurations      : 10")
print(f"Classifier pipeline fits       : {len(FIT_RECORDS)}")
print(f"Binary logistic fits           : {total_binary_fits}")
print(f"Threshold evaluations          : {len(SCORE_RECORDS)}")
print(f"Configuration comparisons      : {len(CONFIGURATION_RECORDS)}")
print(f"Selected configurations        : {len(SELECTED_RECORDS)}")
print(f"Registered thresholds          : {len(THRESHOLD_RECORDS)}")
print(f"Convergence warnings           : {total_warnings}")
print(f"Validation checks              : {len(CHECKS)}")
print("Failed validation checks       : 0")
print(f"Execution seconds              : {perf_counter() - STARTED:.2f}")

selected = pd.DataFrame(
    SELECTED_RECORDS
)

final = selected.loc[

    selected["scope"].eq(
        "final_refit_tuning"
    )
]

print("\nFINAL-REFIT DEVELOPMENT CONFIGURATIONS")

print(

    final[[

        "outer_fold",

        "C",

        "weighting",

        "selected_global_threshold",

        "mean_child_micro_f1",

        "mean_child_macro_f1",

        "threshold_tuning_gain"

    ]].to_string(

        index=False,

        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nRESEARCH STATUS")
print("A03 configuration tuning      : COMPLETED")
print("Threshold strategies          : REGISTERED")
print("Model selection               : DEVELOPMENT ONLY")
print("Cross-fitted OOF predictions  : PENDING")
print("Final classifier refitting    : PENDING")
print("Encoder parameters updated    : NO")
print("Outer test outcomes accessed  : NO")
print("Research role                 : EXPLORATORY")
print("Frozen artifacts modified     : NO")

print("\nMANIFEST CHECKSUM")
print(sha256(OUTPUTS["manifest"]))

print("=" * 72)
print("09D1 | MINILM LOGISTIC TUNING COMPLETED")
print("=" * 72)
