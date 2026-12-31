from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter
from collections import Counter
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

from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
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
# 09E1 | MINILM CALIBRATED SVM CONFIGURATION TUNING
# ============================================================

STARTED = perf_counter()

ROOT = Path(__file__).resolve().parents[3]

ADV = ROOT / "experiments/advanced_research"

S = ADV / "scripts"
V = ADV / "outputs/validated"
T = ADV / "outputs/tables"
E = ADV / "outputs/embeddings"

MODEL_ID = "A04"
REPRESENTATION = "MINILM"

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
CALIBRATION_RECORDS = []

EMBEDDINGS = {}
ALIGNMENTS = {}
LOOKUPS = {}

CURRENT_OUTER_FOLD = None

PREFIX = "09E1_minilm_svm"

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

    "calibration_target_profiles":
        T / f"{PREFIX}_calibration_target_profiles.csv",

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


def find_manifest(pattern, expected):

    matches = [

        path

        for path in V.glob(pattern)

        if sha256(path) == expected
    ]

    require(

        f"Unique manifest: {pattern}",

        len(matches) == 1
    )

    return verify(
        matches[0],
        expected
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

        pd.DataFrame(records).to_csv(
            file,
            index=False
        )


# ============================================================
# START
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("09E1 | MINILM CALIBRATED SVM CONFIGURATION TUNING")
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

    V / "09C1_minilm_development_embedding_manifest.json":

        "1a928d0e86ca232cb698f0ad2f241fbe5"
        "a10dbab59d2ebca9cda71d13aeb6729",

    V / "09C1_minilm_development_embedding_lock.json":

        "931437192f47f9a7d8cebdb2398192bce"
        "46825f371c0775a1c93e3651ca36cfe",

    V / "09D1_minilm_logistic_configuration_tuning_manifest.json":

        "679f7e2755a5bc0c4b7531de43797bcc"
        "ed4d7c0fe1ea74baabb2e82914ac6dfc",

    V / "09D2_A03_development_oof_manifest.json":

        "3156a4003ee15fa209fdac0639b95f770"
        "24185921553a63d254c32023e38c161",

    V / "08C1_svm_configuration_tuning_manifest.json":

        "7dde35abe6f6d9fcd4b905e0bad1964e"
        "a0524c10876bde3a101284bfef28585a",

    V / "08E_final_traditional_classifier_refitting_manifest.json":

        "9748d972343ead0c5ab47b3bbb6c73e19"
        "b8d20f549fb6655ec72ca61b9728ec0"
}

DOCUMENTS = {}

for path, digest in REGISTER.items():

    verify(path, digest)

    DOCUMENTS[path.name] = read_json(path)

svm_oof_manifest = find_manifest(

    "08C2_*manifest.json",

    "3809da9a16285a1454652ea1ef920e7e9"
    "fb8d27bcd5907aa8e23a935e15d8116"
)

DOCUMENTS[svm_oof_manifest.name] = (
    read_json(svm_oof_manifest)
)

INVENTORIES = list(
    DOCUMENTS.values()
)

contract = DOCUMENTS[
    "09B_contextual_empirical_training_contract.json"
]

a03_manifest = DOCUMENTS[
    "09D1_minilm_logistic_configuration_tuning_manifest.json"
]

embedding_policy = contract[
    "embedding_models"
]

THRESHOLD_POLICY = contract[
    "threshold_optimization"
]

require(

    "Frozen encoder protocol",

    embedding_policy["encoder_trainable"] is False
)

require(

    "Registered weighting strategies",

    embedding_policy["class_weight"]
    == [None, "balanced"]
)

calibration_policy = embedding_policy[
    "svm_calibration"
]

require(

    "Registered sigmoid calibration",

    calibration_policy["method"] == "sigmoid"
)

require(

    "Three internal calibration folds",

    calibration_policy["internal_group_folds"] == 3
)

require(

    "Training-partition-only calibration",

    calibration_policy["calibration_scope"]
    == "CURRENT_TRAINING_PARTITION_ONLY"
)

require(

    "Original calibration source",

    calibration_policy["calibration_source"]
    == "GROUP_ISOLATED_INTERNAL_OOF_MARGINS"
)

require(

    "Original calibration fallback",

    calibration_policy["invalid_calibration_fallback"]
    == "LAPLACE_SMOOTHED_TRAINING_PREVALENCE"
)

C_VALUES = [

    float(value)

    for value in embedding_policy[
        "regularization_C"
    ]
]

require(

    "Registered C candidates",

    C_VALUES == [
        0.01, 0.1, 1.0, 10.0, 100.0
    ]
)

GRID = a03_manifest[
    "threshold_grid"
]

require(

    "Identical A03 threshold grid",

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

require(

    "Ten approved classifier configurations",

    len(CONFIGS) == 10
)

print("\nContextual empirical protocol: VERIFIED")
print("MiniLM embedding lock: VERIFIED")
print("Original SVM calibration provenance: PASS")
print("A03 tuning and OOF artifacts: PRESERVED")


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
# VERIFIED FUNCTION RECOVERY
# ============================================================

logistic_source = verified_source(

    S / "08B1_logistic_configuration_tuning.py",

    INVENTORIES
)

svm_source = verified_source(

    S / "08C1_svm_configuration_tuning.py",

    INVENTORIES
)

TUNING_FUNCTIONS = {

    "config_key",

    "f1_metrics",

    "evaluate_threshold",

    "best_threshold",

    "select_configuration",

    "register_threshold_strategies",

    "tune_scope"
}

SVM_FUNCTIONS = {

    "svm_classifier",

    "sigmoid_calibrator",

    "fitted_margin",

    "fit_and_predict"
}


class ModelAdaptation(ast.NodeTransformer):

    def visit_Constant(self, node):

        if isinstance(node.value, str):

            value = node.value

            if value in ["A01", "A02"]:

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


def recover_functions(path, names):

    tree = ast.parse(

        path.read_text(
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

        and node.name in names
    ]

    require(

        f"Complete function recovery: {path.name}",

        {

            node.name

            for node in nodes

        } == names
    )

    module = ast.Module(

        body=nodes,

        type_ignores=[]
    )

    module = ModelAdaptation().visit(
        module
    )

    ast.fix_missing_locations(
        module
    )

    exec(

        compile(

            module,

            str(path),

            "exec"
        ),

        globals()
    )


recover_functions(

    logistic_source,

    TUNING_FUNCTIONS
)

recover_functions(

    svm_source,

    SVM_FUNCTIONS
)

print("Original SVM fitting functions: RECOVERED")
print("Matched threshold optimization: RECOVERED")


# ============================================================
# LOCKED MINILM EMBEDDINGS
# ============================================================

print("\nLoading locked MiniLM embeddings")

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

        f"Outer {fold}: embedding dimensions",

        matrix.shape == (
            EXPECTED[fold],
            384
        )
    )

    require(

        f"Outer {fold}: embedding type",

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

        f"Outer {fold}: matrix row order",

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
# DEVELOPMENT-ONLY FEATURE SELECTION
# ============================================================

def batch_embeddings(batch):

    fold = CURRENT_OUTER_FOLD

    metadata = batch.metadata.copy()

    for column in KEYS:

        metadata[column] = metadata[
            column
        ].astype(str)

    ids = metadata[
        "requirementID"
    ].tolist()

    require(

        "Unique batch requirements",

        len(ids) == len(set(ids))
    )

    lookup = LOOKUPS[fold]

    require(

        "Development embedding boundary",

        set(ids).issubset(lookup)
    )

    indices = [

        lookup[identifier]

        for identifier in ids
    ]

    aligned = ALIGNMENTS[fold].iloc[
        indices
    ]

    for column in KEYS:

        require(

            f"Embedding metadata alignment: {column}",

            metadata[column].tolist()

            == aligned[column].tolist()
        )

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

            "Requirement text integrity",

            text_hashes

            == aligned[
                "text_sha256"
            ].tolist()
        )

    return EMBEDDINGS[fold][indices]


# ============================================================
# GROUP-ISOLATED CALIBRATION REPRESENTATIONS
# ============================================================

def build_representations(fit, validation):

    fit.require_fit()

    for field in KEYS:

        require(

            f"External tuning {field} isolation",

            set(

                fit.metadata[field].astype(str)

            ).isdisjoint(

                validation.metadata[field].astype(str)
            )
        )

    x_fit = batch_embeddings(
        fit
    )

    x_validation = batch_embeddings(
        validation
    )

    require(

        "Feature training population aligned",

        len(x_fit) == fit.size
    )

    require(

        "Feature validation population aligned",

        len(x_validation) == validation.size
    )

    require(

        "Original taxonomy alignment",

        fit.targets.columns.tolist()

        == validation.targets.columns.tolist()

        and fit.targets.shape[1] == 49
    )

    require(

        "Binary classification targets",

        np.isin(

            fit.targets.to_numpy(dtype=int),

            [0, 1]

        ).all()
    )

    output = {

        REPRESENTATION: {

            "full": (
                x_fit,
                x_validation
            ),

            "internal_folds": []
        }
    }

    groups = fit.metadata[
        "leakage_group"
    ].to_numpy()

    # Preserve the original fallback condition.
    if len(np.unique(groups)) < 3:

        return output

    splitter = GroupKFold(
        n_splits=3
    )

    checks = np.zeros(

        fit.size,

        dtype=int
    )

    for train_index, validation_index in splitter.split(

        np.zeros((fit.size, 1)),

        groups=groups
    ):

        internal_train = fit.metadata.iloc[
            train_index
        ]

        internal_validation = fit.metadata.iloc[
            validation_index
        ]

        for field in KEYS:

            require(

                f"Internal calibration {field} isolation",

                set(

                    internal_train[field]

                ).isdisjoint(

                    internal_validation[field]
                )
            )

        require(

            "Internal calibration population complete",

            len(train_index)

            + len(validation_index)

            == fit.size
        )

        require(

            "Internal calibration row isolation",

            len(

                np.intersect1d(

                    train_index,

                    validation_index
                )

            ) == 0
        )

        checks[validation_index] += 1

        output[REPRESENTATION][
            "internal_folds"
        ].append({

            "train_index": train_index,

            "validation_index": validation_index,

            "matrices": (

                x_fit[train_index],

                x_fit[validation_index]
            )
        })

    require(

        "Every training record receives one internal OOF margin",

        np.all(checks == 1)
    )

    require(

        "Three complete internal calibration folds",

        len(

            output[REPRESENTATION][
                "internal_folds"
            ]

        ) == 3
    )

    return output


# ============================================================
# MATCHED A04 DEVELOPMENT TUNING
# ============================================================

print("\nStarting calibrated MiniLM SVM tuning")
print(f"Configuration candidates: {len(CONFIGS)}")
print(f"Threshold candidates: {len(GRID)}")

for outer_fold in FOLDS:

    CURRENT_OUTER_FOLD = outer_fold

    loader = GuardedDevelopmentLoader(
        outer_fold
    )

    for crossfit_fold in [
        1, 2, 3, None
    ]:

        started = perf_counter()

        # Reuse the original tuning implementation.
        # Only suppress intermediate terminal logs.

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

    "Expected pipeline fits",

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

    "Expected registered thresholds",

    len(THRESHOLD_RECORDS) == 2352
)

require(

    "Expected calibration target profiles",

    len(CALIBRATION_RECORDS) == 17640
)

for records in [

    FIT_RECORDS,

    SCORE_RECORDS,

    CONFIGURATION_RECORDS,

    SELECTED_RECORDS,

    THRESHOLD_RECORDS,

    CALIBRATION_RECORDS
]:

    require(

        "A04 model identity",

        all(

            record.get("model_id") == MODEL_ID

            for record in records
        )
    )

fit_df = pd.DataFrame(
    FIT_RECORDS
)

calibration_df = pd.DataFrame(
    CALIBRATION_RECORDS
)

status_counts = {

    str(key): int(value)

    for key, value in calibration_df[
        "calibration_status"
    ].value_counts().items()
}

internal_fits = int(

    fit_df["internal_svm_fits"].sum()
)

full_fits = int(

    fit_df["full_svm_fits"].sum()
)

sigmoid_fits = int(

    fit_df["sigmoid_calibrator_fits"].sum()
)

fallback_targets = int(

    fit_df["calibration_fallback_targets"].sum()
)

constant_targets = int(

    fit_df["constant_targets"].sum()
)

convergence_warnings = int(

    fit_df["convergence_warnings"].sum()
)

require(

    "Internal SVM fit reconciliation",

    internal_fits == 3 * full_fits
)

require(

    "Calibrator fit reconciliation",

    full_fits == sigmoid_fits
)

require(

    "Calibrated target reconciliation",

    status_counts.get(
        "CALIBRATED",
        0
    ) == sigmoid_fits
)

require(

    "Fallback target reconciliation",

    status_counts.get(
        "CALIBRATION_FALLBACK",
        0
    ) == fallback_targets
)

require(

    "Constant target reconciliation",

    status_counts.get(
        "ORIGINAL_CONSTANT_TARGET",
        0
    ) == constant_targets
)

require(

    "Complete target accounting",

    sigmoid_fits

    + fallback_targets

    + constant_targets

    == 17640
)

require(

    "All validation checks passed",

    all(

        record["passed"]

        for record in CHECKS
    )
)


# ============================================================
# SAVE RESULT TABLES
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
        THRESHOLD_RECORDS,

    "calibration_target_profiles":
        CALIBRATION_RECORDS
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

    "script": "09E1",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "analysis_role": "EXPLORATORY",

    "model_id": MODEL_ID,

    "classifier": "MINILM_CALIBRATED_LINEAR_SVM",

    "representation": REPRESENTATION,

    "checkpoint_revision":
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",

    "embedding_dimensions": 384,

    "development_folds": 3,

    "development_slots": 2573,

    "classifier_configurations": len(CONFIGS),

    "classifier_pipeline_fits": len(FIT_RECORDS),

    "internal_svm_fits": internal_fits,

    "full_svm_fits": full_fits,

    "sigmoid_calibrator_fits": sigmoid_fits,

    "calibration_fallback_targets": fallback_targets,

    "constant_targets": constant_targets,

    "calibration_target_profiles":
        len(CALIBRATION_RECORDS),

    "calibration_status_distribution":
        status_counts,

    "threshold_evaluations": len(SCORE_RECORDS),

    "configuration_comparisons":
        len(CONFIGURATION_RECORDS),

    "selected_configurations":
        len(SELECTED_RECORDS),

    "registered_thresholds":
        len(THRESHOLD_RECORDS),

    "convergence_warnings": convergence_warnings,

    "regularization_candidates": C_VALUES,

    "threshold_grid": GRID,

    "internal_group_isolated_calibration": True,

    "internal_calibration_folds": 3,

    "calibration_method": "sigmoid",

    "calibration_scope":
        "CURRENT_TRAINING_PARTITION_ONLY",

    "original_svm_source_sha256":
        sha256(svm_source),

    "original_tuning_source_sha256":
        sha256(logistic_source),

    "matched_original_svm_functions":
        sorted(SVM_FUNCTIONS),

    "matched_original_tuning_functions":
        sorted(TUNING_FUNCTIONS),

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
# FINAL COMPACT SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("09E1 | FINAL MINILM CALIBRATED SVM TUNING SUMMARY")
print("=" * 72)

print(f"Classifier configurations      : {len(CONFIGS)}")
print(f"Classifier pipeline fits       : {len(FIT_RECORDS)}")
print(f"Internal SVM fits              : {internal_fits}")
print(f"Full-partition SVM fits        : {full_fits}")
print(f"Sigmoid calibrator fits         : {sigmoid_fits}")
print(f"Calibration fallback targets   : {fallback_targets}")
print(f"Constant targets               : {constant_targets}")
print(f"Calibration target profiles    : {len(CALIBRATION_RECORDS)}")
print(f"Threshold evaluations          : {len(SCORE_RECORDS)}")
print(f"Configuration comparisons      : {len(CONFIGURATION_RECORDS)}")
print(f"Selected configurations        : {len(SELECTED_RECORDS)}")
print(f"Registered thresholds          : {len(THRESHOLD_RECORDS)}")
print(f"Convergence warnings           : {convergence_warnings}")
print(f"Validation checks              : {len(CHECKS)}")
print("Failed validation checks       : 0")
print(f"Execution seconds              : {perf_counter() - STARTED:.2f}")

print("\nCALIBRATION STATUS DISTRIBUTION")

print(

    calibration_df[

        "calibration_status"

    ].value_counts().to_string()
)

selected_df = pd.DataFrame(
    SELECTED_RECORDS
)

final_df = selected_df.loc[

    selected_df["scope"].eq(
        "final_refit_tuning"
    )
]

print("\nFINAL-REFIT DEVELOPMENT CONFIGURATIONS")

print(

    final_df[[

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
print("A04 configuration tuning       : COMPLETED")
print("Group-isolated calibration     : COMPLETED")
print("Threshold strategies            : REGISTERED")
print("Model selection                 : DEVELOPMENT ONLY")
print("Cross-fitted OOF predictions    : PENDING")
print("Final classifier refitting       : PENDING")
print("Encoder parameters updated      : NO")
print("Outer test outcomes accessed    : NO")
print("Research role                   : EXPLORATORY")
print("Frozen artifacts modified       : NO")

print("\nMANIFEST CHECKSUM")
print(sha256(OUTPUTS["manifest"]))

print("=" * 72)
print("09E1 | MINILM CALIBRATED SVM TUNING COMPLETED")
print("=" * 72)
