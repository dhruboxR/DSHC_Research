from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

import ast
import gc
import hashlib
import importlib.util
import json
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.exceptions import ConvergenceWarning


# ============================================================
# DSHC RESEARCH
# PHASE 13 | ADVANCED DSHC RESEARCH
# 09E2 | MINILM CALIBRATED SVM CROSS-FITTED PREDICTIONS
# ============================================================

STARTED = perf_counter()

ROOT = Path(__file__).resolve().parents[3]
ADV = ROOT / "experiments/advanced_research"

S = ADV / "scripts"
V = ADV / "outputs/validated"
T = ADV / "outputs/tables"
P = ADV / "outputs/predictions"
E = ADV / "outputs/embeddings"
M = ADV / "models/classification/A04"

MODEL_ID = "A04"

FOLDS = (1, 2, 3)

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

VARIANTS = {
    "A04_F05": "FIXED_0_5",
    "A04_GT": "GLOBAL_TUNED",
    "A04_LT": "LEVEL_SPECIFIC_TUNED",
    "A04_PL": "REGULARIZED_PER_LABEL"
}

CHECKS = []
VERIFIED = {}

PROFILES = []
METRICS = []
calibration_rows = []

MODEL_ARTIFACTS = []
PREDICTION_ARTIFACTS = []

LOCK = V / "09E2_A04_development_oof_lock.json"
MANIFEST = V / "09E2_A04_development_oof_manifest.json"

PROFILE_TABLE = T / "09E2_A04_crossfit_profiles.csv"
METRIC_TABLE = T / "09E2_A04_development_oof_metrics.csv"

CALIBRATION_TABLE = (
    T / "09E2_A04_calibration_target_profiles.csv"
)

CURRENT_MATRIX = None
CURRENT_ALIGNMENT = None
CURRENT_LOOKUP = None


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


def save_json(path, document):

    with Path(path).open(
        "x",
        encoding="utf-8"
    ) as file:

        json.dump(
            document,
            file,
            indent=2,
            allow_nan=False
        )


def save_csv(path, frame):

    with Path(path).open(
        "x",
        encoding="utf-8"
    ) as file:

        frame.to_csv(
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
                records.append((path, digest))

            for key, item in value.items():

                if is_digest(item):
                    records.append((key, item))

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
        f"Import specification: {name}",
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
print("09E2 | MINILM CALIBRATED SVM CROSS-FITTED PREDICTIONS")
print("=" * 72)

destinations = [
    LOCK,
    MANIFEST,
    PROFILE_TABLE,
    METRIC_TABLE,
    CALIBRATION_TABLE
]

for fold in FOLDS:

    destinations.append(
        P / (
            f"09E2_A04_outer_{fold:02d}"
            "_development_oof_predictions.csv"
        )
    )

    for crossfit in FOLDS:

        destinations.append(
            M / (
                f"09E2_A04_outer_{fold:02d}"
                f"_crossfit_{crossfit:02d}.joblib"
            )
        )

for path in destinations:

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

    V / "09D2_A03_development_oof_manifest.json":

        "3156a4003ee15fa209fdac0639b95f770"
        "24185921553a63d254c32023e38c161",

    V / "09E1_minilm_svm_configuration_tuning_manifest.json":

        "9e6ee1dce6d9e44806bcf9a2a6881d24"
        "642a050712f57960b4ed4e2ae837c258",

    V / "08E_final_traditional_classifier_refitting_manifest.json":

        "9748d972343ead0c5ab47b3bbb6c73e19"
        "b8d20f549fb6655ec72ca61b9728ec0"
}

DOCUMENTS = {}

for path, digest in REGISTER.items():

    verify(path, digest)

    DOCUMENTS[path.name] = read_json(path)

original_svm_manifest = find_manifest(
    "08C2_*manifest.json",
    "3809da9a16285a1454652ea1ef920e7e9"
    "fb8d27bcd5907aa8e23a935e15d8116"
)

DOCUMENTS[original_svm_manifest.name] = (
    read_json(original_svm_manifest)
)

INVENTORIES = list(DOCUMENTS.values())

selected_path = verified_source(
    T / "09E1_minilm_svm_selected_configurations.csv",
    INVENTORIES
)

threshold_path = verified_source(
    T / "09E1_minilm_svm_selected_thresholds.csv",
    INVENTORIES
)

diagnostics_path = verified_source(
    T / "09E1_minilm_svm_fit_diagnostics.csv",
    INVENTORIES
)

selected = pd.read_csv(selected_path)

threshold_register = pd.read_csv(threshold_path)

diagnostics = pd.read_csv(diagnostics_path)

require(
    "Twelve registered configurations",
    len(selected) == 12
)

require(
    "Registered threshold count",
    len(threshold_register) == 2352
)

require(
    "A04 configuration identity",
    selected["model_id"].eq(MODEL_ID).all()
)

require(
    "A04 threshold identity",
    threshold_register["model_id"].eq(MODEL_ID).all()
)

require(
    "MiniLM representation identity",
    selected["representation"].eq("MINILM").all()
)

merge_keys = [
    "scope",
    "outer_fold",
    "crossfit_fold",
    "C",
    "weighting",
    "representation"
]

selected_diagnostics = diagnostics.merge(
    selected[merge_keys],
    on=merge_keys,
    how="inner"
)

require(
    "Selected configuration diagnostics",
    len(selected_diagnostics) == 36
)

require(
    "Selected configuration warnings absent",
    selected_diagnostics[
        "convergence_warnings"
    ].sum() == 0
)

print("\nInherited A04 tuning provenance: PASS")
print("MiniLM embedding lock: VERIFIED")
print("Selected SVM configurations: VERIFIED")
print("Selected threshold strategies: VERIFIED")
print("Selected convergence audit: PASS")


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

print("Guarded development loader: VERIFIED")
print("Original target utilities: VERIFIED")


# ============================================================
# RECOVER VERIFIED OOF FUNCTIONS
# ============================================================

logistic_source = verified_source(
    S / "08B2_logistic_crossfitted_predictions.py",
    INVENTORIES
)

svm_source = verified_source(
    S / "08C2_svm_crossfitted_predictions.py",
    INVENTORIES
)

OOF_FUNCTIONS = {
    "get_configuration",
    "get_thresholds",
    "prediction_frames",
    "classification_metrics",
    "evaluate"
}

SVM_FUNCTIONS = {
    "svm_model",
    "sigmoid_model",
    "fit_model",
    "margin",
    "train_and_predict"
}


class ModelAdaptation(ast.NodeTransformer):

    def visit_Constant(self, node):

        if (
            isinstance(node.value, str)
            and node.value == "A02"
        ):

            return ast.copy_location(
                ast.Constant(value=MODEL_ID),
                node
            )

        return node


def recover_functions(path, names):

    tree = ast.parse(
        path.read_text(encoding="utf-8")
    )

    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in names
    ]

    require(
        f"Complete function recovery: {path.name}",
        {node.name for node in nodes} == names
    )

    module = ast.Module(
        body=nodes,
        type_ignores=[]
    )

    module = ModelAdaptation().visit(module)

    ast.fix_missing_locations(module)

    exec(
        compile(module, str(path), "exec"),
        globals()
    )


recover_functions(
    logistic_source,
    OOF_FUNCTIONS
)

recover_functions(
    svm_source,
    SVM_FUNCTIONS
)

print("Original SVM calibration functions: RECOVERED")
print("Matched OOF evaluation functions: RECOVERED")


# ============================================================
# LOCKED MINILM REPRESENTATIONS
# ============================================================

def load_embeddings(fold):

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
        "Embedding dimensions",
        matrix.shape == (EXPECTED[fold], 384)
    )

    require(
        "Float32 embedding matrix",
        matrix.dtype == np.float32
    )

    require(
        "Finite embeddings",
        np.isfinite(matrix).all()
    )

    require(
        "Embedding alignment size",
        len(alignment) == len(matrix)
    )

    require(
        "Unique requirement identities",
        alignment["requirementID"].is_unique
    )

    require(
        "Development-only embedding role",
        alignment["partition_role"].eq(
            "development"
        ).all()
    )

    require(
        "Correct embedding row ordering",
        np.array_equal(
            alignment[
                "embedding_row_index"
            ].astype(int).to_numpy(),
            np.arange(len(matrix))
        )
    )

    require(
        "L2-normalized embeddings",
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

    return matrix, alignment


def recover_features(metadata):

    metadata = metadata.copy()

    for column in KEYS:
        metadata[column] = metadata[column].astype(str)

    ids = metadata["requirementID"].tolist()

    require(
        "Unique partition requirement IDs",
        len(ids) == len(set(ids))
    )

    require(
        "Development-only feature boundary",
        set(ids).issubset(CURRENT_LOOKUP)
    )

    indices = [
        CURRENT_LOOKUP[identifier]
        for identifier in ids
    ]

    aligned = CURRENT_ALIGNMENT.iloc[indices]

    for column in KEYS:

        require(
            f"Embedding metadata alignment: {column}",
            metadata[column].tolist()
            == aligned[column].tolist()
        )

    return CURRENT_MATRIX[indices]


# ============================================================
# CONTEXTUAL ADAPTERS FOR ORIGINAL SVM FUNCTIONS
# ============================================================

def check_isolation(first, second):

    for column in KEYS:

        require(
            f"Partition isolation: {column}",
            set(
                first[column].astype(str)
            ).isdisjoint(
                second[column].astype(str)
            )
        )


def extract_text(batch):

    # The historical function expects a sequence.
    # Here that sequence contains frozen embedding rows.

    features = recover_features(batch.metadata)

    ids = batch.metadata[
        "requirementID"
    ].astype(str).tolist()

    indices = [
        CURRENT_LOOKUP[identifier]
        for identifier in ids
    ]

    expected_hashes = CURRENT_ALIGNMENT.iloc[
        indices
    ]["text_sha256"].tolist()

    actual_hashes = [
        hashlib.sha256(
            str(text).encode("utf-8")
        ).hexdigest()
        for text in batch.text
    ]

    require(
        "Training text and embedding integrity",
        expected_hashes == actual_hashes
    )

    return features


def check_features(features):

    matrix = np.asarray(
        features,
        dtype=np.float32
    )

    require(
        "MiniLM feature matrix dimensions",
        matrix.ndim == 2
        and matrix.shape[1] == 384
    )

    require(
        "Finite contextual features",
        np.isfinite(matrix).all()
    )

    return matrix


def fit_full_representation(
    training_text,
    validation_text,
    representation
):

    require(
        "Approved contextual representation",
        representation == "MINILM"
    )

    x_train = check_features(training_text)

    x_validation = check_features(validation_text)

    # No vectorizer is required for frozen embeddings.
    return x_train, x_validation, None, None


def build_pair(training_text, validation_text):

    return {
        "MINILM": (
            check_features(training_text),
            check_features(validation_text)
        )
    }


# ============================================================
# CROSS-FITTED CLASSIFIER TRAINING
# ============================================================

M.mkdir(
    parents=True,
    exist_ok=True
)

ALL_TARGETS = None

print("\nStarting calibrated MiniLM cross-fitted training")

for outer_fold in FOLDS:

    loader = GuardedDevelopmentLoader(outer_fold)

    CURRENT_MATRIX, CURRENT_ALIGNMENT = (
        load_embeddings(outer_fold)
    )

    CURRENT_LOOKUP = {
        requirement: index
        for index, requirement in enumerate(
            CURRENT_ALIGNMENT["requirementID"]
        )
    }

    frames = []
    seen_holdouts = set()

    for crossfit_fold in FOLDS:

        started = perf_counter()

        fit = loader.load(
            stage="crossfit",
            role="crossfit_fit",
            crossfit_fold=crossfit_fold
        )

        # Obtain holdout metadata without loading
        # the holdout targets for prediction generation.

        holdout = loader.partition(
            stage="crossfit",
            role="crossfit_holdout",
            crossfit_fold=crossfit_fold
        )[KEYS].copy()

        for column in KEYS:
            holdout[column] = holdout[column].astype(str)

        check_isolation(
            fit.metadata,
            holdout
        )

        holdout_ids = set(
            holdout["requirementID"]
        )

        require(
            "Disjoint outer crossfit holdouts",
            seen_holdouts.isdisjoint(holdout_ids)
        )

        seen_holdouts.update(holdout_ids)

        require(
            "Complete crossfit development population",
            fit.size + len(holdout)
            == EXPECTED[outer_fold]
        )

        holdout_features = recover_features(holdout)

        targets = fit.targets.columns.tolist()

        require(
            "Original taxonomy dimensions",
            len(targets) == 49
        )

        if ALL_TARGETS is None:
            ALL_TARGETS = targets

        require(
            "Identical target taxonomy",
            targets == ALL_TARGETS
        )

        config = get_configuration(
            outer_fold,
            crossfit_fold
        )

        require(
            "Registered MiniLM configuration",
            config["representation"] == "MINILM"
        )

        probabilities, profile, bundle, counts = (
            train_and_predict(
                fit,
                holdout,
                holdout_features,
                config,
                outer_fold,
                crossfit_fold
            )
        )

        thresholds = get_thresholds(
            outer_fold,
            crossfit_fold,
            targets,
            profile
        )

        bundle.update({

            "research_name": "DSHC",
            "phase": 13,
            "model_id": MODEL_ID,

            "representation": "MINILM",
            "embedding_dimensions": 384,

            "checkpoint_revision":
                "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",

            "thresholds": thresholds,

            "encoder_trainable": False,

            "analysis_role": "EXPLORATORY"
        })

        model_path = M / (
            f"09E2_A04_outer_{outer_fold:02d}"
            f"_crossfit_{crossfit_fold:02d}.joblib"
        )

        with model_path.open("xb") as file:

            joblib.dump(
                bundle,
                file,
                compress=3
            )

        MODEL_ARTIFACTS.append(
            artifact(model_path)
        )

        frames.extend(
            prediction_frames(
                holdout,
                probabilities,
                profile,
                thresholds,
                targets,
                outer_fold,
                crossfit_fold,
                config
            )
        )

        PROFILES.append({

            "model_id": MODEL_ID,

            "outer_fold": outer_fold,
            "crossfit_fold": crossfit_fold,

            **config,

            "training_records": fit.size,
            "oof_records": len(holdout),

            "trainable_targets": int(
                profile["trainable"].sum()
            ),

            **counts,

            "execution_seconds":
                perf_counter() - started
        })

        print(
            f"Outer {outer_fold} | "
            f"Crossfit {crossfit_fold} | "
            f"Fit={fit.size} | "
            f"OOF={len(holdout)} | "
            f"Calibrated={counts['calibrated_targets']} | "
            f"Fallback={counts['calibration_fallback_targets']} | "
            "PASS"
        )

        del fit, bundle, probabilities

        gc.collect()

    require(
        "Complete outer-fold coverage",
        seen_holdouts == set(
            CURRENT_ALIGNMENT["requirementID"]
        )
    )

    frame = pd.concat(
        frames,
        ignore_index=True
    )

    require(
        "Expected prediction record count",
        len(frame) == 4 * EXPECTED[outer_fold]
    )

    require(
        "Unique configuration requirement pairs",
        not frame.duplicated(
            ["configuration", "requirementID"]
        ).any()
    )

    for variant in VARIANTS:

        require(
            f"Complete {variant} coverage",
            frame.loc[
                frame["configuration"].eq(variant),
                "requirementID"
            ].nunique() == EXPECTED[outer_fold]
        )

    prediction_path = P / (
        f"09E2_A04_outer_{outer_fold:02d}"
        "_development_oof_predictions.csv"
    )

    save_csv(
        prediction_path,
        frame
    )

    PREDICTION_ARTIFACTS.append(
        artifact(prediction_path)
    )

    print(
        f"Outer {outer_fold} | "
        f"Prediction records={len(frame)} | "
        "LOCK READY"
    )

    del frame, frames

    CURRENT_MATRIX = None
    CURRENT_ALIGNMENT = None
    CURRENT_LOOKUP = None

    gc.collect()


# ============================================================
# CALIBRATION RECONCILIATION
# ============================================================

profiles_df = pd.DataFrame(PROFILES)

calibration_df = pd.DataFrame(calibration_rows)

calibration_df.insert(
    0,
    "model_id",
    MODEL_ID
)

COUNT_COLUMNS = [
    "calibrated_targets",
    "calibration_fallback_targets",
    "constant_targets",
    "internal_svm_fits",
    "full_svm_fits",
    "sigmoid_calibrator_fits",
    "convergence_warnings"
]

totals = {
    column: int(profiles_df[column].sum())
    for column in COUNT_COLUMNS
}

require(
    "Nine crossfit model bundles",
    len(MODEL_ARTIFACTS) == 9
)

require(
    "Nine training profiles",
    len(PROFILES) == 9
)

require(
    "Three prediction artifacts",
    len(PREDICTION_ARTIFACTS) == 3
)

require(
    "Complete calibration target profiles",
    len(calibration_df) == 441
)

require(
    "Unique fold-target calibration profiles",
    not calibration_df.duplicated(
        ["outer_fold", "crossfit_fold", "target_index"]
    ).any()
)

require(
    "Calibration target reconciliation",
    totals["calibrated_targets"]
    + totals["calibration_fallback_targets"]
    + totals["constant_targets"] == 441
)

require(
    "Internal calibration fit reconciliation",
    totals["internal_svm_fits"]
    == 3 * totals["full_svm_fits"]
)

require(
    "Calibrator fit reconciliation",
    totals["full_svm_fits"]
    == totals["sigmoid_calibrator_fits"]
)

require(
    "Matched original calibrated target availability",
    totals["calibrated_targets"] == 330
)

require(
    "Matched original fallback target availability",
    totals["calibration_fallback_targets"] == 67
)

require(
    "Matched original constant target availability",
    totals["constant_targets"] == 44
)


# ============================================================
# PREDICTION LOCK
# ============================================================

lock = {

    "research_name": "DSHC",
    "phase": 13,
    "script": "09E2",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "model_id": MODEL_ID,

    "analysis_role": "EXPLORATORY",

    "development_slots": 2573,

    "threshold_variants": list(VARIANTS),

    "locked_prediction_records": 10292,

    "internal_calibration_folds": 3,

    "internal_group_isolated_calibration": True,

    "crossfit_holdout_used_for_own_training": False,

    "oof_outcomes_evaluated_before_lock": False,

    "outer_test_predictions_generated": False,

    "heldout_outcomes_loaded": False,

    "encoder_parameters_updated": False,

    "prediction_artifacts": PREDICTION_ARTIFACTS,

    "model_artifacts": MODEL_ARTIFACTS,

    "source_artifacts": [
        artifact(selected_path),
        artifact(threshold_path),
        artifact(logistic_source),
        artifact(svm_source)
    ]
}

save_json(
    LOCK,
    lock
)

print("\nCalibrated SVM development predictions: LOCKED")
print("Lock checksum:", sha256(LOCK))


# ============================================================
# LOCKED DEVELOPMENT OUTCOME EVALUATION
# ============================================================

print("\nEvaluating locked calibrated SVM predictions")

pooled = {
    variant: {
        "gold": [],
        "predicted": []
    }
    for variant in VARIANTS
}

prediction_columns = [
    f"pred__{target}"
    for target in ALL_TARGETS
]

probability_columns = [
    f"prob__{target}"
    for target in ALL_TARGETS
]

threshold_columns = [
    f"threshold__{target}"
    for target in ALL_TARGETS
]

for outer_fold in FOLDS:

    reference = PREDICTION_ARTIFACTS[
        outer_fold - 1
    ]

    prediction_path = verify(
        ROOT / reference["path"],
        reference["sha256"]
    )

    frame = pd.read_csv(
        prediction_path,
        dtype={
            column: str
            for column in KEYS
        }
    )

    loader = GuardedDevelopmentLoader(outer_fold)

    development = loader.load(
        stage="outer",
        role="train"
    )

    require(
        "Evaluation taxonomy identity",
        development.targets.columns.tolist()
        == ALL_TARGETS
    )

    gold_frame = development.targets.copy()

    gold_frame.index = development.metadata[
        "requirementID"
    ].astype(str).tolist()

    gold_metadata = development.metadata[
        KEYS
    ].astype(str).copy()

    gold_metadata.index = gold_frame.index

    require(
        "Unique development gold identities",
        gold_frame.index.is_unique
    )

    for variant in VARIANTS:

        subset = frame.loc[
            frame["configuration"].eq(variant)
        ].copy()

        ids = subset["requirementID"].tolist()

        require(
            "Complete OOF outcome alignment",
            len(ids) == len(gold_frame)
            and len(ids) == len(set(ids))
            and set(ids) == set(gold_frame.index)
        )

        for column in KEYS:

            require(
                f"Evaluation metadata alignment: {column}",
                subset[column].tolist()
                == gold_metadata.loc[ids, column].tolist()
            )

        gold = gold_frame.loc[
            ids
        ].to_numpy(dtype=int)

        predicted = subset[
            prediction_columns
        ].to_numpy(dtype=int)

        probabilities = subset[
            probability_columns
        ].to_numpy(dtype=float)

        thresholds = subset[
            threshold_columns
        ].to_numpy(dtype=float)

        require(
            "Binary outcome dimensions",
            gold.shape == predicted.shape
            and np.isin(gold, [0, 1]).all()
            and np.isin(predicted, [0, 1]).all()
        )

        require(
            "Locked threshold reproduction",
            np.array_equal(
                predicted,
                (probabilities >= thresholds).astype(int)
            )
        )

        for crossfit_fold in FOLDS:

            mask = subset[
                "crossfit_fold"
            ].eq(crossfit_fold).to_numpy()

            require(
                "Nonempty crossfit evaluation",
                mask.any()
            )

            METRICS.append(
                evaluate(
                    gold[mask],
                    predicted[mask],
                    {
                        "model_id": MODEL_ID,
                        "configuration": variant,
                        "scope": "crossfit",
                        "outer_fold": outer_fold,
                        "crossfit_fold": crossfit_fold,
                        "analysis_role": "EXPLORATORY"
                    }
                )
            )

        METRICS.append(
            evaluate(
                gold,
                predicted,
                {
                    "model_id": MODEL_ID,
                    "configuration": variant,
                    "scope": "outer",
                    "outer_fold": outer_fold,
                    "crossfit_fold": None,
                    "analysis_role": "EXPLORATORY"
                }
            )
        )

        pooled[variant]["gold"].append(gold)

        pooled[variant]["predicted"].append(predicted)

    print(
        f"Outer {outer_fold} | "
        "Gold alignment=PASS | "
        "Threshold reproduction=PASS"
    )

    del frame, development, gold_frame

    gc.collect()


# ============================================================
# POOLED DEVELOPMENT METRICS
# ============================================================

for variant, data in pooled.items():

    gold = np.vstack(data["gold"])

    predicted = np.vstack(data["predicted"])

    require(
        f"Complete pooled slots: {variant}",
        len(gold) == 2573
    )

    METRICS.append(
        evaluate(
            gold,
            predicted,
            {
                "model_id": MODEL_ID,
                "configuration": variant,
                "scope": "pooled",
                "outer_fold": None,
                "crossfit_fold": None,
                "analysis_role": "EXPLORATORY"
            }
        )
    )

require(
    "Expected metric profiles",
    len(METRICS) == 52
)

require(
    "All validation checks passed",
    all(record["passed"] for record in CHECKS)
)

metric_df = pd.DataFrame(METRICS)


# ============================================================
# SAVE RESULT TABLES
# ============================================================

save_csv(
    PROFILE_TABLE,
    profiles_df
)

save_csv(
    CALIBRATION_TABLE,
    calibration_df
)

save_csv(
    METRIC_TABLE,
    metric_df
)


# ============================================================
# FINAL MANIFEST
# ============================================================

manifest = {

    "research_name": "DSHC",
    "phase": 13,
    "script": "09E2",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "model_id": MODEL_ID,

    "classifier": "MINILM_CALIBRATED_LINEAR_SVM",

    "analysis_role": "EXPLORATORY",

    "crossfit_classifier_refits": 9,

    "serialized_model_bundles": 9,

    "development_slots": 2573,

    "threshold_variants": 4,

    "locked_prediction_records": 10292,

    "metric_profiles": len(METRICS),

    "calibration_target_profiles":
        len(calibration_df),

    **totals,

    "prediction_lock_sha256": sha256(LOCK),

    "internal_group_isolated_calibration": True,

    "internal_calibration_folds": 3,

    "calibration_method": "sigmoid",

    "crossfit_holdout_used_for_own_training": False,

    "oof_outcomes_evaluated_before_lock": False,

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
        artifact(LOCK),
        artifact(PROFILE_TABLE),
        artifact(CALIBRATION_TABLE),
        artifact(METRIC_TABLE),
        *MODEL_ARTIFACTS,
        *PREDICTION_ARTIFACTS
    ]
}

save_json(
    MANIFEST,
    manifest
)


# ============================================================
# COMPACT FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("09E2 | FINAL MINILM CALIBRATED SVM OOF SUMMARY")
print("=" * 72)

print("Crossfit classifier refits      : 9")
print("Serialized model bundles        : 9")
print("Development slots               : 2573")
print("Threshold variants              : 4")
print("Locked prediction records       : 10292")
print(f"Metric profiles                 : {len(METRICS)}")
print(f"Calibrated targets              : {totals['calibrated_targets']}")
print(f"Calibration fallback targets    : {totals['calibration_fallback_targets']}")
print(f"Constant targets                : {totals['constant_targets']}")
print(f"Calibration target profiles     : {len(calibration_df)}")
print(f"Internal SVM fits               : {totals['internal_svm_fits']}")
print(f"Full-partition SVM fits         : {totals['full_svm_fits']}")
print(f"Sigmoid calibrator fits         : {totals['sigmoid_calibrator_fits']}")
print(f"Convergence warnings            : {totals['convergence_warnings']}")
print(f"Validation checks               : {len(CHECKS)}")
print("Failed validation checks        : 0")
print(f"Execution seconds               : {perf_counter() - STARTED:.2f}")

print("\nPOOLED DEVELOPMENT OOF PERFORMANCE")

print(
    metric_df.loc[
        metric_df["scope"].eq("pooled"),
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
    metric_df.loc[
        metric_df["scope"].eq("outer")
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
    calibration_df[
        "calibration_status"
    ].value_counts().to_string()
)

print("\nRESEARCH STATUS")
print("A04 cross-fitted predictions    : COMPLETED")
print("Group-isolated calibration      : COMPLETED")
print("Development prediction lock     : VERIFIED")
print("Four threshold variants         : EVALUATED")
print("Final classifier refitting      : PENDING")
print("Encoder parameters updated      : NO")
print("Outer test predictions           : NOT GENERATED")
print("Outer test outcome analysis      : NO")
print("Research role                    : EXPLORATORY")
print("Frozen artifacts modified        : NO")

print("\nPREDICTION LOCK CHECKSUM")
print(sha256(LOCK))

print("\nMANIFEST CHECKSUM")
print(sha256(MANIFEST))

print("=" * 72)
print("09E2 | MINILM CALIBRATED SVM OOF EVALUATION COMPLETED")
print("=" * 72)
