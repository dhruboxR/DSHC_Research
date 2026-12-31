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

from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning


# ============================================================
# DSHC RESEARCH
# PHASE 13 | ADVANCED DSHC RESEARCH
# 09F2 | DISTILBERT LOGISTIC CROSS-FITTED PREDICTIONS
# ============================================================

STARTED = perf_counter()

ROOT = Path(__file__).resolve().parents[3]
ADV = ROOT / "experiments/advanced_research"

S = ADV / "scripts"
V = ADV / "outputs/validated"
T = ADV / "outputs/tables"
P = ADV / "outputs/predictions"
M = ADV / "models/classification/A05"

MODEL_ID = "A05"
REPRESENTATION = "DISTILBERT"
DIMENSIONS = 768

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
    "A05_F05": "FIXED_0_5",
    "A05_GT": "GLOBAL_TUNED",
    "A05_LT": "LEVEL_SPECIFIC_TUNED",
    "A05_PL": "REGULARIZED_PER_LABEL"
}

CHECKS = []
VERIFIED = {}

PROFILES = []
METRICS = []

MODEL_ARTIFACTS = []
PREDICTION_ARTIFACTS = []

LOCK = V / "09F2_A05_development_oof_lock.json"
MANIFEST = V / "09F2_A05_development_oof_manifest.json"

PROFILE_TABLE = T / "09F2_A05_crossfit_profiles.csv"
METRIC_TABLE = T / "09F2_A05_development_oof_metrics.csv"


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
print("09F2 | DISTILBERT LOGISTIC CROSS-FITTED PREDICTIONS")
print("=" * 72)

destinations = [
    LOCK,
    MANIFEST,
    PROFILE_TABLE,
    METRIC_TABLE
]

for fold in FOLDS:

    destinations.append(
        P / (
            f"09F2_A05_outer_{fold:02d}"
            "_development_oof_predictions.csv"
        )
    )

    for crossfit in FOLDS:

        destinations.append(
            M / (
                f"09F2_A05_outer_{fold:02d}"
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

    V / "09C2_historical_distilbert_reproduction_manifest.json":

        "59bb91e3ba9f0e8205ae324fa5ea9cc4"
        "86ff50edc49f6433ec66ae8e55f505c0",

    V / "09C3_distilbert_development_embedding_manifest.json":

        "1aae38786b5ec4fb5732a1ded6fb4f052"
        "151555d407676ab413fdeb7cfcaba74",

    V / "09C3_distilbert_development_embedding_lock.json":

        "1c911d4148ee3492d2c006b9cf7f31878"
        "9718395a45d00f82f769179c857867c",

    V / "09D2_A03_development_oof_manifest.json":

        "3156a4003ee15fa209fdac0639b95f770"
        "24185921553a63d254c32023e38c161",

    V / "09E2_A04_development_oof_manifest.json":

        "6154d69098b4b45ab1116963686e91a9"
        "9ad1a185681d4d4a6f5ea69dad0664c1",

    V / "09F1_distilbert_logistic_configuration_tuning_manifest.json":

        "a2ca656010f963ac26a16c4bcd01cf8bf"
        "d8a2200ab622de89dd68a1875d76079"
}

DOCUMENTS = {}

for path, digest in REGISTER.items():

    verify(path, digest)

    DOCUMENTS[path.name] = read_json(path)

INVENTORIES = list(DOCUMENTS.values())

embedding_lock = DOCUMENTS[
    "09C3_distilbert_development_embedding_lock.json"
]

registration = DOCUMENTS[
    "09C3_distilbert_development_embedding_manifest.json"
]

reproduction = DOCUMENTS[
    "09C2_historical_distilbert_reproduction_manifest.json"
]

require(
    "Historical reproduction gate",
    reproduction["historical_reproduction_gate"] == "PASS"
)

require(
    "A05 conditional authorization",
    registration["A05_development_training_ready"] is True
)

require(
    "A05 locked encoder",
    embedding_lock["encoder_trainable"] is False
)

require(
    "DistilBERT checkpoint identity",
    embedding_lock["checkpoint_revision"]
    == "12040accade4e8a0f71eabdb258fecc2e7e948be"
)

selected_path = verified_source(
    T / "09F1_distilbert_logistic_selected_configurations.csv",
    INVENTORIES
)

threshold_path = verified_source(
    T / "09F1_distilbert_logistic_selected_thresholds.csv",
    INVENTORIES
)

selected = pd.read_csv(selected_path)

threshold_register = pd.read_csv(threshold_path)

require(
    "Registered A05 configurations",
    len(selected) == 12
    and selected["model_id"].eq(MODEL_ID).all()
)

require(
    "Registered A05 thresholds",
    len(threshold_register) == 2352
    and threshold_register["model_id"].eq(MODEL_ID).all()
)

require(
    "DistilBERT representation identity",
    selected["representation"].eq(
        REPRESENTATION
    ).all()
)

print("\nInherited A05 tuning provenance: PASS")
print("Historical DistilBERT reproduction: PASS")
print("DistilBERT embedding lock: VERIFIED")
print("Selected configurations: VERIFIED")
print("Selected thresholds: VERIFIED")


# ============================================================
# ORIGINAL LOADER AND TARGET UTILITIES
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
# RECOVER MATCHED OOF FUNCTIONS
# ============================================================

original_source = verified_source(
    S / "08B2_logistic_crossfitted_predictions.py",
    INVENTORIES
)

FUNCTIONS = {
    "get_configuration",
    "get_thresholds",
    "prediction_frames",
    "classification_metrics",
    "evaluate"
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
    "Complete matched OOF function recovery",
    {node.name for node in nodes} == FUNCTIONS
)

module = ast.Module(
    body=nodes,
    type_ignores=[]
)

ast.fix_missing_locations(module)

exec(
    compile(
        module,
        str(original_source),
        "exec"
    ),
    globals()
)

print("Matched OOF evaluation functions: RECOVERED")


# ============================================================
# LOCKED DISTILBERT REPRESENTATIONS
# ============================================================

registered_folds = {
    int(item["outer_fold"]): item
    for item in embedding_lock["folds"]
}

require(
    "Complete registered outer folds",
    set(registered_folds) == set(FOLDS)
)


def load_embeddings(fold):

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
        "Expected DistilBERT matrix dimensions",
        matrix.shape == (
            EXPECTED[fold],
            DIMENSIONS
        )
    )

    require(
        "Float32 embeddings",
        matrix.dtype == np.float32
    )

    require(
        "Finite embeddings",
        np.isfinite(matrix).all()
    )

    require(
        "Complete matrix metadata",
        len(alignment) == len(matrix)
        and alignment["requirementID"].is_unique
    )

    require(
        "Development-only embedding role",
        alignment["partition_role"].eq(
            "development"
        ).all()
    )

    require(
        "Outer-fold metadata identity",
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
        "Registered matrix row index",
        len(row_columns) >= 1
    )

    for column in row_columns:

        require(
            "Exact matrix row order",
            np.array_equal(
                alignment[column].astype(int).to_numpy(),
                np.arange(len(matrix))
            )
        )

    require(
        "L2 normalization",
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


def recover_features(
    metadata,
    matrix,
    alignment,
    texts=None
):

    metadata = metadata.copy()

    for column in KEYS:

        metadata[column] = metadata[
            column
        ].astype(str)

    ids = metadata["requirementID"].tolist()

    lookup = {
        requirement: index
        for index, requirement in enumerate(
            alignment["requirementID"]
        )
    }

    require(
        "Unique partition requirements",
        len(ids) == len(set(ids))
    )

    require(
        "Development-only embedding access",
        set(ids).issubset(lookup)
    )

    indices = [
        lookup[identifier]
        for identifier in ids
    ]

    aligned = alignment.iloc[indices]

    for column in KEYS:

        require(
            f"Embedding alignment: {column}",
            metadata[column].tolist()
            == aligned[column].tolist()
        )

    if texts is not None:

        hashes = [
            hashlib.sha256(
                str(text).encode("utf-8")
            ).hexdigest()
            for text in texts
        ]

        require(
            "Training requirement text integrity",
            hashes == aligned["text_sha256"].tolist()
        )

    return matrix[indices]


# ============================================================
# LOGISTIC CLASSIFIER TRAINING
# ============================================================

def train_classifier(
    fit,
    x_fit,
    x_holdout,
    config,
    profile
):

    fit.require_fit()

    gold = fit.targets.to_numpy(dtype=int)

    require(
        "Training target dimensions",
        gold.shape == (len(x_fit), 49)
    )

    require(
        "Binary targets",
        np.isin(gold, [0, 1]).all()
    )

    trainable = profile[
        "trainable"
    ].to_numpy(dtype=bool)

    classifiers = {}

    probabilities = np.empty(
        (
            len(x_holdout),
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
                gold[:, target_index]
            )

        warning_count += sum(
            issubclass(
                item.category,
                ConvergenceWarning
            )
            for item in observed
        )

        require(
            "Binary classifier orientation",
            np.array_equal(
                classifier.classes_,
                [0, 1]
            )
        )

        probabilities[:, position] = (
            classifier.predict_proba(
                x_holdout
            )[:, 1]
        )

        classifiers[int(target_index)] = classifier

    full = restore_full_probabilities(
        probabilities,
        profile,
        len(x_holdout)
    )

    require(
        "Complete probability dimensions",
        full.shape == (
            len(x_holdout),
            49
        )
    )

    require(
        "Finite valid probabilities",
        np.isfinite(full).all()
        and ((full >= 0) & (full <= 1)).all()
    )

    return (
        full,
        classifiers,
        warning_count
    )


# ============================================================
# CROSS-FITTED PREDICTION GENERATION
# ============================================================

M.mkdir(
    parents=True,
    exist_ok=True
)

ALL_TARGETS = None

print("\nStarting DistilBERT cross-fitted training")

for outer_fold in FOLDS:

    loader = GuardedDevelopmentLoader(outer_fold)

    matrix, alignment = load_embeddings(outer_fold)

    frames = []
    seen_holdouts = set()

    for crossfit_fold in FOLDS:

        started = perf_counter()

        fit = loader.load(
            stage="crossfit",
            role="crossfit_fit",
            crossfit_fold=crossfit_fold
        )

        # Metadata-only holdout access before prediction lock.

        holdout = loader.partition(
            stage="crossfit",
            role="crossfit_holdout",
            crossfit_fold=crossfit_fold
        )[KEYS].copy()

        for column in KEYS:

            holdout[column] = holdout[
                column
            ].astype(str)

            require(
                f"Crossfit isolation: {column}",
                set(
                    fit.metadata[column].astype(str)
                ).isdisjoint(
                    holdout[column]
                )
            )

        holdout_ids = set(
            holdout["requirementID"]
        )

        require(
            "Disjoint crossfit holdouts",
            seen_holdouts.isdisjoint(holdout_ids)
        )

        seen_holdouts.update(holdout_ids)

        require(
            "Complete development partition",
            fit.size + len(holdout)
            == EXPECTED[outer_fold]
        )

        x_fit = recover_features(
            fit.metadata,
            matrix,
            alignment,
            texts=fit.text
        )

        x_holdout = recover_features(
            holdout,
            matrix,
            alignment
        )

        targets = fit.targets.columns.tolist()

        require(
            "Original taxonomy dimensions",
            len(targets) == 49
        )

        if ALL_TARGETS is None:
            ALL_TARGETS = targets

        require(
            "Matched target ordering",
            targets == ALL_TARGETS
        )

        profile = training_target_profile(fit)

        config = get_configuration(
            outer_fold,
            crossfit_fold
        )

        require(
            "Registered DistilBERT configuration",
            config["representation"] == REPRESENTATION
        )

        thresholds = get_thresholds(
            outer_fold,
            crossfit_fold,
            targets,
            profile
        )

        probabilities, classifiers, warning_count = (
            train_classifier(
                fit,
                x_fit,
                x_holdout,
                config,
                profile
            )
        )

        bundle = {

            "research_name": "DSHC",

            "phase": 13,

            "model_id": MODEL_ID,

            "outer_fold": outer_fold,

            "crossfit_fold": crossfit_fold,

            "representation": REPRESENTATION,

            "embedding_dimensions": DIMENSIONS,

            "checkpoint_revision":
                "12040accade4e8a0f71eabdb258fecc2e7e948be",

            "configuration": config,

            "targets": targets,

            "target_columns": targets,

            "training_target_profile": profile,

            "classifiers": classifiers,

            "thresholds": thresholds,

            "training_requirement_ids":
                fit.metadata[
                    "requirementID"
                ].astype(str).tolist(),

            "encoder_trainable": False,

            "historical_reproduction_gate": "PASS",

            "analysis_role": "EXPLORATORY"
        }

        model_path = M / (
            f"09F2_A05_outer_{outer_fold:02d}"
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

        trainable_count = int(
            profile["trainable"].sum()
        )

        PROFILES.append({

            "model_id": MODEL_ID,

            "outer_fold": outer_fold,

            "crossfit_fold": crossfit_fold,

            **config,

            "training_records": len(x_fit),

            "oof_records": len(x_holdout),

            "trainable_targets": trainable_count,

            "constant_targets": 49 - trainable_count,

            "binary_logistic_fits": len(classifiers),

            "convergence_warnings": warning_count,

            "execution_seconds":
                perf_counter() - started
        })

        print(
            f"Outer {outer_fold} | "
            f"Crossfit {crossfit_fold} | "
            f"Fit={len(x_fit)} | "
            f"OOF={len(x_holdout)} | PASS"
        )

        del fit, bundle, classifiers, probabilities

        gc.collect()

    require(
        "Complete outer development OOF coverage",
        seen_holdouts == set(
            alignment["requirementID"]
        )
    )

    frame = pd.concat(
        frames,
        ignore_index=True
    )

    require(
        "Expected outer prediction records",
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
        f"09F2_A05_outer_{outer_fold:02d}"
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

    del frame, frames, matrix, alignment

    gc.collect()


# ============================================================
# PREDICTION LOCK
# ============================================================

require(
    "Nine serialized classifier bundles",
    len(MODEL_ARTIFACTS) == 9
)

require(
    "Three outer prediction artifacts",
    len(PREDICTION_ARTIFACTS) == 3
)

profiles_df = pd.DataFrame(PROFILES)

total_fits = int(
    profiles_df["binary_logistic_fits"].sum()
)

total_warnings = int(
    profiles_df["convergence_warnings"].sum()
)

a03_manifest = DOCUMENTS[
    "09D2_A03_development_oof_manifest.json"
]

require(
    "Matched A03 crossfit target availability",
    total_fits == a03_manifest["binary_logistic_fits"]
)

lock = {

    "research_name": "DSHC",
    "phase": 13,
    "script": "09F2",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "model_id": MODEL_ID,

    "analysis_role": "EXPLORATORY",

    "development_slots": 2573,

    "threshold_variants": list(VARIANTS),

    "locked_prediction_records": 10292,

    "historical_reproduction_gate": "PASS",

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
        artifact(original_source)
    ]
}

save_json(
    LOCK,
    lock
)

print("\nDistilBERT development OOF predictions: LOCKED")
print("Lock checksum:", sha256(LOCK))


# ============================================================
# LOCKED PREDICTION EVALUATION
# ============================================================

print("\nEvaluating locked DistilBERT development predictions")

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
        "Unique development outcome identities",
        gold_frame.index.is_unique
    )

    for variant in VARIANTS:

        subset = frame.loc[
            frame["configuration"].eq(variant)
        ].copy()

        ids = subset["requirementID"].tolist()

        require(
            "Complete gold outcome alignment",
            len(ids) == len(gold_frame)
            and len(ids) == len(set(ids))
            and set(ids) == set(gold_frame.index)
        )

        for column in KEYS:

            require(
                f"Gold metadata alignment: {column}",
                subset[column].tolist()
                == gold_metadata.loc[
                    ids,
                    column
                ].tolist()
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
            "Binary evaluation outcomes",
            gold.shape == predicted.shape
            and np.isin(gold, [0, 1]).all()
            and np.isin(predicted, [0, 1]).all()
        )

        require(
            "Locked threshold reproduction",
            np.array_equal(
                predicted,
                (
                    probabilities >= thresholds
                ).astype(int)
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
        f"Complete pooled development slots: {variant}",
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
    "Expected evaluation metric profiles",
    len(METRICS) == 52
)

require(
    "Nine crossfit training profiles",
    len(PROFILES) == 9
)

require(
    "All validation checks passed",
    all(
        item["passed"]
        for item in CHECKS
    )
)

metric_df = pd.DataFrame(METRICS)

save_csv(
    PROFILE_TABLE,
    profiles_df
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

    "script": "09F2",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "model_id": MODEL_ID,

    "classifier": "DISTILBERT_LOGISTIC_REGRESSION",

    "analysis_role": "EXPLORATORY",

    "historical_reproduction_gate": "PASS",

    "embedding_dimensions": DIMENSIONS,

    "crossfit_classifier_refits": 9,

    "binary_logistic_fits": total_fits,

    "serialized_model_bundles": 9,

    "development_slots": 2573,

    "threshold_variants": 4,

    "locked_prediction_records": 10292,

    "metric_profiles": len(METRICS),

    "convergence_warnings": total_warnings,

    "prediction_lock_sha256": sha256(LOCK),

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
print("09F2 | FINAL DISTILBERT LOGISTIC OOF SUMMARY")
print("=" * 72)

print("Crossfit classifier refits      : 9")
print(f"Binary logistic fits            : {total_fits}")
print("Serialized model bundles        : 9")
print("Development slots               : 2573")
print("Threshold variants              : 4")
print("Locked prediction records       : 10292")
print(f"Metric profiles                 : {len(METRICS)}")
print(f"Convergence warnings            : {total_warnings}")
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

print("\nRESEARCH STATUS")
print("A05 cross-fitted predictions    : COMPLETED")
print("Historical reproduction        : PASS")
print("Development prediction lock    : VERIFIED")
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
print("09F2 | DISTILBERT LOGISTIC OOF EVALUATION COMPLETED")
print("=" * 72)
