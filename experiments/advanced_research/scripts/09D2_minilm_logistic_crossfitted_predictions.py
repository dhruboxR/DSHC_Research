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
# 09D2 | MINILM LOGISTIC CROSS-FITTED PREDICTIONS
# ============================================================

STARTED = perf_counter()

ROOT = Path(__file__).resolve().parents[3]

ADV = ROOT / "experiments/advanced_research"

S = ADV / "scripts"
V = ADV / "outputs/validated"
T = ADV / "outputs/tables"
P = ADV / "outputs/predictions"
E = ADV / "outputs/embeddings"

M = ADV / "models/classification/A03"

MODEL_ID = "A03"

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

    "A03_F05": "FIXED_0_5",

    "A03_GT": "GLOBAL_TUNED",

    "A03_LT": "LEVEL_SPECIFIC_TUNED",

    "A03_PL": "REGULARIZED_PER_LABEL"
}

CHECKS = []
VERIFIED = {}

PROFILES = []
METRICS = []

MODEL_ARTIFACTS = []
PREDICTION_ARTIFACTS = []

LOCK = V / "09D2_A03_development_oof_lock.json"

MANIFEST = V / "09D2_A03_development_oof_manifest.json"

PROFILE_TABLE = T / "09D2_A03_crossfit_profiles.csv"

METRIC_TABLE = T / "09D2_A03_development_oof_metrics.csv"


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
        f"Checksum: {path.name}",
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

            character in "0123456789abcdef"

            for character in value.lower()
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

                entries.append(
                    (path, digest)
                )

            for key, item in value.items():

                if is_digest(item):

                    entries.append(
                        (key, item)
                    )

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

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[name] = module

    spec.loader.exec_module(
        module
    )

    return module


# ============================================================
# START
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("09D2 | MINILM LOGISTIC CROSS-FITTED PREDICTIONS")
print("=" * 72)

M.mkdir(
    parents=True,
    exist_ok=True
)

destinations = [

    LOCK,

    MANIFEST,

    PROFILE_TABLE,

    METRIC_TABLE
]

for fold in FOLDS:

    destinations.append(

        P / f"09D2_A03_outer_{fold:02d}_development_oof_predictions.csv"
    )

    for crossfit in FOLDS:

        destinations.append(

            M / (
                f"09D2_A03_outer_{fold:02d}"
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

    V / "09D1_minilm_logistic_configuration_tuning_manifest.json":

        "679f7e2755a5bc0c4b7531de43797bcc"
        "ed4d7c0fe1ea74baabb2e82914ac6dfc",

    V / "08B2_logistic_development_oof_manifest.json":

        "bf30b300899dcdd351b4953db5b16f5bc"
        "155121bf4bc83fa15afe8eb9302d1cb",

    V / "08E_final_traditional_classifier_refitting_manifest.json":

        "9748d972343ead0c5ab47b3bbb6c73e19"
        "b8d20f549fb6655ec72ca61b9728ec0"
}

# Recover the original A01 OOF manifest by its verified
# checksum if its exact filename differs.

DOCUMENTS = {}

for path, digest in REGISTER.items():

    if not path.exists() and path.name.startswith(
        "08B2_"
    ):

        matches = [

            candidate

            for candidate in V.glob(
                "08B2_*manifest.json"
            )

            if sha256(candidate) == digest
        ]

        require(

            "Unique historical A01 OOF manifest",

            len(matches) == 1
        )

        path = matches[0]

    verify(
        path,
        digest
    )

    DOCUMENTS[path.name] = read_json(
        path
    )

INVENTORIES = list(
    DOCUMENTS.values()
)

selected_path = verified_source(

    T / "09D1_minilm_logistic_selected_configurations.csv",

    INVENTORIES
)

threshold_path = verified_source(

    T / "09D1_minilm_logistic_selected_thresholds.csv",

    INVENTORIES
)

selected = pd.read_csv(
    selected_path
)

threshold_register = pd.read_csv(
    threshold_path
)

require(

    "Selected configuration count",

    len(selected) == 12
)

require(

    "Registered threshold count",

    len(threshold_register) == 2352
)

require(

    "A03 selected configuration identity",

    selected["model_id"].eq("A03").all()
)

require(

    "MiniLM representation identity",

    selected["representation"].eq(
        "MINILM"
    ).all()
)

print("\nInherited tuning provenance: PASS")
print("MiniLM embedding lock: VERIFIED")
print("Selected A03 configurations: VERIFIED")
print("Selected A03 thresholds: VERIFIED")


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

original_script = verified_source(

    S / "08B2_logistic_crossfitted_predictions.py",

    INVENTORIES
)

REQUIRED_FUNCTIONS = {

    "get_configuration",

    "get_thresholds",

    "prediction_frames",

    "classification_metrics",

    "evaluate"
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

    and node.name in REQUIRED_FUNCTIONS
]

require(

    "Complete OOF function recovery",

    {

        node.name

        for node in nodes

    } == REQUIRED_FUNCTIONS
)

module = ast.Module(

    body=nodes,

    type_ignores=[]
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

print("Matched OOF evaluation functions: RECOVERED")


# ============================================================
# LOCKED DEVELOPMENT EMBEDDINGS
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

        "Embedding matrix shape",

        matrix.shape == (
            EXPECTED[fold],
            384
        )
    )

    require(

        "Embedding data type",

        matrix.dtype == np.float32
    )

    require(

        "Finite embeddings",

        np.isfinite(matrix).all()
    )

    require(

        "Embedding alignment count",

        len(alignment) == len(matrix)
    )

    require(

        "Unique embedding identities",

        alignment["requirementID"].is_unique
    )

    require(

        "Development embedding role",

        alignment["partition_role"].eq(
            "development"
        ).all()
    )

    require(

        "Embedding matrix row alignment",

        np.array_equal(

            alignment[
                "embedding_row_index"
            ].astype(int).to_numpy(),

            np.arange(len(matrix))
        )
    )

    require(

        "Normalized embeddings",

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


def recover_features(metadata, matrix, alignment):

    metadata = metadata.copy()

    for column in KEYS:

        metadata[column] = metadata[
            column
        ].astype(str)

    lookup = {

        requirement: index

        for index, requirement in enumerate(
            alignment["requirementID"]
        )
    }

    identifiers = metadata[
        "requirementID"
    ].tolist()

    require(

        "Unique partition requirements",

        len(identifiers) == len(set(identifiers))
    )

    require(

        "Development-only feature access",

        set(identifiers).issubset(
            lookup
        )
    )

    indices = [

        lookup[identifier]

        for identifier in identifiers
    ]

    aligned = alignment.iloc[
        indices
    ]

    for column in KEYS:

        require(

            f"Partition embedding alignment: {column}",

            metadata[column].tolist()

            == aligned[column].tolist()
        )

    return matrix[indices]


# ============================================================
# CLASSIFIER TRAINING AND SERIALIZATION
# ============================================================

def train_classifier(

    fit,

    x_fit,

    x_holdout,

    config,

    thresholds,

    profile,

    targets,

    outer_fold,

    crossfit_fold
):

    fit.require_fit()

    gold = fit.targets.to_numpy(
        dtype=int
    )

    require(

        "Binary training targets",

        np.isin(
            gold,
            [0, 1]
        ).all()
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

                gold[:, target_index]
            )

        warning_count += sum(

            issubclass(

                warning.category,

                ConvergenceWarning
            )

            for warning in observed
        )

        require(

            "Binary classifier orientation",

            np.array_equal(

                classifier.classes_,

                np.array([0, 1])
            )
        )

        probabilities[:, output_index] = (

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

        "Full probability dimensions",

        full.shape == (
            len(x_holdout),
            49
        )
    )

    bundle = {

        "research_name": "DSHC",

        "phase": 13,

        "model_id": MODEL_ID,

        "outer_fold": outer_fold,

        "crossfit_fold": crossfit_fold,

        "representation": "MINILM",

        "embedding_dimensions": 384,

        "checkpoint_revision":
            "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",

        "configuration": config,

        "targets": targets,

        "training_target_profile": profile,

        "classifiers": classifiers,

        "thresholds": thresholds,

        "training_requirement_ids":

            fit.metadata[
                "requirementID"
            ].astype(str).tolist(),

        "encoder_trainable": False,

        "analysis_role": "EXPLORATORY"
    }

    return (

        full,

        bundle,

        warning_count
    )


# ============================================================
# CROSS-FITTED PREDICTION GENERATION
# ============================================================

print("\nStarting MiniLM cross-fitted training")

ALL_TARGETS = None

for outer_fold in FOLDS:

    loader = GuardedDevelopmentLoader(
        outer_fold
    )

    matrix, alignment = load_embeddings(
        outer_fold
    )

    frames = []
    seen_holdouts = set()

    for crossfit_fold in FOLDS:

        started = perf_counter()

        fit = loader.load(

            stage="crossfit",

            role="crossfit_fit",

            crossfit_fold=crossfit_fold
        )

        # Recover holdout metadata without loading its targets
        # for prediction generation.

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

                    fit.metadata[
                        column
                    ].astype(str)

                ).isdisjoint(

                    holdout[column]
                )
            )

        holdout_ids = set(
            holdout["requirementID"]
        )

        require(

            "Crossfit holdouts are disjoint",

            seen_holdouts.isdisjoint(
                holdout_ids
            )
        )

        seen_holdouts.update(
            holdout_ids
        )

        x_fit = recover_features(

            fit.metadata,

            matrix,

            alignment
        )

        x_holdout = recover_features(

            holdout,

            matrix,

            alignment
        )

        targets = fit.targets.columns.tolist()

        require(

            "Original 49-target taxonomy",

            len(targets) == 49
        )

        if ALL_TARGETS is None:

            ALL_TARGETS = targets

        require(

            "Identical outer-fold taxonomy",

            targets == ALL_TARGETS
        )

        profile = training_target_profile(
            fit
        )

        config = get_configuration(

            outer_fold,

            crossfit_fold
        )

        thresholds = get_thresholds(

            outer_fold,

            crossfit_fold,

            targets,

            profile
        )

        probabilities, bundle, warning_count = (
            train_classifier(

                fit,

                x_fit,

                x_holdout,

                config,

                thresholds,

                profile,

                targets,

                outer_fold,

                crossfit_fold
            )
        )

        model_path = M / (

            f"09D2_A03_outer_{outer_fold:02d}"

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

            "binary_logistic_fits": trainable_count,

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

        del fit, bundle, probabilities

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

        len(frame) == EXPECTED[outer_fold] * 4
    )

    require(

        "Unique configuration requirement pairs",

        not frame.duplicated(

            ["configuration", "requirementID"]

        ).any()
    )

    for variant in VARIANTS:

        require(

            f"Complete {variant} prediction coverage",

            frame.loc[

                frame["configuration"].eq(variant),

                "requirementID"

            ].nunique() == EXPECTED[outer_fold]
        )

    prediction_path = P / (

        f"09D2_A03_outer_{outer_fold:02d}"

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

        f"Prediction records={len(frame)} | LOCK READY"
    )

    del frames, frame, matrix, alignment

    gc.collect()


# ============================================================
# PREDICTION LOCK
# ============================================================

require(

    "Nine cross-fitted classifier bundles",

    len(MODEL_ARTIFACTS) == 9
)

require(

    "Three development prediction files",

    len(PREDICTION_ARTIFACTS) == 3
)

lock = {

    "research_name": "DSHC",

    "phase": 13,

    "script": "09D2",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "model_id": MODEL_ID,

    "analysis_role": "EXPLORATORY",

    "development_slots": 2573,

    "threshold_variants": list(VARIANTS),

    "locked_prediction_records": 10292,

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

        artifact(original_script)
    ]
}

save_json(
    LOCK,
    lock
)

print("\nDevelopment OOF predictions: LOCKED")

print(
    "Lock checksum:",
    sha256(LOCK)
)


# ============================================================
# LOCKED PREDICTION EVALUATION
# ============================================================

print("\nEvaluating locked MiniLM development predictions")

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

    path = ROOT / PREDICTION_ARTIFACTS[
        outer_fold - 1
    ]["path"]

    verify(

        path,

        PREDICTION_ARTIFACTS[
            outer_fold - 1
        ]["sha256"]
    )

    frame = pd.read_csv(

        path,

        dtype={
            column: str
            for column in KEYS
        }
    )

    loader = GuardedDevelopmentLoader(
        outer_fold
    )

    development = loader.load(

        stage="outer",

        role="train"
    )

    require(

        "Evaluation target taxonomy",

        development.targets.columns.tolist()

        == ALL_TARGETS
    )

    gold_frame = development.targets.copy()

    gold_frame.index = development.metadata[
        "requirementID"
    ].astype(str).tolist()

    require(

        "Unique development evaluation identities",

        gold_frame.index.is_unique
    )

    for variant in VARIANTS:

        subset = frame.loc[

            frame["configuration"].eq(variant)

        ].copy()

        ids = subset[
            "requirementID"
        ].tolist()

        require(

            "Complete development outcome alignment",

            set(ids) == set(gold_frame.index)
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

            "Binary classification outcomes",

            np.isin(gold, [0, 1]).all()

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

            ].eq(
                crossfit_fold
            ).to_numpy()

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

        pooled[variant]["gold"].append(
            gold
        )

        pooled[variant]["predicted"].append(
            predicted
        )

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

    gold = np.vstack(
        data["gold"]
    )

    predicted = np.vstack(
        data["predicted"]
    )

    require(

        f"{variant}: pooled development slots",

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

    "Expected binary classifier refits",

    len(PROFILES) == 9
)

require(

    "Zero failed validation checks",

    all(

        record["passed"]

        for record in CHECKS
    )
)

profile_df = pd.DataFrame(
    PROFILES
)

metric_df = pd.DataFrame(
    METRICS
)

total_fits = int(

    profile_df["binary_logistic_fits"].sum()
)

total_warnings = int(

    profile_df["convergence_warnings"].sum()
)

save_csv(

    PROFILE_TABLE,

    profile_df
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

    "script": "09D2",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "model_id": MODEL_ID,

    "analysis_role": "EXPLORATORY",

    "classifier": "MINILM_LOGISTIC_REGRESSION",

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

    "encoder_parameters_updated": False,

    "outer_test_predictions_generated": False,

    "heldout_outcomes_loaded": False,

    "reserved_calibration_accessed": False,

    "frozen_artifacts_modified": False,

    "validation_checks": len(CHECKS),

    "failed_validation_checks": sum(

        not record["passed"]

        for record in CHECKS
    ),

    "execution_seconds": perf_counter() - STARTED,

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
# FINAL COMPACT SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("09D2 | FINAL MINILM LOGISTIC OOF SUMMARY")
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
print("A03 cross-fitted predictions   : COMPLETED")
print("Development prediction lock   : VERIFIED")
print("Four threshold variants       : EVALUATED")
print("Final classifier refitting     : PENDING")
print("Encoder parameters updated    : NO")
print("Outer test predictions         : NOT GENERATED")
print("Outer test outcome analysis    : NO")
print("Frozen artifacts modified      : NO")

print("\nPREDICTION LOCK CHECKSUM")
print(sha256(LOCK))

print("\nMANIFEST CHECKSUM")
print(sha256(MANIFEST))

print("=" * 72)
print("09D2 | MINILM LOGISTIC OOF EVALUATION COMPLETED")
print("=" * 72)
