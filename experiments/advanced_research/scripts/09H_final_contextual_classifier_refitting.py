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
# 09H | FINAL CONTEXTUAL CLASSIFIER REFITTING
# ============================================================

STARTED = perf_counter()

ROOT = Path(__file__).resolve().parents[3]
ADV = ROOT / "experiments/advanced_research"

S = ADV / "scripts"
V = ADV / "outputs/validated"
T = ADV / "outputs/tables"
E = ADV / "outputs/embeddings"
M = ADV / "models/classification"

MODELS = ("A03", "A04", "A05")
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

STRATEGIES = {
    "F05": "FIXED_0_5",
    "GT": "GLOBAL_TUNED",
    "LT": "LEVEL_SPECIFIC_TUNED",
    "PL": "REGULARIZED_PER_LABEL"
}

REPRESENTATIONS = {
    "A03": "MINILM",
    "A04": "MINILM",
    "A05": "DISTILBERT"
}

DIMENSIONS = {
    "MINILM": 384,
    "DISTILBERT": 768
}

REVISIONS = {
    "MINILM":
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",

    "DISTILBERT":
        "12040accade4e8a0f71eabdb258fecc2e7e948be"
}

CHECKS = []
VERIFIED = {}

MODEL_ARTIFACTS = []

MODEL_PROFILES = []
CLASSIFIER_REGISTER = []
THRESHOLD_REGISTER = []
TARGET_PROFILES = []

calibration_rows = []

CURRENT_MATRIX = None
CURRENT_ALIGNMENT = None
CURRENT_LOOKUP = None

LOCK = V / "09H_final_contextual_classifier_training_lock.json"

MANIFEST = (
    V / "09H_final_contextual_classifier_refitting_manifest.json"
)

OUTPUTS = {

    "classifier_register":
        T / "09H_final_contextual_classifier_register.csv",

    "model_profiles":
        T / "09H_final_contextual_model_profiles.csv",

    "threshold_register":
        T / "09H_final_contextual_threshold_register.csv",

    "target_profiles":
        T / "09H_final_contextual_target_profiles.csv",

    "calibration_profiles":
        T / "09H_final_contextual_calibration_profiles.csv",

    "lock": LOCK,

    "manifest": MANIFEST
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

            possibilities = (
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
                for item in possibilities
            ):
                hashes.add(digest)

    require(
        f"Unique registered artifact checksum: {path.name}",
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
print("09H | FINAL CONTEXTUAL CLASSIFIER REFITTING")
print("=" * 72)

destinations = list(
    OUTPUTS.values()
)

for model_id in MODELS:

    for fold in FOLDS:

        destinations.append(
            M / model_id /
            f"09H_{model_id}_outer_{fold:02d}_final.joblib"
        )

for path in destinations:

    require(
        f"Output does not already exist: {path.name}",
        not path.exists()
    )


# ============================================================
# INHERITED EXPERIMENTAL PROVENANCE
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

    V / "09C3_distilbert_development_embedding_lock.json":

        "1c911d4148ee3492d2c006b9cf7f31878"
        "9718395a45d00f82f769179c857867c",

    V / "09C3_distilbert_development_embedding_manifest.json":

        "1aae38786b5ec4fb5732a1ded6fb4f052"
        "151555d407676ab413fdeb7cfcaba74",

    V / "09D1_minilm_logistic_configuration_tuning_manifest.json":

        "679f7e2755a5bc0c4b7531de43797bcc"
        "ed4d7c0fe1ea74baabb2e82914ac6dfc",

    V / "09E1_minilm_svm_configuration_tuning_manifest.json":

        "9e6ee1dce6d9e44806bcf9a2a6881d24"
        "642a050712f57960b4ed4e2ae837c258",

    V / "09F1_distilbert_logistic_configuration_tuning_manifest.json":

        "a2ca656010f963ac26a16c4bcd01cf8bf"
        "d8a2200ab622de89dd68a1875d76079",

    V / "09D2_A03_development_oof_manifest.json":

        "3156a4003ee15fa209fdac0639b95f770"
        "24185921553a63d254c32023e38c161",

    V / "09E2_A04_development_oof_manifest.json":

        "6154d69098b4b45ab1116963686e91a9"
        "9ad1a185681d4d4a6f5ea69dad0664c1",

    V / "09F2_A05_development_oof_manifest.json":

        "9933b168106291337b3113bad62a4b086"
        "e08e537957301cb7e1703745774550b",

    V / "09G_matched_contextual_classifier_comparison_manifest.json":

        "eeda76ffba2c5618787b2a63aa174f428"
        "f20666a15a72bf2efab3537d5221997",

    V / "08E_final_traditional_classifier_refitting_manifest.json":

        "9748d972343ead0c5ab47b3bbb6c73e19"
        "b8d20f549fb6655ec72ca61b9728ec0"
}

DOCUMENTS = {}

for path, digest in REGISTER.items():

    verify(path, digest)

    DOCUMENTS[path.name] = read_json(path)

INVENTORIES = list(DOCUMENTS.values())

distilbert_lock = DOCUMENTS[
    "09C3_distilbert_development_embedding_lock.json"
]

comparison = DOCUMENTS[
    "09G_matched_contextual_classifier_comparison_manifest.json"
]

require(
    "Completed matched comparison",
    comparison["classifier_families"] == 5
    and comparison["classifier_configurations"] == 20
    and comparison["failed_validation_checks"] == 0
)

require(
    "A05 historical reproduction requirement",
    distilbert_lock["historical_reproduction_gate"] == "PASS"
    and distilbert_lock[
        "A05_development_training_ready"
    ] is True
)

print("\nInherited contextual provenance: PASS")
print("Traditional classifier artifacts: PRESERVED")
print("Matched classifier comparison: VERIFIED")
print("Historical DistilBERT reproduction: PASS")


# ============================================================
# RECOVER SELECTED FINAL-REFIT CONFIGURATIONS
# ============================================================

PREFIXES = {
    "A03": "09D1_minilm_logistic",
    "A04": "09E1_minilm_svm",
    "A05": "09F1_distilbert_logistic"
}

CONFIG_TABLES = {}
THRESHOLD_TABLES = {}

for model_id in MODELS:

    prefix = PREFIXES[model_id]

    config_path = verified_source(
        T / f"{prefix}_selected_configurations.csv",
        INVENTORIES
    )

    threshold_path = verified_source(
        T / f"{prefix}_selected_thresholds.csv",
        INVENTORIES
    )

    configurations = pd.read_csv(config_path)

    thresholds = pd.read_csv(threshold_path)

    CONFIG_TABLES[model_id] = configurations.loc[
        configurations["scope"].eq(
            "final_refit_tuning"
        )
    ].copy()

    THRESHOLD_TABLES[model_id] = thresholds.loc[
        thresholds["scope"].eq(
            "final_refit_tuning"
        )
    ].copy()

    require(
        f"{model_id}: three final configurations",
        len(CONFIG_TABLES[model_id]) == 3
    )

    require(
        f"{model_id}: final threshold registry",
        len(THRESHOLD_TABLES[model_id]) == 588
    )

    require(
        f"{model_id}: registered model identity",
        CONFIG_TABLES[model_id]["model_id"].eq(
            model_id
        ).all()
        and THRESHOLD_TABLES[model_id]["model_id"].eq(
            model_id
        ).all()
    )


def get_final_configuration(model_id, fold):

    rows = CONFIG_TABLES[model_id].loc[
        CONFIG_TABLES[model_id]["outer_fold"].eq(fold)
    ]

    require(
        "Unique final-refit configuration",
        len(rows) == 1
    )

    row = rows.iloc[0]

    config = {
        "C": float(row["C"]),
        "weighting": str(row["weighting"]),
        "representation": str(row["representation"])
    }

    require(
        "Registered final-refit representation",
        config["representation"]
        == REPRESENTATIONS[model_id]
    )

    return config


def get_final_thresholds(
    model_id,
    fold,
    targets,
    profile
):

    vectors = {}

    for suffix, strategy in STRATEGIES.items():

        frame = THRESHOLD_TABLES[model_id]

        rows = frame.loc[
            frame["outer_fold"].eq(fold)
            & frame["strategy"].eq(strategy)
        ].sort_values("target_index")

        require(
            "Forty-nine registered thresholds",
            len(rows) == 49
        )

        require(
            "Final-refit taxonomy ordering",
            rows["target"].tolist() == targets
            and rows["target_index"].tolist()
            == list(range(49))
        )

        registered_trainable = rows[
            "trainable"
        ].astype(str).str.lower().eq(
            "true"
        ).to_numpy()

        require(
            "Final-refit target trainability",
            np.array_equal(
                registered_trainable,
                profile["trainable"].to_numpy(dtype=bool)
            )
        )

        values = rows[
            "threshold"
        ].to_numpy(dtype=float)

        require(
            "Valid final thresholds",
            np.isfinite(values).all()
            and ((values > 0) & (values < 1)).all()
        )

        configuration = f"{model_id}_{suffix}"

        vectors[configuration] = values

        for target_index, target in enumerate(targets):

            THRESHOLD_REGISTER.append({

                "model_id": model_id,

                "outer_fold": fold,

                "configuration": configuration,

                "strategy": strategy,

                "target_index": target_index,

                "target": target,

                "threshold": float(values[target_index]),

                "trainable": bool(
                    registered_trainable[target_index]
                )
            })

    return vectors


print("Final-refit configuration registers: VERIFIED")
print("Final-refit threshold registers: VERIFIED")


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
# RECOVER ORIGINAL SVM CALIBRATION FUNCTIONS
# ============================================================

svm_source = verified_source(
    S / "08C2_svm_crossfitted_predictions.py",
    INVENTORIES
)

SVM_FUNCTIONS = {
    "svm_model",
    "sigmoid_model",
    "fit_model",
    "margin",
    "train_and_predict"
}

tree = ast.parse(
    svm_source.read_text(
        encoding="utf-8"
    )
)

nodes = [
    node
    for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in SVM_FUNCTIONS
]

require(
    "Complete original SVM function recovery",
    {node.name for node in nodes} == SVM_FUNCTIONS
)


class SVMAdaptation(ast.NodeTransformer):

    def visit_Constant(self, node):

        if node.value == "A02":

            return ast.copy_location(
                ast.Constant(value="A04"),
                node
            )

        return node


module = ast.Module(
    body=nodes,
    type_ignores=[]
)

module = SVMAdaptation().visit(module)

ast.fix_missing_locations(module)

exec(
    compile(
        module,
        str(svm_source),
        "exec"
    ),
    globals()
)

print("Original SVM calibration functions: RECOVERED")


# ============================================================
# LOAD LOCKED DEVELOPMENT REPRESENTATIONS
# ============================================================

distilbert_folds = {
    int(item["outer_fold"]): item
    for item in distilbert_lock["folds"]
}


def load_embeddings(representation, fold):

    suffix = f"{fold:02d}"

    if representation == "MINILM":

        matrix_path = verified_source(
            E / "MINILM" /
            f"09C1_minilm_outer_{suffix}_development_embeddings.npy",
            INVENTORIES
        )

        alignment_path = verified_source(
            E / "MINILM" /
            f"09C1_minilm_outer_{suffix}_development_alignment.csv",
            INVENTORIES
        )

    else:

        entry = distilbert_folds[fold]

        matrix_record = entry["embeddings"]
        alignment_record = entry["alignment"]

        matrix_path = verify(
            ROOT / matrix_record["path"],
            matrix_record["sha256"]
        )

        alignment_path = verify(
            ROOT / alignment_record["path"],
            alignment_record["sha256"]
        )

    matrix = np.load(
        matrix_path,
        allow_pickle=False
    )

    alignment = pd.read_csv(
        alignment_path,
        dtype=str,
        keep_default_na=False
    )

    require(
        "Registered embedding dimensions",
        matrix.shape == (
            EXPECTED[fold],
            DIMENSIONS[representation]
        )
    )

    require(
        "Finite float32 embeddings",
        matrix.dtype == np.float32
        and np.isfinite(matrix).all()
    )

    require(
        "Unique complete embedding metadata",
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
        "Outer embedding fold identity",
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


# ============================================================
# DEVELOPMENT FEATURE RECOVERY
# ============================================================

def recover_training_features(batch):

    batch.require_fit()

    metadata = batch.metadata[
        KEYS
    ].astype(str)

    ids = metadata[
        "requirementID"
    ].tolist()

    require(
        "Unique final training identities",
        len(ids) == len(set(ids))
    )

    require(
        "Complete authorized development population",
        set(ids) == set(CURRENT_LOOKUP)
    )

    indices = [
        CURRENT_LOOKUP[identifier]
        for identifier in ids
    ]

    aligned = CURRENT_ALIGNMENT.iloc[indices]

    for column in KEYS:

        require(
            f"Training embedding alignment: {column}",
            metadata[column].tolist()
            == aligned[column].tolist()
        )

    hashes = [
        hashlib.sha256(
            str(text).encode("utf-8")
        ).hexdigest()
        for text in batch.text
    ]

    require(
        "Final training text integrity",
        hashes == aligned["text_sha256"].tolist()
    )

    return CURRENT_MATRIX[indices]


# ============================================================
# ORIGINAL SVM CONTEXTUAL ADAPTERS
# ============================================================

def check_isolation(first, second):

    for column in KEYS:

        require(
            f"Group-isolated partition: {column}",
            set(
                first[column].astype(str)
            ).isdisjoint(
                second[column].astype(str)
            )
        )


def extract_text(batch):

    return recover_training_features(batch)


def check_minilm(features):

    matrix = np.asarray(
        features,
        dtype=np.float32
    )

    require(
        "MiniLM SVM feature dimensions",
        matrix.ndim == 2
        and matrix.shape[1] == 384
        and np.isfinite(matrix).all()
    )

    return matrix


def fit_full_representation(
    training_text,
    validation_text,
    representation
):

    require(
        "Registered SVM representation",
        representation == "MINILM"
    )

    return (
        check_minilm(training_text),
        check_minilm(validation_text),
        None,
        None
    )


def build_pair(training_text, validation_text):

    return {
        "MINILM": (
            check_minilm(training_text),
            check_minilm(validation_text)
        )
    }


# ============================================================
# LOGISTIC FINAL REFITTING
# ============================================================

def train_logistic(fit, features, config, profile):

    fit.require_fit()

    y = fit.targets.to_numpy(dtype=int)

    require(
        "Original binary taxonomy",
        y.shape == (len(features), 49)
        and np.isin(y, [0, 1]).all()
    )

    trainable = profile[
        "trainable"
    ].to_numpy(dtype=bool)

    classifiers = {}

    warning_count = 0

    for target_index in np.flatnonzero(trainable):

        model = LogisticRegression(

            C=float(config["C"]),

            penalty="l2",

            solver="liblinear",

            class_weight=(
                "balanced"
                if config["weighting"] == "BALANCED"
                else None
            ),

            max_iter=2000,

            random_state=42
        )

        with warnings.catch_warnings(
            record=True
        ) as captured:

            warnings.simplefilter(
                "always",
                ConvergenceWarning
            )

            model.fit(
                features,
                y[:, target_index]
            )

        require(
            "Binary logistic class orientation",
            np.array_equal(
                model.classes_,
                [0, 1]
            )
        )

        warning_count += sum(
            issubclass(
                item.category,
                ConvergenceWarning
            )
            for item in captured
        )

        classifiers[int(target_index)] = model

    return classifiers, {
        "binary_logistic_fits": len(classifiers),
        "convergence_warnings": warning_count,
        "calibrated_targets": 0,
        "calibration_fallback_targets": 0,
        "internal_svm_fits": 0,
        "full_svm_fits": 0,
        "sigmoid_calibrator_fits": 0
    }


# ============================================================
# SYNTHETIC SERIALIZATION PROBES
# ============================================================

def synthetic_probe(dimensions):

    generator = np.random.default_rng(42)

    values = generator.normal(
        size=(5, dimensions)
    ).astype(np.float32)

    values /= np.linalg.norm(
        values,
        axis=1,
        keepdims=True
    )

    return values


def predict_bundle(bundle, features):

    profile = bundle["training_target_profile"]

    mask = profile[
        "trainable"
    ].to_numpy(dtype=bool)

    classifiers = bundle["classifiers"]

    calibrators = bundle.get(
        "calibrators",
        {}
    )

    fallbacks = bundle.get(
        "calibration_fallbacks",
        {}
    )

    values = np.empty(
        (
            len(features),
            int(mask.sum())
        ),
        dtype=float
    )

    for position, index in enumerate(
        np.flatnonzero(mask)
    ):

        target_index = int(index)

        if target_index in fallbacks:

            values[:, position] = fallbacks[
                target_index
            ]

        elif target_index in calibrators:

            scores = classifiers[
                target_index
            ].decision_function(features)

            values[:, position] = calibrators[
                target_index
            ].predict_proba(
                scores.reshape(-1, 1)
            )[:, 1]

        else:

            values[:, position] = classifiers[
                target_index
            ].predict_proba(
                features
            )[:, 1]

    output = restore_full_probabilities(
        values,
        profile,
        len(features)
    )

    require(
        "Synthetic probability dimensions",
        output.shape == (
            len(features),
            49
        )
    )

    require(
        "Synthetic finite probability range",
        np.isfinite(output).all()
        and ((output >= 0) & (output <= 1)).all()
    )

    return output


# ============================================================
# FINAL AUTHORIZED DEVELOPMENT REFITS
# ============================================================

print("\nStarting final contextual classifier refits")

ALL_TARGETS = None

for fold in FOLDS:

    loader = GuardedDevelopmentLoader(fold)

    fit = loader.load(
        stage="outer",
        role="train"
    )

    fit.require_fit()

    require(
        "Expected development training population",
        fit.size == EXPECTED[fold]
    )

    targets = fit.targets.columns.tolist()

    require(
        "Original target dimensions",
        len(targets) == 49
    )

    if ALL_TARGETS is None:
        ALL_TARGETS = targets

    require(
        "Identical taxonomy ordering",
        targets == ALL_TARGETS
    )

    profile = training_target_profile(fit)

    for model_id in MODELS:

        started = perf_counter()

        representation = REPRESENTATIONS[model_id]

        CURRENT_MATRIX, CURRENT_ALIGNMENT = (
            load_embeddings(
                representation,
                fold
            )
        )

        CURRENT_LOOKUP = {
            identifier: index

            for index, identifier in enumerate(
                CURRENT_ALIGNMENT["requirementID"]
            )
        }

        features = recover_training_features(fit)

        config = get_final_configuration(
            model_id,
            fold
        )

        thresholds = get_final_thresholds(
            model_id,
            fold,
            targets,
            profile
        )

        probe = synthetic_probe(
            DIMENSIONS[representation]
        )

        if model_id == "A04":

            synthetic_metadata = pd.DataFrame({

                column: [
                    f"__SYNTHETIC_{column}_{index}__"
                    for index in range(len(probe))
                ]

                for column in KEYS
            })

            check_isolation(
                fit.metadata,
                synthetic_metadata
            )

            original_probabilities, svm_profile, bundle, counts = (
                train_and_predict(
                    fit,
                    synthetic_metadata,
                    probe,
                    config,
                    fold,
                    None
                )
            )

            require(
                "Matched SVM training target profile",
                svm_profile.equals(profile)
            )

            counts["binary_logistic_fits"] = 0

        else:

            classifiers, counts = train_logistic(
                fit,
                features,
                config,
                profile
            )

            bundle = {
                "classifiers": classifiers,
                "calibrators": {},
                "calibration_fallbacks": {},
                "training_target_profile": profile
            }

            original_probabilities = predict_bundle(
                bundle,
                probe
            )

        bundle.update({

            "research_name": "DSHC",

            "phase": 13,

            "stage": "FINAL_DEVELOPMENT_REFIT",

            "model_id": model_id,

            "outer_fold": fold,

            "representation": representation,

            "embedding_dimensions":
                DIMENSIONS[representation],

            "checkpoint_revision":
                REVISIONS[representation],

            "configuration": config,

            "targets": targets,

            "target_columns": targets,

            "training_target_profile": profile,

            "thresholds": thresholds,

            "training_requirement_ids":

                fit.metadata[
                    "requirementID"
                ].astype(str).tolist(),

            "encoder_trainable": False,

            "analysis_role": "EXPLORATORY"
        })

        require(
            "Final bundle synthetic probability reproduction",
            np.array_equal(
                original_probabilities,
                predict_bundle(bundle, probe)
            )
        )

        model_directory = M / model_id

        model_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        model_path = model_directory / (
            f"09H_{model_id}_outer_{fold:02d}_final.joblib"
        )

        with model_path.open("xb") as file:

            joblib.dump(
                bundle,
                file,
                compress=3
            )

        model_reference = artifact(model_path)

        MODEL_ARTIFACTS.append(model_reference)

        # Reload only the bundle created by this script.

        require(
            "Serialized bundle checksum intact",
            sha256(model_path)
            == model_reference["sha256"]
        )

        restored = joblib.load(model_path)

        reproduced = predict_bundle(
            restored,
            probe
        )

        max_difference = float(
            np.max(
                np.abs(
                    original_probabilities
                    - reproduced
                )
            )
        )

        require(
            "Exact synthetic serialization reproduction",
            np.array_equal(
                original_probabilities,
                reproduced
            )
        )

        for variant in thresholds:

            require(
                "Serialized threshold vector reproduced",
                np.array_equal(
                    restored["thresholds"][variant],
                    thresholds[variant]
                )
            )

        trainable_count = int(
            profile["trainable"].sum()
        )

        MODEL_PROFILES.append({

            "model_id": model_id,

            "outer_fold": fold,

            **config,

            "embedding_dimensions":
                DIMENSIONS[representation],

            "training_records": fit.size,

            "trainable_targets": trainable_count,

            "constant_targets": 49 - trainable_count,

            **counts,

            "synthetic_probe_records": len(probe),

            "maximum_reproduction_difference":
                max_difference,

            "synthetic_reproduction_pass": True,

            "model_path": relative(model_path),

            "model_sha256": model_reference["sha256"],

            "execution_seconds":
                perf_counter() - started
        })

        for variant, vector in thresholds.items():

            CLASSIFIER_REGISTER.append({

                "model_id": model_id,

                "outer_fold": fold,

                "configuration": variant,

                **config,

                "training_records": fit.size,

                "child_threshold_min":
                    float(vector[9:].min()),

                "child_threshold_max":
                    float(vector[9:].max()),

                "model_path": relative(model_path),

                "model_sha256":
                    model_reference["sha256"]
            })

        for target_index, row in profile.iterrows():

            TARGET_PROFILES.append({

                "model_id": model_id,

                "outer_fold": fold,

                "target_index": int(target_index),

                **row.to_dict()
            })

        print(
            f"Outer {fold} | "
            f"{model_id} | "
            f"Records={fit.size} | "
            f"Trainable={trainable_count} | "
            f"Constant={49 - trainable_count} | "
            f"Warnings={counts['convergence_warnings']} | "
            f"Reproduction={max_difference:.3e} | PASS"
        )

        del bundle, restored, features

        CURRENT_MATRIX = None
        CURRENT_ALIGNMENT = None
        CURRENT_LOOKUP = None

        gc.collect()

    del fit

    gc.collect()


# ============================================================
# FINAL RECONCILIATION
# ============================================================

profiles = pd.DataFrame(
    MODEL_PROFILES
)

require(
    "Nine final classifier bundles",
    len(MODEL_ARTIFACTS) == 9
)

require(
    "Nine final model profiles",
    len(MODEL_PROFILES) == 9
)

require(
    "Thirty-six registered configurations",
    len(CLASSIFIER_REGISTER) == 36
)

require(
    "1764 registered target thresholds",
    len(THRESHOLD_REGISTER) == 1764
)

require(
    "441 final training target profiles",
    len(TARGET_PROFILES) == 441
)

require(
    "147 SVM calibration target profiles",
    len(calibration_rows) == 147
)

require(
    "All synthetic reproduction checks passed",
    profiles["synthetic_reproduction_pass"].all()
)

COUNT_COLUMNS = [

    "binary_logistic_fits",

    "internal_svm_fits",

    "full_svm_fits",

    "sigmoid_calibrator_fits",

    "calibration_fallback_targets",

    "convergence_warnings"
]

totals = {
    column: int(profiles[column].sum())
    for column in COUNT_COLUMNS
}

require(
    "Matched logistic target accounting",
    totals["binary_logistic_fits"] == 276
)

require(
    "Matched SVM full fit accounting",
    totals["full_svm_fits"] == 123
)

require(
    "Matched internal SVM fits",
    totals["internal_svm_fits"] == 369
)

require(
    "Matched sigmoid calibrator fits",
    totals["sigmoid_calibrator_fits"] == 123
)

require(
    "Matched calibration fallback targets",
    totals["calibration_fallback_targets"] == 15
)

maximum_difference = float(
    profiles[
        "maximum_reproduction_difference"
    ].max()
)

require(
    "Every final model exactly reproduced",
    maximum_difference == 0.0
)

for path_name, digest in list(
    VERIFIED.items()
):

    require(
        f"Inherited artifact preserved: {Path(path_name).name}",
        sha256(ROOT / path_name) == digest
    )


# ============================================================
# SAVE RESULT TABLES
# ============================================================

TABLE_RECORDS = {

    "classifier_register":
        CLASSIFIER_REGISTER,

    "model_profiles":
        MODEL_PROFILES,

    "threshold_register":
        THRESHOLD_REGISTER,

    "target_profiles":
        TARGET_PROFILES,

    "calibration_profiles":
        calibration_rows
}

for name, records in TABLE_RECORDS.items():

    save_csv(
        OUTPUTS[name],
        records
    )


# ============================================================
# FINAL CLASSIFIER TRAINING LOCK
# ============================================================

lock = {

    "research_name": "DSHC",

    "phase": 13,

    "script": "09H",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "analysis_role": "EXPLORATORY",

    "classifier_families": list(MODELS),

    "final_classifier_bundles": 9,

    "registered_configurations": 36,

    "registered_thresholds": 1764,

    "synthetic_reproduction_checks": 9,

    "maximum_reproduction_difference":
        maximum_difference,

    "model_artifacts": MODEL_ARTIFACTS,

    "registry_artifacts": [
        artifact(OUTPUTS[name])
        for name in TABLE_RECORDS
    ],

    "encoder_parameters_updated": False,

    "outer_test_predictions_generated": False,

    "heldout_outcomes_loaded": False,

    "reserved_calibration_accessed": False,

    "primary_classifier_selected": False,

    "frozen_artifacts_modified": False
}

save_json(
    LOCK,
    lock
)

print("\nFinal contextual classifier training lock: CREATED")


# ============================================================
# FINAL MANIFEST
# ============================================================

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "script": "09H",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "analysis_role": "EXPLORATORY",

    "classifier_families": 3,

    "final_classifier_refits": 9,

    "serialized_classifier_bundles": 9,

    "registered_configurations": 36,

    "registered_target_thresholds": 1764,

    "training_target_profiles": 441,

    "svm_calibration_target_profiles": 147,

    **totals,

    "synthetic_reproduction_checks": 9,

    "maximum_reproduction_difference":
        maximum_difference,

    "training_lock_sha256": sha256(LOCK),

    "model_training_performed": True,

    "encoder_parameters_updated": False,

    "outer_test_predictions_generated": False,

    "heldout_outcomes_loaded": False,

    "reserved_calibration_accessed": False,

    "primary_classifier_selected": False,

    "frozen_artifacts_modified": False,

    "validation_checks": len(CHECKS),

    "failed_validation_checks": 0,

    "execution_seconds":
        perf_counter() - STARTED,

    "verified_inputs": VERIFIED,

    "exported_artifacts": [

        *[
            artifact(OUTPUTS[name])
            for name in TABLE_RECORDS
        ],

        artifact(LOCK),

        *MODEL_ARTIFACTS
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
print("09H | FINAL CONTEXTUAL CLASSIFIER SUMMARY")
print("=" * 72)

print("Classifier families             : 3")
print("Final classifier refits         : 9")
print("Serialized classifier bundles   : 9")
print("Registered configurations       : 36")
print("Registered target thresholds    : 1764")
print("Training target profiles        : 441")
print("SVM calibration target profiles : 147")

for name, value in totals.items():

    print(
        f"{name.replace('_', ' ').capitalize():32s}: {value}"
    )

print("Synthetic reproduction          : 9/9 PASS")

print(
    "Maximum reproduction difference : "
    f"{maximum_difference:.3e}"
)

print(f"Validation checks               : {len(CHECKS)}")
print("Failed validation checks        : 0")
print(f"Execution seconds               : {perf_counter() - STARTED:.2f}")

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
            "convergence_warnings"
        ]
    ].to_string(index=False)
)

print("\nFINAL GLOBAL CLASSIFICATION THRESHOLDS")

registry = pd.DataFrame(
    CLASSIFIER_REGISTER
)

print(
    registry.loc[
        registry["configuration"].str.endswith("_GT"),
        [
            "outer_fold",
            "model_id",
            "configuration",
            "child_threshold_min",
            "child_threshold_max"
        ]
    ].to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nRESEARCH STATUS")
print("Contextual configuration tuning  : COMPLETED")
print("Contextual development OOF        : COMPLETED")
print("Matched classifier comparison     : COMPLETED")
print("Final contextual classifier refit : COMPLETED")
print("Final contextual model bundles    : LOCKED")
print("Synthetic serialization checks    : PASS")
print("Encoder parameters updated        : NO")
print("Outer test predictions            : NOT GENERATED")
print("Outer test outcomes accessed      : NO")
print("Primary classifier selected        : NO")
print("Research role                      : EXPLORATORY")
print("Frozen artifacts modified         : NO")

print("\nTRAINING LOCK CHECKSUM")
print(sha256(LOCK))

print("\nMANIFEST CHECKSUM")
print(sha256(MANIFEST))

print("=" * 72)
print("09H | FINAL CONTEXTUAL REFITTING COMPLETED")
print("=" * 72)
