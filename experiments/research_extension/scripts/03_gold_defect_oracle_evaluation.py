from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

import hashlib
import importlib
import json
import sys

import joblib
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss
)


# ============================================================
# 03 | GOLD DEFECT ORACLE EVALUATION
# ============================================================

ROOT = Path.cwd()

WORK = ROOT / "experiments/research_extension"
BASE = ROOT / "experiments/baselines"
ERROR = ROOT / "experiments/error_prediction"
INDEPENDENT = ROOT / "experiments/independent_evaluation"

FREEZE = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

OUT = WORK / "outputs"

T = OUT / "tables"
F = OUT / "figures"
V = OUT / "validated"
R = OUT / "reports"
C = WORK / "configs"

for directory in [T, F, V, R, C]:
    directory.mkdir(parents=True, exist_ok=True)

CLOSURE = (
    INDEPENDENT / "outputs/validated/"
    "phase10_06_scientific_closure_manifest.json"
)

PREDICTION_MANIFEST = (
    INDEPENDENT / "outputs/validated/"
    "phase10_outer_test_prediction_manifest.json"
)

OUTCOME_MANIFEST = (
    INDEPENDENT / "outputs/validated/"
    "phase10_outer_test_outcome_manifest.json"
)

ORACLE_MANIFEST = (
    ERROR / "outputs/validated/"
    "06_oracle_standalone_estimators_manifest.json"
)

PREVIOUS_MANIFEST = (
    V / "02_redundancy_manifest.json"
)

FEATURE_CONTRACT = (
    BASE / "configs/"
    "13A_canonical_feature_contract.json"
)

EXPECTED_CLOSURE_HASH = (
    "2968afebc1fc318c4548d101d42b08ccb"
    "3bdffc7a6bae5338d262a3a16699e12"
)

EXPECTED_PREDICTION_HASH = (
    "44fb3cccfa406f029fdd96ee48fff15087"
    "eabaf30bce22934f8887d0f7779c73"
)

EXPECTED_OUTCOME_HASH = (
    "8d3c22852df6bc20e9a4c7aa4f54bd84c"
    "3a67024c0df1364170f166d4a557f61"
)

EXPECTED_PREVIOUS_HASH = (
    "84c8f665707e51d200ae037ef718fa4f8"
    "3a55ca86779ccd672c4e946eb38ac66"
)

FOLDS = {
    1: 562,
    2: 507,
    3: 657
}

DEVELOPMENT_COUNTS = {
    1: 860,
    2: 934,
    3: 779
}

META = [
    "requirementID",
    "projectID",
    "leakage_group"
]

MODELS = ["E03", "E04", "E07"]

TARGET = "child_exact_set_error"

GOLD_DEFECT = "gold_non_conformance"

PREDICTED_DEFECT = (
    "predicted_non_conformance_probability"
)

BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 2026

REPRODUCTION_TOLERANCE = 1e-10

CHECKS = []
SAVED = []
SOURCES = {}

START = perf_counter()


# ============================================================
# 1. Utilities
# ============================================================

def sha256(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


def relative(path):

    return str(
        Path(path).resolve().relative_to(ROOT.resolve())
    )


def resolve_path(path):

    path = Path(path)

    if not path.is_absolute():
        path = ROOT / path

    return path.resolve()


def read_json(path):

    return json.loads(Path(path).read_text())


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed
    })

    if not passed:
        raise RuntimeError(name)


def read_csv(path, **kwargs):

    return pd.read_csv(
        path,
        dtype={
            "requirementID": str,
            "projectID": str,
            "leakage_group": str
        },
        **kwargs
    )


def register(path):

    path = resolve_path(path)

    check(
        f"Source exists: {relative(path)}",
        path.is_file()
    )

    SOURCES[relative(path)] = sha256(path)

    return path


def save_csv(path, frame):

    frame.to_csv(path, index=False)

    SAVED.append(path)


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False
        ) + "\n"
    )

    SAVED.append(path)


def save_figure(fig, name):

    for extension in ["png", "pdf"]:

        path = F / f"{name}.{extension}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight"
        )

        SAVED.append(path)

    plt.close(fig)


def extract_inventory(document):

    inventory = {}

    def walk(value):

        if isinstance(value, dict):

            if (
                "path" in value
                and "sha256" in value
                and isinstance(value["path"], str)
            ):

                inventory[
                    resolve_path(value["path"])
                ] = value["sha256"]

            for key, item in value.items():

                if (
                    isinstance(item, str)
                    and len(item) == 64
                    and (
                        key.startswith("experiments/")
                        or key.startswith("dataset/")
                        or key.startswith("/")
                    )
                ):

                    inventory[
                        resolve_path(key)
                    ] = item

                elif isinstance(item, (list, dict)):
                    walk(item)

        elif isinstance(value, list):

            for item in value:
                walk(item)

    walk(document)

    return inventory


def verify_manifest(path, expected_hash=None):

    register(path)

    if expected_hash is not None:

        check(
            f"Manifest checksum: {path.name}",
            sha256(path) == expected_hash
        )

    document = read_json(path)

    inventory = extract_inventory(document)

    check(
        f"Manifest inventory recovered: {path.name}",
        len(inventory) > 0
    )

    for artifact, digest in inventory.items():

        check(
            f"Artifact integrity: {relative(artifact)}",
            artifact.is_file()
            and sha256(artifact) == digest
        )

    return document, inventory


def verify_registered(path, inventories):

    path = resolve_path(path)

    expected = {
        inventory[path]
        for inventory in inventories
        if path in inventory
    }

    check(
        f"Registered checksum available: {relative(path)}",
        len(expected) == 1
    )

    check(
        f"Registered checksum matched: {relative(path)}",
        path.is_file()
        and sha256(path) == next(iter(expected))
    )

    return register(path)


def locate_frozen(filename):

    candidates = list(FREEZE.rglob(filename))

    check(
        f"Unique frozen artifact: {filename}",
        len(candidates) == 1
    )

    return candidates[0]


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("03 | GOLD DEFECT ORACLE EVALUATION")
print("=" * 72)


# ============================================================
# 2. Original research integrity
# ============================================================

closure, closure_inventory = verify_manifest(
    CLOSURE,
    EXPECTED_CLOSURE_HASH
)

_, prediction_inventory = verify_manifest(
    PREDICTION_MANIFEST,
    EXPECTED_PREDICTION_HASH
)

_, outcome_inventory = verify_manifest(
    OUTCOME_MANIFEST,
    EXPECTED_OUTCOME_HASH
)

_, previous_inventory = verify_manifest(
    PREVIOUS_MANIFEST,
    EXPECTED_PREVIOUS_HASH
)

oracle_manifest, oracle_inventory = verify_manifest(
    ORACLE_MANIFEST
)

check(
    "Original oracle training completed",
    oracle_manifest[
        "oracle_standalone_estimators_trained"
    ] is True
)

check(
    "Original oracle isolation validated",
    oracle_manifest[
        "oracle_isolation_validated"
    ] is True
)

check(
    "Original oracle validation passed",
    oracle_manifest[
        "all_validation_checks_passed"
    ] is True
)

check(
    "Three original oracle estimators available",
    oracle_manifest["oracle_estimators_trained"] == 3
)

check(
    "Original primary comparison unchanged",
    oracle_manifest["primary_comparison_changed"] is False
)

check(
    "Original oracle training excluded held-out data",
    oracle_manifest["independent_evaluation_performed"]
    is False
    and oracle_manifest["outer_test_execution_authorized"]
    is False
    and oracle_manifest[
        "reserved_calibration_access_authorized"
    ] is False
)

# Recover the original primary-estimator manifest.

primary_candidates = list(
    (ERROR / "outputs/validated").glob(
        "04*manifest.json"
    )
)

check(
    "Original primary estimator manifest located",
    len(primary_candidates) == 1
)

_, primary_inventory = verify_manifest(
    primary_candidates[0]
)

inventories = [
    closure_inventory,
    prediction_inventory,
    outcome_inventory,
    previous_inventory,
    oracle_inventory,
    primary_inventory
]

print("Original Phase 10 artifact integrity: PASS")
print("Original oracle model integrity: PASS")


# ============================================================
# 3. Canonical feature specification
# ============================================================

register(FEATURE_CONTRACT)

contract = read_json(FEATURE_CONTRACT)

features = contract["feature_columns"]

E03_COLUMNS = list(features["E03"])
E04_COLUMNS = list(features["E04"])
E07_COLUMNS = list(features["E07"])

check(
    "Conventional feature count",
    len(E03_COLUMNS) == 155
)

check(
    "Predicted defect feature count",
    len(E04_COLUMNS) == 156
)

check(
    "Gold defect feature count",
    len(E07_COLUMNS) == 156
)

check(
    "Matched predicted defect intervention",
    E04_COLUMNS == (
        E03_COLUMNS + [PREDICTED_DEFECT]
    )
)

check(
    "Matched gold defect intervention",
    E07_COLUMNS == (
        E03_COLUMNS + [GOLD_DEFECT]
    )
)

check(
    "Conventional features exclude gold inputs",
    not any(
        name.startswith("gold_")
        for name in E03_COLUMNS
    )
)

check(
    "Oracle estimator registered",
    "E07" in contract["oracle_only_estimators"]
)

FEATURE_COLUMNS = {
    "E03": E03_COLUMNS,
    "E04": E04_COLUMNS,
    "E07": E07_COLUMNS
}


# ============================================================
# 4. Recover original operational feature utilities
# ============================================================

sys.path.insert(
    0,
    str(BASE / "scripts")
)

sys.path.insert(
    0,
    str(ERROR / "scripts")
)

operational_path = register(
    BASE / "scripts/dshc_operational_features.py"
)

canonical_path = register(
    BASE / "scripts/dshc_canonical_features.py"
)

register(
    ERROR / "scripts/dshc_error_estimator.py"
)

operational = importlib.import_module(
    "dshc_operational_features"
)

canonical = importlib.import_module(
    "dshc_canonical_features"
)

check(
    "Original operational feature utility",
    Path(operational.__file__).resolve()
    == operational_path
)

check(
    "Original canonical feature utility",
    Path(canonical.__file__).resolve()
    == canonical_path
)

canonicalize = None

for name in [
    "canonicalize",
    "canonicalize_features"
]:

    candidate = getattr(
        canonical,
        name,
        None
    )

    if callable(candidate):

        canonicalize = candidate
        break

check(
    "Canonical feature function recovered",
    callable(canonicalize)
)

print(
    "Canonical feature utility:",
    canonicalize.__name__
)


# ============================================================
# 5. Frozen linguistic feature recovery
# ============================================================

taxonomy_path = locate_frozen(
    "03_hierarchical_taxonomy.json"
)

linguistic_definition_path = locate_frozen(
    "07_text_feature_definition.json"
)

linguistic_path = locate_frozen(
    "07_primary_text_control_features.csv"
)

for path in [
    taxonomy_path,
    linguistic_definition_path,
    linguistic_path
]:

    verify_registered(
        path,
        inventories
    )

taxonomy = read_json(taxonomy_path)

target_names = (
    taxonomy["parent_target_columns"]
    + taxonomy["child_target_columns"]
)

linguistic_names = read_json(
    linguistic_definition_path
)["feature_columns"]

linguistic_data = read_csv(linguistic_path)

check(
    "Frozen classification dimensions",
    len(target_names) == 49
)

check(
    "Frozen linguistic identities unique",
    linguistic_data["requirementID"].is_unique
)

check(
    "Frozen linguistic schema complete",
    set(linguistic_names).issubset(
        linguistic_data.columns
    )
)

check(
    "Frozen linguistic population",
    len(linguistic_data) == 1726
)

linguistic_data = linguistic_data.set_index(
    "requirementID"
)

print(
    "Frozen linguistic feature dimensions:",
    len(linguistic_names)
)


# ============================================================
# 6. Guarded numerical inference
# ============================================================

def load_estimator(identity, fold):

    if identity == "E07":

        path = (
            ERROR / "models/oracle_only/E07"
            / f"06_E07_outer_{fold:02d}.joblib"
        )

    else:

        path = (
            ERROR / "models" / identity
            / f"04_{identity}_outer_{fold:02d}.joblib"
        )

    verify_registered(
        path,
        inventories
    )

    estimator = joblib.load(path)

    prefix = f"{identity}/fold {fold}"

    check(
        f"{prefix}: model identity",
        estimator.estimator_id == identity
    )

    check(
        f"{prefix}: outer fold",
        estimator.outer_fold == fold
    )

    check(
        f"{prefix}: fitted",
        estimator.fitted
        and estimator.fit_status == "FITTED"
    )

    check(
        f"{prefix}: oracle isolation",
        estimator.oracle_only == (
            identity == "E07"
        )
    )

    check(
        f"{prefix}: feature schema",
        estimator.feature_columns
        == FEATURE_COLUMNS[identity]
    )

    check(
        f"{prefix}: binary classes",
        np.array_equal(
            estimator.model.classes_,
            [0, 1]
        )
    )

    check(
        f"{prefix}: training dimensions",
        estimator.scaler.n_features_in_
        == len(FEATURE_COLUMNS[identity])
    )

    check(
        f"{prefix}: original training count",
        estimator.profile["records"]
        == DEVELOPMENT_COUNTS[fold]
    )

    return estimator


def predict_estimator(
    estimator,
    frame,
    fold,
    identity
):

    check(
        f"{identity}/{fold}: inference feature order",
        frame.columns.tolist()
        == estimator.feature_columns
    )

    check(
        f"{identity}/{fold}: inference fold identity",
        estimator.outer_fold == fold
    )

    check(
        f"{identity}/{fold}: permitted feature role",
        estimator.oracle_only == (
            identity == "E07"
        )
    )

    x = frame.to_numpy(dtype=float)

    check(
        f"{identity}/{fold}: finite features",
        np.isfinite(x).all()
    )

    if identity == "E07":

        check(
            f"{identity}/{fold}: binary oracle input",
            frame[GOLD_DEFECT].isin([0, 1]).all()
        )

    else:

        check(
            f"{identity}/{fold}: operational gold exclusion",
            not any(
                name.startswith("gold_")
                for name in frame.columns
            )
        )

    # Read-only numerical evaluation.
    # No fitting, recalibration or policy selection.

    z = estimator.scaler.transform(x)

    p = estimator.model.predict_proba(z)[:, 1]

    check(
        f"{identity}/{fold}: valid probabilities",
        p.shape == (len(frame),)
        and np.isfinite(p).all()
        and ((p >= 0) & (p <= 1)).all()
    )

    return p


# ============================================================
# 7. Fold-specific oracle evaluation
# ============================================================

all_scores = []
reproduction_profiles = []
coefficient_profiles = []

for fold, expected in FOLDS.items():

    prediction_path = (
        INDEPENDENT / "outputs/predictions/locked"
        / f"test_outer_{fold:02d}_predictions.csv"
    )

    outcome_path = (
        INDEPENDENT / "outputs/validated/outer_test"
        / f"test_outer_{fold:02d}_evaluation_supervision.csv"
    )

    verify_registered(
        prediction_path,
        [prediction_inventory]
    )

    verify_registered(
        outcome_path,
        [outcome_inventory]
    )

    predictions = read_csv(prediction_path)

    outcomes = read_csv(outcome_path)

    check(
        f"Fold {fold}: original population",
        len(predictions) == expected
        and len(outcomes) == expected
    )

    check(
        f"Fold {fold}: unique requirement identities",
        predictions["requirementID"].is_unique
        and outcomes["requirementID"].is_unique
    )

    check(
        f"Fold {fold}: holdout roles",
        predictions["role"].eq("test").all()
        and outcomes["role"].eq("test").all()
    )

    check(
        f"Fold {fold}: outer fold identities",
        predictions["outer_fold"].eq(fold).all()
        and outcomes["outer_fold"].eq(fold).all()
    )

    outcomes = (
        outcomes.set_index("requirementID", drop=False)
        .loc[predictions["requirementID"].tolist()]
        .reset_index(drop=True)
    )

    check(
        f"Fold {fold}: metadata aligned",
        predictions[META].equals(outcomes[META])
    )

    for identity in ["D02", "E03", "E04"]:

        column = f"{identity}_probability"

        check(
            f"Fold {fold}: locked {identity} score match",
            np.allclose(
                predictions[column],
                outcomes[column],
                atol=REPRODUCTION_TOLERANCE,
                rtol=0
            )
        )

    # Recover original E07 training identities.

    training_path = (
        ERROR
        / "outputs/validated/oracle_only"
        / f"fold_{fold}"
        / "06_E07_training_features.csv"
    )

    verify_registered(
        training_path,
        [oracle_inventory]
    )

    training = read_csv(training_path)

    check(
        f"Fold {fold}: oracle training count",
        len(training) == DEVELOPMENT_COUNTS[fold]
    )

    check(
        f"Fold {fold}: oracle training schema",
        training.columns.tolist() == [
            "outer_fold",
            "crossfit_fold",
            "requirementID",
            "projectID",
            "leakage_group"
        ] + E07_COLUMNS
    )

    check(
        f"Fold {fold}: oracle training fold",
        training["outer_fold"].eq(fold).all()
    )

    for key in META:

        check(
            f"Fold {fold}: training/test isolation {key}",
            set(training[key]).isdisjoint(
                predictions[key]
            )
        )

    # Reconstruct the original operational inputs.

    probability_columns = [
        f"prob__{name}"
        for name in target_names
    ]

    trainable_columns = [
        f"trainable__{name}"
        for name in target_names
    ]

    prevalence_columns = [
        f"prevalence__{name}"
        for name in target_names
    ]

    check(
        f"Fold {fold}: locked feature source schema",
        set(
            probability_columns
            + trainable_columns
            + prevalence_columns
        ).issubset(predictions.columns)
    )

    probabilities = predictions[
        probability_columns
    ].to_numpy(dtype=float)

    trainable_matrix = predictions[
        trainable_columns
    ].to_numpy(dtype=float)

    prevalence_matrix = predictions[
        prevalence_columns
    ].to_numpy(dtype=float)

    check(
        f"Fold {fold}: valid classification probabilities",
        np.isfinite(probabilities).all()
        and (
            (probabilities >= 0)
            & (probabilities <= 1)
        ).all()
    )

    check(
        f"Fold {fold}: trainability binary",
        np.isin(trainable_matrix, [0, 1]).all()
    )

    check(
        f"Fold {fold}: prevalence valid",
        np.isfinite(prevalence_matrix).all()
        and (
            (prevalence_matrix >= 0)
            & (prevalence_matrix <= 1)
        ).all()
    )

    check(
        f"Fold {fold}: fixed training profiles",
        np.all(trainable_matrix == trainable_matrix[0])
        and np.all(
            prevalence_matrix == prevalence_matrix[0]
        )
    )

    linguistic_rows = linguistic_data.loc[
        predictions["requirementID"].tolist()
    ]

    if "projectID" in linguistic_rows.columns:

        check(
            f"Fold {fold}: linguistic project alignment",
            linguistic_rows["projectID"].tolist()
            == predictions["projectID"].tolist()
        )

    linguistic = linguistic_rows[
        linguistic_names
    ].to_numpy(dtype=float)

    d02 = predictions[
        "D02_probability"
    ].to_numpy(dtype=float)

    check(
        f"Fold {fold}: linguistic inputs finite",
        np.isfinite(linguistic).all()
    )

    check(
        f"Fold {fold}: defect probabilities valid",
        np.isfinite(d02).all()
        and ((d02 >= 0) & (d02 <= 1)).all()
    )

    estimators = {
        identity: load_estimator(identity, fold)
        for identity in MODELS
    }

    # The original utility may represent training profiles
    # as per-label vectors or broadcast per-record matrices.
    # Only exact locked prediction reproduction is accepted.

    reconstruction = None
    failures = []

    for profile_format in [
        "LABEL_VECTOR",
        "RECORD_MATRIX"
    ]:

        if profile_format == "LABEL_VECTOR":

            trainable = trainable_matrix[0].astype(bool)

            prevalence = prevalence_matrix[0]

        else:

            trainable = trainable_matrix.astype(bool)

            prevalence = prevalence_matrix

        try:

            raw = operational.build_features(
                probabilities=probabilities,
                trainable=trainable,
                prevalence=prevalence,
                linguistic=linguistic,
                defect_probability=d02,
                target_names=target_names,
                linguistic_names=linguistic_names,
                parent_count=9
            )

            reconstructed = {}

            for identity in ["E03", "E04"]:

                reconstructed[identity] = canonicalize(
                    raw[identity],
                    FEATURE_COLUMNS[identity]
                ).reset_index(drop=True)

            differences = {}

            for identity in ["E03", "E04"]:

                estimator = estimators[identity]

                x = reconstructed[
                    identity
                ].to_numpy(dtype=float)

                p = estimator.model.predict_proba(
                    estimator.scaler.transform(x)
                )[:, 1]

                differences[identity] = float(
                    np.max(
                        np.abs(
                            p - predictions[
                                f"{identity}_probability"
                            ].to_numpy(dtype=float)
                        )
                    )
                )

            if all(
                value <= REPRODUCTION_TOLERANCE
                for value in differences.values()
            ):

                reconstruction = (
                    reconstructed,
                    profile_format,
                    differences
                )

                break

            failures.append(
                f"{profile_format}: {differences}"
            )

        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AssertionError
        ) as exc:

            failures.append(
                f"{profile_format}: {exc}"
            )

    if reconstruction is None:

        print("\nReconstruction diagnostics:")

        for failure in failures:
            print(failure)

        raise RuntimeError(
            f"Fold {fold}: locked feature reproduction failed"
        )

    reconstructed, profile_format, _ = reconstruction

    check(
        f"Fold {fold}: matched conventional features",
        np.array_equal(
            reconstructed["E03"].to_numpy(dtype=float),
            reconstructed["E04"][
                E03_COLUMNS
            ].to_numpy(dtype=float)
        )
    )

    fold_probabilities = {}

    for identity in ["E03", "E04"]:

        p = predict_estimator(
            estimators[identity],
            reconstructed[identity],
            fold,
            identity
        )

        reference = predictions[
            f"{identity}_probability"
        ].to_numpy(dtype=float)

        difference = float(
            np.max(np.abs(p - reference))
        )

        check(
            f"Fold {fold}: {identity} locked reproduction",
            difference <= REPRODUCTION_TOLERANCE
        )

        reproduction_profiles.append({
            "outer_fold": fold,
            "estimator": identity,
            "records": expected,
            "profile_format": profile_format,
            "maximum_absolute_difference": difference,
            "reproduction_passed": True
        })

        # Preserve original locked probabilities for comparison.
        fold_probabilities[identity] = reference

    # Gold defect annotations enter E07 only after both
    # operational score reproductions have passed.

    check(
        f"Fold {fold}: binary gold defect",
        outcomes["non_conformance"].isin([0, 1]).all()
    )

    oracle_features = reconstructed["E03"].copy()

    oracle_features[GOLD_DEFECT] = outcomes[
        "non_conformance"
    ].to_numpy(dtype=int)

    check(
        f"Fold {fold}: oracle conventional features unchanged",
        np.array_equal(
            oracle_features[E03_COLUMNS].to_numpy(),
            reconstructed["E03"].to_numpy()
        )
    )

    fold_probabilities["E07"] = predict_estimator(
        estimators["E07"],
        oracle_features,
        fold,
        "E07"
    )

    for identity, defect_column in [
        ("E04", PREDICTED_DEFECT),
        ("E07", GOLD_DEFECT)
    ]:

        estimator = estimators[identity]

        index = estimator.feature_columns.index(
            defect_column
        )

        coefficient_profiles.append({
            "outer_fold": fold,
            "estimator": identity,
            "defect_feature": defect_column,
            "standardized_coefficient": float(
                estimator.model.coef_[0, index]
            ),
            "oracle_only": identity == "E07"
        })

    child_columns = [
        name
        for name in predictions.columns
        if name.startswith("pred__child__")
    ]

    check(
        f"Fold {fold}: child prediction dimensions",
        len(child_columns) == 40
    )

    check(
        f"Fold {fold}: binary error outcomes",
        outcomes[TARGET].isin([0, 1]).all()
    )

    result = predictions[META].copy()

    result["outer_fold"] = fold

    result[TARGET] = outcomes[
        TARGET
    ].to_numpy(dtype=int)

    result["gold_non_conformance"] = outcomes[
        "non_conformance"
    ].to_numpy(dtype=int)

    result["empty_prediction"] = (
        predictions[child_columns]
        .sum(axis=1)
        .eq(0)
        .to_numpy()
    )

    for identity in MODELS:

        result[f"{identity}_probability"] = (
            fold_probabilities[identity]
        )

    result["analysis_role"] = (
        "EXPLORATORY_ORACLE_ONLY"
    )

    result["oracle_operationally_eligible"] = False

    all_scores.append(result)

    print(
        f"Fold {fold} | Records={expected} | "
        "E03/E04 reproduction=PASS | "
        "E07 inference=PASS"
    )


# ============================================================
# 8. Evaluation populations
# ============================================================

data = pd.concat(
    all_scores,
    ignore_index=True
)

check(
    "Total held-out requirements",
    len(data) == 1726
)

check(
    "Held-out requirements unique",
    data["requirementID"].is_unique
)

check(
    "Original error outcomes preserved",
    data[TARGET].sum() == 1393
)

check(
    "Original gold defect prevalence preserved",
    data[GOLD_DEFECT].sum() == 1138
)

check(
    "Original empty prediction count",
    data["empty_prediction"].sum() == 1265
)

check(
    "All empty predictions are erroneous",
    data.loc[
        data["empty_prediction"],
        TARGET
    ].eq(1).all()
)

check(
    "Original leakage component count",
    data["leakage_group"].nunique() == 75
)

check(
    "Leakage components isolated by outer fold",
    data.groupby("leakage_group")[
        "outer_fold"
    ].nunique().eq(1).all()
)

populations = {
    "POOLED": data,
    "NONEMPTY": data.loc[
        ~data["empty_prediction"]
    ],
    "EMPTY": data.loc[
        data["empty_prediction"]
    ]
}

for fold in FOLDS:

    populations[f"FOLD_{fold}"] = data.loc[
        data["outer_fold"].eq(fold)
    ]

    populations[
        f"FOLD_{fold}_NONEMPTY"
    ] = data.loc[
        data["outer_fold"].eq(fold)
        & ~data["empty_prediction"]
    ]


# ============================================================
# 9. Performance metrics
# ============================================================

metric_rows = []

for scope, frame in populations.items():

    y = frame[TARGET].to_numpy(dtype=int)

    estimable = len(np.unique(y)) == 2

    for identity in MODELS:

        p = frame[
            f"{identity}_probability"
        ].to_numpy(dtype=float)

        metric_rows.append({
            "scope": scope,
            "estimator": identity,
            "records": len(frame),
            "error_records": int(y.sum()),
            "error_prevalence": (
                float(y.mean())
                if len(y) else np.nan
            ),
            "average_precision": (
                average_precision_score(y, p)
                if estimable else np.nan
            ),
            "auroc": (
                roc_auc_score(y, p)
                if estimable else np.nan
            ),
            "brier_score": (
                brier_score_loss(y, p)
                if len(y) else np.nan
            ),
            "log_loss": (
                log_loss(
                    y,
                    p,
                    labels=[0, 1]
                )
                if len(y) else np.nan
            ),
            "discrimination_estimable": estimable,
            "oracle_only": identity == "E07",
            "analysis_role": "EXPLORATORY"
        })

metrics = pd.DataFrame(metric_rows)

comparison_rows = []

for scope, frame in populations.items():

    part = metrics.loc[
        metrics["scope"].eq(scope)
    ].set_index("estimator")

    for reference, comparison in [
        ("E03", "E04"),
        ("E03", "E07"),
        ("E04", "E07")
    ]:

        comparison_rows.append({
            "scope": scope,
            "reference": reference,
            "comparison": comparison,
            "records": len(frame),
            "reference_ap": part.loc[
                reference,
                "average_precision"
            ],
            "comparison_ap": part.loc[
                comparison,
                "average_precision"
            ],
            "ap_gain": (
                part.loc[
                    comparison,
                    "average_precision"
                ]
                - part.loc[
                    reference,
                    "average_precision"
                ]
            ),
            "auroc_gain": (
                part.loc[comparison, "auroc"]
                - part.loc[reference, "auroc"]
            ),
            "mean_absolute_score_change": float(
                np.abs(
                    frame[f"{comparison}_probability"]
                    - frame[f"{reference}_probability"]
                ).mean()
            ),
            "analysis_role": "EXPLORATORY"
        })

comparisons = pd.DataFrame(
    comparison_rows
)

pooled_metrics = metrics.loc[
    metrics["scope"].eq("POOLED")
].set_index("estimator")

check(
    "Original pooled E03 average precision reproduced",
    np.isclose(
        pooled_metrics.loc["E03", "average_precision"],
        0.976805,
        atol=5e-7,
        rtol=0
    )
)

check(
    "Original pooled E04 average precision reproduced",
    np.isclose(
        pooled_metrics.loc["E04", "average_precision"],
        0.976271,
        atol=5e-7,
        rtol=0
    )
)


# ============================================================
# 10. Paired cluster bootstrap
# ============================================================

print("\nRunning exploratory paired cluster bootstrap...")

rng = np.random.default_rng(
    BOOTSTRAP_SEED
)

y = data[TARGET].to_numpy(dtype=int)

group_codes, unique_groups = pd.factorize(
    data["leakage_group"],
    sort=True
)

group_count = len(unique_groups)

group_folds = (
    data[["leakage_group", "outer_fold"]]
    .drop_duplicates()
    .set_index("leakage_group")
    .loc[unique_groups, "outer_fold"]
    .to_numpy()
)

fold_groups = {
    fold: np.flatnonzero(
        group_folds == fold
    )
    for fold in FOLDS
}

scope_masks = {
    "POOLED": np.ones(len(data), dtype=bool),
    "NONEMPTY": (
        ~data["empty_prediction"]
    ).to_numpy(dtype=bool)
}


def prepare_ap(scores, mask):

    indices = np.flatnonzero(mask)

    order = np.argsort(
        -scores[indices],
        kind="stable"
    )

    indices = indices[order]

    sorted_scores = scores[indices]

    ends = np.flatnonzero(
        np.r_[
            sorted_scores[:-1]
            != sorted_scores[1:],
            True
        ]
    )

    return indices, ends


def weighted_ap(prepared, weights):

    indices, ends = prepared

    w = weights[indices]

    positive = w * y[indices]

    total_positive = positive.sum()

    total_negative = (
        w.sum() - total_positive
    )

    if (
        total_positive == 0
        or total_negative == 0
    ):
        return np.nan

    tp = np.cumsum(
        positive
    )[ends]

    total = np.cumsum(
        w
    )[ends]

    precision = np.divide(
        tp,
        total,
        out=np.zeros_like(tp, dtype=float),
        where=total > 0
    )

    recall_increment = np.diff(
        np.r_[0, tp]
    ) / total_positive

    return float(
        np.sum(
            precision * recall_increment
        )
    )


prepared = {}

for scope, mask in scope_masks.items():

    for identity in MODELS:

        scores = data[
            f"{identity}_probability"
        ].to_numpy(dtype=float)

        prepared[(scope, identity)] = prepare_ap(
            scores,
            mask
        )

        check(
            f"Bootstrap AP implementation: {scope}/{identity}",
            np.isclose(
                weighted_ap(
                    prepared[(scope, identity)],
                    np.ones(len(data), dtype=int)
                ),
                average_precision_score(
                    y[mask],
                    scores[mask]
                ),
                atol=1e-12,
                rtol=0
            )
        )

bootstrap_comparisons = [
    ("E03", "E04"),
    ("E03", "E07"),
    ("E04", "E07")
]

draws = {
    (scope, reference, comparison): []
    for scope in scope_masks
    for reference, comparison in bootstrap_comparisons
}

for replicate in range(BOOTSTRAP_REPLICATES):

    group_weights = np.zeros(
        group_count,
        dtype=int
    )

    for fold, available in fold_groups.items():

        sampled = rng.choice(
            available,
            size=len(available),
            replace=True
        )

        group_weights += np.bincount(
            sampled,
            minlength=group_count
        )

    weights = group_weights[group_codes]

    for scope in scope_masks:

        estimates = {
            identity: weighted_ap(
                prepared[(scope, identity)],
                weights
            )
            for identity in MODELS
        }

        for reference, comparison in bootstrap_comparisons:

            draws[
                (scope, reference, comparison)
            ].append(
                estimates[comparison]
                - estimates[reference]
            )

    if (replicate + 1) % 2000 == 0:

        print(
            f"Bootstrap: {replicate + 1}"
            f"/{BOOTSTRAP_REPLICATES}"
        )


bootstrap_rows = []

for (
    scope,
    reference,
    comparison
), values in draws.items():

    values = np.asarray(
        values,
        dtype=float
    )

    valid = values[
        np.isfinite(values)
    ]

    fraction = len(valid) / BOOTSTRAP_REPLICATES

    available = fraction >= 0.95

    match = comparisons.loc[
        comparisons["scope"].eq(scope)
        & comparisons["reference"].eq(reference)
        & comparisons["comparison"].eq(comparison)
    ]

    check(
        f"Unique bootstrap comparison: {scope}/{reference}/{comparison}",
        len(match) == 1
    )

    bootstrap_rows.append({
        "scope": scope,
        "reference": reference,
        "comparison": comparison,
        "point_estimate": float(
            match["ap_gain"].iloc[0]
        ),
        "requested_replicates": BOOTSTRAP_REPLICATES,
        "valid_replicates": len(valid),
        "undefined_replicates": (
            BOOTSTRAP_REPLICATES - len(valid)
        ),
        "valid_fraction": fraction,
        "ci95_lower": (
            float(np.quantile(valid, 0.025))
            if available else np.nan
        ),
        "ci95_upper": (
            float(np.quantile(valid, 0.975))
            if available else np.nan
        ),
        "interval_available": available,
        "multiplicity_adjusted": False,
        "analysis_role": "EXPLORATORY"
    })

bootstrap = pd.DataFrame(bootstrap_rows)


# ============================================================
# 11. Publication figures
# ============================================================

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white"
})

colors = {
    "E03": "#64748b",
    "E04": "#2563eb",
    "E07": "#d97706"
}

fig, axes = plt.subplots(
    1,
    2,
    figsize=(11, 4.5)
)

for ax, scope, title in zip(
    axes,
    ["POOLED", "NONEMPTY"],
    ["All requirements", "Nonempty predictions"]
):

    part = metrics.loc[
        metrics["scope"].eq(scope)
    ].set_index("estimator").loc[MODELS]

    positions = np.arange(len(MODELS))

    values = part[
        "average_precision"
    ].to_numpy()

    bars = ax.bar(
        positions,
        values,
        color=[
            colors[identity]
            for identity in MODELS
        ],
        width=0.60
    )

    baseline = float(
        part["error_prevalence"].iloc[0]
    )

    ax.axhline(
        baseline,
        color="#475569",
        linestyle="--",
        linewidth=1,
        label="Error prevalence"
    )

    for bar, value in zip(bars, values):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.018,
            f"{value:.4f}",
            ha="center",
            fontsize=10
        )

    ax.set_xticks(
        positions,
        ["E03", "E04", "E07\nOracle"]
    )

    ax.set_ylim(0, 1.10)

    ax.set_title(
        f"{title}\n"
        f"n = {int(part['records'].iloc[0]):,}"
    )

    ax.set_ylabel("Average precision")

    ax.legend(
        frameon=False,
        loc="upper right"
    )

fig.suptitle(
    "Predicted versus annotated defect information"
)

fig.tight_layout()

save_figure(
    fig,
    "03_01_oracle_error_detection_performance"
)


fig, ax = plt.subplots(
    figsize=(8, 5)
)

plot_data = bootstrap.reset_index(
    drop=True
)

positions = np.arange(len(plot_data))

for i, row in plot_data.iterrows():

    if row["interval_available"]:

        ax.plot(
            [
                row["ci95_lower"],
                row["ci95_upper"]
            ],
            [i, i],
            color="#64748b",
            linewidth=2
        )

    ax.scatter(
        row["point_estimate"],
        i,
        color=colors[row["comparison"]],
        s=45,
        zorder=3
    )

ax.axvline(
    0,
    color="black",
    linestyle="--",
    linewidth=1
)

ax.set_yticks(
    positions,
    [
        f"{row.scope}: "
        f"{row.comparison} - {row.reference}"
        for row in plot_data.itertuples()
    ]
)

ax.invert_yaxis()

ax.set_xlabel(
    "Average precision difference (95% bootstrap CI)"
)

ax.set_title(
    "Exploratory incremental defect contribution"
)

fig.tight_layout()

save_figure(
    fig,
    "03_02_oracle_incremental_performance"
)


# ============================================================
# 12. Save isolated research artifacts
# ============================================================

save_csv(
    T / "03_oracle_performance_profiles.csv",
    metrics
)

save_csv(
    T / "03_oracle_incremental_comparisons.csv",
    comparisons
)

save_csv(
    T / "03_oracle_bootstrap_intervals.csv",
    bootstrap
)

save_csv(
    T / "03_score_reproduction_profiles.csv",
    pd.DataFrame(reproduction_profiles)
)

save_csv(
    T / "03_defect_coefficient_profiles.csv",
    pd.DataFrame(coefficient_profiles)
)

oracle_directory = V / "oracle_only"

oracle_directory.mkdir(
    parents=True,
    exist_ok=True
)

save_csv(
    oracle_directory
    / "03_E07_exploratory_heldout_scores.csv",
    data
)

save_json(
    C / "03_gold_defect_oracle_contract.json",
    {
        "research_name": "DSHC",
        "phase": 11,
        "script": "03",
        "analysis_role": "EXPLORATORY",
        "primary_comparison": ["E03", "E04"],
        "oracle_estimator": "E07",
        "oracle_feature": GOLD_DEFECT,
        "oracle_operationally_eligible": False,
        "oracle_policy_selection_eligible": False,
        "original_models_reused": True,
        "additional_model_training": False,
        "original_primary_hypotheses_revised": False,
        "original_score_reproduction_required": True,
        "reproduction_tolerance": REPRODUCTION_TOLERANCE,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "confidence_level": 0.95,
        "bootstrap_unit": "leakage_group",
        "bootstrap_stratification": "outer_fold",
        "multiplicity_adjusted": False,
        "operational_gold_inputs_used": False,
        "fresh_confirmatory_evaluation": False
    }
)

# Verify inherited sources survived exploration unchanged.

for path, digest in SOURCES.items():

    check(
        f"Source preserved: {path}",
        sha256(ROOT / path) == digest
    )

check(
    "Original scientific closure preserved",
    sha256(CLOSURE) == EXPECTED_CLOSURE_HASH
)

check(
    "Original prediction manifest preserved",
    sha256(PREDICTION_MANIFEST)
    == EXPECTED_PREDICTION_HASH
)

check(
    "Original outcome manifest preserved",
    sha256(OUTCOME_MANIFEST)
    == EXPECTED_OUTCOME_HASH
)

check(
    "All matched reproductions passed",
    len(reproduction_profiles) == 6
)

save_csv(
    V / "03_oracle_validation_checks.csv",
    pd.DataFrame(CHECKS)
)

summary = metrics.loc[
    metrics["scope"].isin(
        ["POOLED", "NONEMPTY"]
    )
]

report = (
    "# Phase 11.03 | Gold Defect Oracle Evaluation\n\n"
    "Exploratory evaluation of the original "
    "development-trained E07 oracle.\n\n"
    "Original Phase 10 conclusions are preserved. "
    "Gold annotations are unavailable as operational "
    "prediction inputs.\n\n"
    "## Performance\n\n"
    "```\n"
    + summary.to_string(index=False)
    + "\n```\n\n"
    "## Paired exploratory bootstrap\n\n"
    "```\n"
    + bootstrap.to_string(index=False)
    + "\n```\n\n"
    "E07 is a diagnostic oracle, not a guaranteed "
    "performance upper bound. The confidence intervals "
    "are exploratory and do not capture full model "
    "retraining variability.\n"
)

report_path = (
    R / "03_gold_defect_oracle_evaluation.md"
)

report_path.write_text(report)

SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 11,
    "script": "03",
    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),
    "analysis_role": "EXPLORATORY",
    "heldout_requirements": len(data),
    "leakage_components": group_count,
    "oracle_models_reused": 3,
    "operational_models_reused": 6,
    "locked_score_reproductions": 6,
    "performance_profiles": len(metrics),
    "paired_comparisons": len(comparisons),
    "bootstrap_profiles": len(bootstrap),
    "bootstrap_replicates": BOOTSTRAP_REPLICATES,
    "figures_generated": 2,
    "additional_model_training": False,
    "oracle_operationally_eligible": False,
    "original_phase10_preserved": True,
    "primary_hypotheses_revised": False,
    "frozen_artifacts_modified": False,
    "validation_checks": len(CHECKS),
    "failed_validation_checks": sum(
        not item["passed"]
        for item in CHECKS
    ),
    "execution_seconds": perf_counter() - START,
    "source_artifacts": SOURCES,
    "exported_artifacts": [
        {
            "path": relative(path),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]
}

manifest_path = (
    V / "03_gold_defect_oracle_manifest.json"
)

manifest_path.write_text(
    json.dumps(
        manifest,
        indent=2
    ) + "\n"
)


# ============================================================
# 13. Final terminal summary
# ============================================================

print("\n" + "=" * 72)
print("03 | FINAL GOLD DEFECT ORACLE SUMMARY")
print("=" * 72)

print(
    "Held-out requirements          :",
    len(data)
)

print(
    "Nonempty predictions           :",
    int((~data["empty_prediction"]).sum())
)

print("Original oracle models reused  : 3/3")
print("Locked score reproductions     : 6/6")

print(
    "Maximum reproduction difference:",
    f"{max(row['maximum_absolute_difference'] for row in reproduction_profiles):.3e}"
)

print(
    "Performance profiles           :",
    len(metrics)
)

print(
    "Paired comparison profiles     :",
    len(comparisons)
)

print(
    "Bootstrap replicates           :",
    BOOTSTRAP_REPLICATES
)

print("Publication figures            : 2")

print(
    "Validation checks              :",
    len(CHECKS)
)

print(
    "Failed validation checks       :",
    manifest["failed_validation_checks"]
)

print("\nORACLE ERROR DETECTION PERFORMANCE")

print(
    summary[
        [
            "scope",
            "estimator",
            "records",
            "error_prevalence",
            "average_precision",
            "auroc",
            "brier_score"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nPAIRED EXPLORATORY AP DIFFERENCES")

print(
    bootstrap[
        [
            "scope",
            "reference",
            "comparison",
            "point_estimate",
            "ci95_lower",
            "ci95_upper",
            "valid_replicates"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nDEFECT COEFFICIENT PROFILES")

print(
    pd.DataFrame(
        coefficient_profiles
    ).to_string(index=False)
)

print("\nRESEARCH STATUS")

print("Gold defect oracle evaluation : COMPLETED")
print("Original E07 models           : REUSED")
print("Operational score reproduction: PASS")
print("Oracle operational eligibility: PROHIBITED")
print("Research role                 : EXPLORATORY")
print("Original Phase 10 conclusions : PRESERVED")
print("Additional model training     : NO")
print("Frozen artifacts modified     : NO")

print("\nManifest checksum:")
print(sha256(manifest_path))

print("\n" + "=" * 72)
print("03 | GOLD DEFECT ORACLE EVALUATION COMPLETED")
print("=" * 72)
