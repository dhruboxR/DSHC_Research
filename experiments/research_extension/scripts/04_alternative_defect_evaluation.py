from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

import hashlib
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
# 04 | ALTERNATIVE DEFECT EVALUATION
# ============================================================

ROOT = Path.cwd()

WORK = ROOT / "experiments/research_extension"
BASE = ROOT / "experiments/baselines"
ERROR = ROOT / "experiments/error_prediction"
IND = ROOT / "experiments/independent_evaluation"

FREEZE = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

OUT = WORK / "outputs"

T = OUT / "tables"
F = OUT / "figures"
V = OUT / "validated"
R = OUT / "reports"
P = OUT / "predictions"
C = WORK / "configs"
M = WORK / "models/alternative_defects"

for directory in [T, F, V, R, P, C, M]:
    directory.mkdir(parents=True, exist_ok=True)

FOLDS = {
    1: (860, 562),
    2: (934, 507),
    3: (779, 657)
}

META = [
    "outer_fold",
    "crossfit_fold",
    "requirementID",
    "projectID",
    "leakage_group"
]

IDS = [
    "requirementID",
    "projectID",
    "leakage_group"
]

TARGET = "child_exact_set_error"

DEFECTS = [
    "non_conformance",
    "non_singularity",
    "ambiguity_cue_present"
]

DEFECT_FEATURES = {
    defect: f"predicted_{defect}_probability"
    for defect in DEFECTS
}

CONFIGS = {
    "X04_NS": ["non_singularity"],
    "X04_AC": ["ambiguity_cue_present"],
    "X04_ALL": DEFECTS
}

MODELS = [
    "E03",
    "E04",
    *CONFIGS
]

REPLICATES = 10000
SEED = 2026
TOLERANCE = 1e-10

CHECKS = []
SOURCES = {}
SAVED = []

START = perf_counter()

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("04 | ALTERNATIVE DEFECT EVALUATION")
print("=" * 72)


# ============================================================
# 1. Integrity utilities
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


def resolve(path):

    path = Path(path)

    if not path.is_absolute():
        path = ROOT / path

    return path.resolve()


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed
    })

    if not passed:
        raise RuntimeError(name)


def read_json(path):

    return json.loads(Path(path).read_text())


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

    path = resolve(path)

    check(
        f"Source exists: {relative(path)}",
        path.is_file()
    )

    SOURCES[relative(path)] = sha256(path)

    return path


def save_csv(path, frame):

    frame.to_csv(path, index=False)
    SAVED.append(path)


def save_json(path, document):

    path.write_text(
        json.dumps(document, indent=2) + "\n"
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


def inventory_from(document):

    inventory = {}

    def walk(value):

        if isinstance(value, dict):

            if (
                isinstance(value.get("path"), str)
                and isinstance(value.get("sha256"), str)
            ):

                inventory[
                    resolve(value["path"])
                ] = value["sha256"]

            for key, item in value.items():

                if (
                    isinstance(item, str)
                    and len(item) == 64
                    and key.startswith(
                        ("experiments/", "dataset/", "/")
                    )
                ):

                    inventory[resolve(key)] = item

                elif isinstance(item, (dict, list)):

                    walk(item)

        elif isinstance(value, list):

            for item in value:
                walk(item)

    walk(document)

    return inventory


def verify_manifest(path, expected=None):

    register(path)

    if expected is not None:

        check(
            f"Manifest checksum: {path.name}",
            sha256(path) == expected
        )

    document = read_json(path)

    inventory = inventory_from(document)

    check(
        f"Manifest inventory available: {path.name}",
        len(inventory) > 0
    )

    for artifact, digest in inventory.items():

        check(
            f"Artifact verified: {relative(artifact)}",
            artifact.is_file()
            and sha256(artifact) == digest
        )

    return inventory


def verify_registered(path, inventories):

    path = resolve(path)

    digests = {
        inventory[path]
        for inventory in inventories
        if path in inventory
    }

    check(
        f"Registered artifact: {relative(path)}",
        len(digests) == 1
    )

    check(
        f"Registered checksum: {relative(path)}",
        path.is_file()
        and sha256(path) == next(iter(digests))
    )

    return register(path)


def unique_path(directory, pattern):

    paths = list(directory.rglob(pattern))

    check(
        f"Unique source: {pattern}",
        len(paths) == 1
    )

    return paths[0]


# ============================================================
# 2. Verify inherited research
# ============================================================

closure = IND / (
    "outputs/validated/"
    "phase10_06_scientific_closure_manifest.json"
)

prediction_manifest = IND / (
    "outputs/validated/"
    "phase10_outer_test_prediction_manifest.json"
)

outcome_manifest = IND / (
    "outputs/validated/"
    "phase10_outer_test_outcome_manifest.json"
)

previous_manifest = (
    V / "03_gold_defect_oracle_manifest.json"
)

closure_inventory = verify_manifest(
    closure,
    "2968afebc1fc318c4548d101d42b08ccb"
    "3bdffc7a6bae5338d262a3a16699e12"
)

prediction_inventory = verify_manifest(
    prediction_manifest,
    "44fb3cccfa406f029fdd96ee48fff15087"
    "eabaf30bce22934f8887d0f7779c73"
)

outcome_inventory = verify_manifest(
    outcome_manifest,
    "8d3c22852df6bc20e9a4c7aa4f54bd84c"
    "3a67024c0df1364170f166d4a557f61"
)

previous_inventory = verify_manifest(
    previous_manifest,
    "adec8d2f904cbf6197070918a9c4dd04cd"
    "8da2bf58922610f4221367662976ff"
)

defect_inventory = verify_manifest(
    BASE / "outputs/validated/"
    "05_defect_baselines_manifest.json"
)

training_manifest = unique_path(
    ERROR / "outputs/validated",
    "01*manifest.json"
)

training_inventory = verify_manifest(
    training_manifest
)

primary_manifest = unique_path(
    ERROR / "outputs/validated",
    "04*manifest.json"
)

primary_inventory = verify_manifest(
    primary_manifest
)

inventories = [
    closure_inventory,
    prediction_inventory,
    outcome_inventory,
    previous_inventory,
    defect_inventory,
    training_inventory,
    primary_inventory
]

print("Inherited research integrity: PASS")


# ============================================================
# 3. Recover original feature and estimator utilities
# ============================================================

sys.path.insert(0, str(BASE / "scripts"))
sys.path.insert(0, str(ERROR / "scripts"))

for path in [
    BASE / "scripts/dshc_operational_features.py",
    BASE / "scripts/dshc_canonical_features.py",
    ERROR / "scripts/dshc_error_estimator.py"
]:

    verify_registered(path, inventories)

from dshc_operational_features import build_features
from dshc_canonical_features import canonicalize
from dshc_error_estimator import ErrorEstimator

contract_path = (
    BASE / "configs/13A_canonical_feature_contract.json"
)

verify_registered(contract_path, inventories)

contract = read_json(contract_path)

E03_COLUMNS = list(
    contract["feature_columns"]["E03"]
)

E04_COLUMNS = list(
    contract["feature_columns"]["E04"]
)

check(
    "Original feature dimensions",
    len(E03_COLUMNS) == 155
    and len(E04_COLUMNS) == 156
)

check(
    "Original non-conformance specification",
    E04_COLUMNS
    == E03_COLUMNS + [
        DEFECT_FEATURES["non_conformance"]
    ]
)

FEATURE_COLUMNS = {
    "E03": E03_COLUMNS,
    "E04": E04_COLUMNS
}

for identity, defects in CONFIGS.items():

    FEATURE_COLUMNS[identity] = (
        E03_COLUMNS + [
            DEFECT_FEATURES[d]
            for d in defects
        ]
    )

    check(
        f"{identity}: no gold inputs",
        not any(
            name.startswith("gold_")
            for name in FEATURE_COLUMNS[identity]
        )
    )


# ============================================================
# 4. Recover development OOF defect scores
# ============================================================

oof_path = (
    BASE
    / "outputs/predictions/"
    / "05_defect_development_oof_predictions.csv"
)

verify_registered(
    oof_path,
    [defect_inventory]
)

oof = read_csv(oof_path)

oof = oof.loc[
    oof["model_id"].eq("D02")
    & oof["population"].eq("primary")
    & oof["target"].isin(DEFECTS)
].copy()

check(
    "Development OOF defect score count",
    len(oof) == 2573 * 3
)

check(
    "Development OOF identities unique",
    not oof.duplicated(
        META + ["target"]
    ).any()
)

check(
    "OOF probabilities valid",
    np.isfinite(oof["probability"]).all()
    and oof["probability"].between(0, 1).all()
)

print(
    "Recovered development defect scores:",
    len(oof)
)


def align_frame(frame, reference, keys):

    check(
        "Alignment source identities unique",
        not frame.duplicated(keys).any()
    )

    wanted = pd.MultiIndex.from_frame(
        reference[keys]
    )

    aligned = (
        frame.set_index(keys, drop=False)
        .loc[wanted]
        .reset_index(drop=True)
    )

    check(
        "Aligned identities match reference",
        aligned[keys].equals(
            reference[keys].reset_index(drop=True)
        )
    )

    return aligned


def recover_supervision(fold, reference):

    candidates = []

    for path in training_inventory:

        if path.suffix != ".csv":
            continue

        columns = read_csv(
            path,
            nrows=0
        ).columns.tolist()

        if not set(
            META + [TARGET]
        ).issubset(columns):

            continue

        frame = read_csv(
            path,
            usecols=META + [TARGET]
        )

        frame = frame.loc[
            frame["outer_fold"].eq(fold)
        ].copy()

        if len(frame) != len(reference):
            continue

        if set(
            frame["requirementID"]
        ) != set(reference["requirementID"]):

            continue

        frame = align_frame(
            frame,
            reference,
            META
        )

        candidates.append((path, frame))

    check(
        f"Fold {fold}: development supervision recovered",
        len(candidates) >= 1
    )

    reference_y = candidates[0][1][TARGET]

    for path, frame in candidates:

        register(path)

        check(
            f"Fold {fold}: equivalent supervision",
            reference_y.equals(frame[TARGET])
        )

    return reference_y.to_numpy(dtype=int)


# ============================================================
# 5. Development-only error estimator training
# ============================================================

save_json(
    C / "04_alternative_defect_contract.json",
    {
        "research_name": "DSHC",
        "phase": 11,
        "script": "04",
        "research_role": "EXPLORATORY",
        "new_estimators": CONFIGS,
        "feature_columns": FEATURE_COLUMNS,
        "training_role": "development_oof",
        "defect_predictor": "D02",
        "planned_new_error_estimator_fits": 9,
        "new_defect_predictor_fits": 0,
        "hyperparameter_search": False,
        "gold_operational_inputs": False,
        "primary_comparison_changed": False,
        "bootstrap_replicates": REPLICATES,
        "bootstrap_seed": SEED
    }
)

new_models = {}
original_models = {}
training_metadata = {}

fit_profiles = []
coefficients = []

for fold, (n_train, n_test) in FOLDS.items():

    e03_path = (
        ERROR / "outputs/validated"
        / f"fold_{fold}"
        / "01_E03_training_features.csv"
    )

    e04_path = (
        ERROR / "outputs/validated"
        / f"fold_{fold}"
        / "01_E04_training_features.csv"
    )

    for path in [e03_path, e04_path]:

        verify_registered(
            path,
            inventories
        )

    e03 = read_csv(e03_path)
    e04 = read_csv(e04_path)

    check(
        f"Fold {fold}: training row count",
        len(e03) == n_train
        and len(e04) == n_train
    )

    check(
        f"Fold {fold}: E03 training schema",
        e03.columns.tolist()
        == META + E03_COLUMNS
    )

    check(
        f"Fold {fold}: E04 training schema",
        e04.columns.tolist()
        == META + E04_COLUMNS
    )

    check(
        f"Fold {fold}: training identities",
        e03["outer_fold"].eq(fold).all()
        and e03["requirementID"].is_unique
    )

    e04 = align_frame(
        e04,
        e03,
        META
    )

    check(
        f"Fold {fold}: shared development features",
        np.array_equal(
            e03[E03_COLUMNS].to_numpy(),
            e04[E03_COLUMNS].to_numpy()
        )
    )

    training_metadata[fold] = e03[META].copy()

    y = recover_supervision(
        fold,
        e03
    )

    check(
        f"Fold {fold}: binary development supervision",
        np.isin(y, [0, 1]).all()
        and len(np.unique(y)) == 2
    )

    probabilities = {}

    for defect in DEFECTS:

        part = oof.loc[
            oof["outer_fold"].eq(fold)
            & oof["target"].eq(defect)
        ].copy()

        check(
            f"Fold {fold}/{defect}: OOF support",
            len(part) == n_train
        )

        part = align_frame(
            part,
            e03,
            META
        )

        probabilities[defect] = (
            part["probability"].to_numpy(dtype=float)
        )

    check(
        f"Fold {fold}: original defect OOF reproduction",
        np.allclose(
            probabilities["non_conformance"],
            e04[
                DEFECT_FEATURES["non_conformance"]
            ].to_numpy(dtype=float),
            atol=TOLERANCE,
            rtol=0
        )
    )

    for identity in ["E03", "E04"]:

        path = (
            ERROR / "models" / identity
            / f"04_{identity}_outer_{fold:02d}.joblib"
        )

        verify_registered(path, inventories)

        estimator = joblib.load(path)

        check(
            f"Fold {fold}/{identity}: original model identity",
            estimator.estimator_id == identity
            and estimator.outer_fold == fold
            and estimator.fitted
            and not estimator.oracle_only
            and estimator.feature_columns
            == FEATURE_COLUMNS[identity]
        )

        original_models[(fold, identity)] = estimator

    reference_model = original_models[
        (fold, "E03")
    ]

    for identity, defects in CONFIGS.items():

        x = e03[E03_COLUMNS].copy()

        for defect in defects:

            x[DEFECT_FEATURES[defect]] = (
                probabilities[defect]
            )

        check(
            f"Fold {fold}/{identity}: feature schema",
            x.columns.tolist()
            == FEATURE_COLUMNS[identity]
        )

        check(
            f"Fold {fold}/{identity}: finite features",
            np.isfinite(
                x.to_numpy(dtype=float)
            ).all()
        )

        estimator = ErrorEstimator(
            estimator_id=identity,
            feature_columns=FEATURE_COLUMNS[identity],
            outer_fold=fold,
            oracle_only=False
        )

        estimator.fit(
            features=x,
            outcome=y,
            role="development_oof",
            outer_fold=fold
        )

        check(
            f"Fold {fold}/{identity}: estimator fitted",
            estimator.fitted
            and estimator.fit_status == "FITTED"
        )

        check(
            f"Fold {fold}/{identity}: matched logistic configuration",
            estimator.model.get_params()
            == reference_model.model.get_params()
        )

        check(
            f"Fold {fold}/{identity}: development fitting count",
            estimator.profile["records"] == n_train
        )

        path = (
            M / identity
            / f"04_{identity}_outer_{fold:02d}.joblib"
        )

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        joblib.dump(estimator, path)

        SAVED.append(path)

        restored = joblib.load(path)

        original_scores = estimator.predict_proba(
            x,
            role="development_fit_diagnostic",
            outer_fold=fold
        )

        restored_scores = restored.predict_proba(
            x,
            role="development_fit_diagnostic",
            outer_fold=fold
        )

        check(
            f"Fold {fold}/{identity}: serialization reproduction",
            np.array_equal(
                original_scores,
                restored_scores
            )
        )

        new_models[(fold, identity)] = restored

        fit_profiles.append({
            "outer_fold": fold,
            "estimator": identity,
            "training_records": n_train,
            "training_errors": int(y.sum()),
            "feature_dimensions": x.shape[1],
            "fit_status": estimator.fit_status,
            "training_role": "development_oof"
        })

        for index, name in enumerate(
            estimator.feature_columns
        ):

            if name in DEFECT_FEATURES.values():

                coefficients.append({
                    "outer_fold": fold,
                    "estimator": identity,
                    "feature": name,
                    "standardized_coefficient": float(
                        estimator.model.coef_[0, index]
                    )
                })

        print(
            f"Training {identity}/fold {fold}: PASS"
        )

check(
    "Nine planned new estimators fitted",
    len(new_models) == 9
)

print("\nDevelopment-only training completed.")


# ============================================================
# 6. Recover frozen operational inputs
# ============================================================

taxonomy_path = unique_path(
    FREEZE,
    "03_hierarchical_taxonomy.json"
)

definition_path = unique_path(
    FREEZE,
    "07_text_feature_definition.json"
)

linguistic_path = unique_path(
    FREEZE,
    "07_primary_text_control_features.csv"
)

for path in [
    taxonomy_path,
    definition_path,
    linguistic_path
]:

    verify_registered(path, inventories)

taxonomy = read_json(taxonomy_path)

target_names = (
    taxonomy["parent_target_columns"]
    + taxonomy["child_target_columns"]
)

linguistic_names = read_json(
    definition_path
)["feature_columns"]

linguistic = read_csv(
    linguistic_path
).set_index("requirementID")

check(
    "Frozen linguistic population",
    len(linguistic) == 1726
    and linguistic.index.is_unique
)

# Determine held-out text source from the frozen primary
# population and verified requirement identities.

text_candidates = []

for path in FREEZE.rglob("*primary*.csv"):

    columns = read_csv(
        path,
        nrows=0
    ).columns.tolist()

    required = [
        "requirementID",
        "projectID",
        "requirementText"
    ]

    if not set(required).issubset(columns):
        continue

    frame = read_csv(
        path,
        usecols=required,
        keep_default_na=False
    )

    if (
        len(frame) == 1726
        and frame["requirementID"].is_unique
        and set(frame["requirementID"])
        == set(linguistic.index)
    ):

        verify_registered(
            path,
            inventories
        )

        text_candidates.append(
            (
                path,
                frame.set_index("requirementID")
                .sort_index()
            )
        )

check(
    "Frozen primary text source located",
    len(text_candidates) >= 1
)

texts = text_candidates[0][1]

for path, frame in text_candidates:

    check(
        f"Equivalent text source: {path.name}",
        frame.equals(texts)
    )

check(
    "Primary operational text valid",
    texts["requirementText"]
    .str.strip().ne("").all()
)

print(
    "Frozen text source:",
    text_candidates[0][0].name
)


# ============================================================
# 7. Guarded numerical prediction
# ============================================================

def predict_error(estimator, x, fold):

    check(
        f"{estimator.estimator_id}/{fold}: model fold",
        estimator.outer_fold == fold
    )

    check(
        f"{estimator.estimator_id}/{fold}: schema",
        x.columns.tolist()
        == estimator.feature_columns
    )

    check(
        f"{estimator.estimator_id}/{fold}: gold excluded",
        not estimator.oracle_only
        and not any(
            name.startswith("gold_")
            for name in x.columns
        )
    )

    values = x.to_numpy(dtype=float)

    check(
        "Error inference features finite",
        np.isfinite(values).all()
    )

    z = estimator.scaler.transform(values)

    p = estimator.model.predict_proba(z)[:, 1]

    check(
        "Valid error probabilities",
        p.shape == (len(x),)
        and np.isfinite(p).all()
        and ((p >= 0) & (p <= 1)).all()
    )

    return p


def predict_defect(defect, fold, batch, metadata):

    path = (
        BASE / "models/D02"
        / f"05_D02_{defect}_outer_{fold:02d}_final.joblib"
    )

    verify_registered(
        path,
        [defect_inventory]
    )

    model = joblib.load(path)

    check(
        f"D02/{defect}/{fold}: model identity",
        model.model_id == "D02"
        and model.target == defect
        and model._fitted
    )

    for key in IDS:

        fitted = {
            str(value)
            for value in model.fit_metadata[key]
        }

        original_training = set(
            training_metadata[fold][key]
            .astype(str)
        )

        heldout = set(
            metadata[key].astype(str)
        )

        check(
            f"D02/{defect}/{fold}: training identity {key}",
            fitted == original_training
        )

        check(
            f"D02/{defect}/{fold}: test isolation {key}",
            fitted.isdisjoint(heldout)
        )

    if model.estimator is None:

        p = np.full(
            len(batch),
            model.prevalence,
            dtype=float
        )

    else:

        check(
            f"D02/{defect}/{fold}: class ordering",
            np.array_equal(
                model.estimator.classes_,
                [0, 1]
            )
        )

        x = model.transformer.estimator.transform(
            batch
        )

        p = model.estimator.predict_proba(x)[:, 1]

    check(
        f"D02/{defect}/{fold}: valid probabilities",
        p.shape == (len(batch),)
        and np.isfinite(p).all()
        and ((p >= 0) & (p <= 1)).all()
    )

    return p


# ============================================================
# 8. Held-out prediction before outcome evaluation
# ============================================================

print("\nStarting exploratory held-out predictions...")

prediction_frames = []
reproduction_profiles = []

profile_path = (
    T / "03_score_reproduction_profiles.csv"
)

verify_registered(
    profile_path,
    [previous_inventory]
)

profiles = read_csv(profile_path)

for fold, (n_train, n_test) in FOLDS.items():

    path = (
        IND / "outputs/predictions/locked"
        / f"test_outer_{fold:02d}_predictions.csv"
    )

    verify_registered(
        path,
        [prediction_inventory]
    )

    locked = read_csv(path)

    check(
        f"Fold {fold}: held-out identities",
        len(locked) == n_test
        and locked["outer_fold"].eq(fold).all()
        and locked["role"].eq("test").all()
        and locked["requirementID"].is_unique
    )

    for key in IDS:

        check(
            f"Fold {fold}: train/test isolation {key}",
            set(locked[key]).isdisjoint(
                training_metadata[fold][key]
            )
        )

    requirement_ids = locked[
        "requirementID"
    ].tolist()

    text_rows = texts.loc[requirement_ids]

    check(
        f"Fold {fold}: text project identity",
        text_rows["projectID"].tolist()
        == locked["projectID"].tolist()
    )

    batch = text_rows[
        "requirementText"
    ].tolist()

    defect_probabilities = {
        defect: predict_defect(
            defect,
            fold,
            batch,
            locked[IDS]
        )
        for defect in DEFECTS
    }

    difference = float(
        np.max(
            np.abs(
                defect_probabilities["non_conformance"]
                - locked["D02_probability"].to_numpy()
            )
        )
    )

    check(
        f"Fold {fold}: original D02 reproduction",
        difference <= TOLERANCE
    )

    reproduction_profiles.append({
        "outer_fold": fold,
        "model": "D02_NON_CONFORMANCE",
        "maximum_absolute_difference": difference
    })

    probabilities = locked[
        [f"prob__{name}" for name in target_names]
    ].to_numpy(dtype=float)

    trainable = locked[
        [f"trainable__{name}" for name in target_names]
    ].to_numpy(dtype=bool)

    prevalence = locked[
        [f"prevalence__{name}" for name in target_names]
    ].to_numpy(dtype=float)

    profile_format = profiles.loc[
        profiles["outer_fold"].eq(fold)
        & profiles["estimator"].eq("E03"),
        "profile_format"
    ].iloc[0]

    if profile_format == "LABEL_VECTOR":

        check(
            f"Fold {fold}: fixed training profiles",
            np.all(trainable == trainable[0])
            and np.all(prevalence == prevalence[0])
        )

        trainable = trainable[0]
        prevalence = prevalence[0]

    else:

        check(
            f"Fold {fold}: known profile format",
            profile_format == "RECORD_MATRIX"
        )

    linguistic_rows = linguistic.loc[
        requirement_ids
    ]

    if "projectID" in linguistic_rows.columns:

        check(
            f"Fold {fold}: linguistic project identity",
            linguistic_rows["projectID"].tolist()
            == locked["projectID"].tolist()
        )

    raw = build_features(
        probabilities=probabilities,
        trainable=trainable,
        prevalence=prevalence,
        linguistic=linguistic_rows[
            linguistic_names
        ].to_numpy(dtype=float),
        defect_probability=defect_probabilities[
            "non_conformance"
        ],
        target_names=target_names,
        linguistic_names=linguistic_names,
        parent_count=9
    )

    conventional = canonicalize(
        raw["E03"],
        E03_COLUMNS
    ).reset_index(drop=True)

    predicted_defect = canonicalize(
        raw["E04"],
        E04_COLUMNS
    ).reset_index(drop=True)

    check(
        f"Fold {fold}: matched reconstructed features",
        np.array_equal(
            conventional.to_numpy(),
            predicted_defect[
                E03_COLUMNS
            ].to_numpy()
        )
    )

    scores = {}

    for identity, x in [
        ("E03", conventional),
        ("E04", predicted_defect)
    ]:

        p = predict_error(
            original_models[(fold, identity)],
            x,
            fold
        )

        reference = locked[
            f"{identity}_probability"
        ].to_numpy(dtype=float)

        difference = float(
            np.max(np.abs(p - reference))
        )

        check(
            f"Fold {fold}: {identity} locked reproduction",
            difference <= TOLERANCE
        )

        reproduction_profiles.append({
            "outer_fold": fold,
            "model": identity,
            "maximum_absolute_difference": difference
        })

        scores[identity] = reference

    for identity, defects in CONFIGS.items():

        x = conventional.copy()

        for defect in defects:

            x[DEFECT_FEATURES[defect]] = (
                defect_probabilities[defect]
            )

        scores[identity] = predict_error(
            new_models[(fold, identity)],
            x,
            fold
        )

    result = locked[IDS].copy()

    result["outer_fold"] = fold

    child_columns = [
        column for column in locked.columns
        if column.startswith("pred__child__")
    ]

    check(
        f"Fold {fold}: child dimensions",
        len(child_columns) == 40
    )

    result["empty_prediction"] = (
        locked[child_columns]
        .sum(axis=1)
        .eq(0)
        .to_numpy()
    )

    for defect in DEFECTS:

        result[DEFECT_FEATURES[defect]] = (
            defect_probabilities[defect]
        )

    for identity in MODELS:

        result[f"{identity}_probability"] = (
            scores[identity]
        )

    result["analysis_role"] = "EXPLORATORY"

    output_path = (
        P / f"04_alternative_defects_outer_{fold:02d}.csv"
    )

    save_csv(
        output_path,
        result
    )

    prediction_frames.append(result)

    print(
        f"Outer fold {fold} | "
        "D02/E03/E04 reproduction=PASS | "
        "New estimators=PASS"
    )

predictions = pd.concat(
    prediction_frames,
    ignore_index=True
)

check(
    "Complete held-out prediction population",
    len(predictions) == 1726
    and predictions["requirementID"].is_unique
)

check(
    "Held-out predictions exclude gold outcomes",
    TARGET not in predictions
    and not any(
        name.startswith("gold_")
        for name in predictions.columns
    )
)

prediction_lock = (
    V / "04_alternative_defect_prediction_lock.json"
)

locked_paths = [
    P / f"04_alternative_defects_outer_{fold:02d}.csv"
    for fold in FOLDS
]

save_json(
    prediction_lock,
    {
        "status": "PREDICTIONS_LOCKED",
        "analysis_role": "EXPLORATORY",
        "records": 1726,
        "exported_artifacts": [
            {
                "path": relative(path),
                "sha256": sha256(path)
            }
            for path in locked_paths
        ]
    }
)

lock_hash = sha256(prediction_lock)

print("New exploratory predictions locked.")


# ============================================================
# 9. Outcome evaluation
# ============================================================

evaluated = []

for fold in FOLDS:

    path = (
        IND / "outputs/validated/outer_test"
        / f"test_outer_{fold:02d}_evaluation_supervision.csv"
    )

    verify_registered(
        path,
        [outcome_inventory]
    )

    outcome = read_csv(path)

    frame = predictions.loc[
        predictions["outer_fold"].eq(fold)
    ].reset_index(drop=True)

    outcome = align_frame(
        outcome,
        frame,
        ["outer_fold"] + IDS
    )

    frame[TARGET] = outcome[
        TARGET
    ].to_numpy(dtype=int)

    evaluated.append(frame)

data = pd.concat(
    evaluated,
    ignore_index=True
)

check(
    "Original held-out error count",
    data[TARGET].sum() == 1393
    and data[TARGET].isin([0, 1]).all()
)

check(
    "Original empty-prediction count",
    data["empty_prediction"].sum() == 1265
)

check(
    "Original leakage component count",
    data["leakage_group"].nunique() == 75
)

# Gold defects are used only for assessing defect prediction
# performance. They never enter the new error estimator inputs.

gold_path = unique_path(
    FREEZE,
    "03_primary_provisional_defect_targets.csv"
)

verify_registered(
    gold_path,
    inventories
)

gold = read_csv(gold_path)

gold = align_frame(
    gold,
    data,
    ["requirementID", "projectID"]
)

defect_profiles = []

for defect in DEFECTS:

    y = gold[defect].to_numpy(dtype=int)

    p = data[
        DEFECT_FEATURES[defect]
    ].to_numpy(dtype=float)

    check(
        f"{defect}: binary evaluation annotations",
        np.isin(y, [0, 1]).all()
        and len(np.unique(y)) == 2
    )

    defect_profiles.append({
        "defect": defect,
        "records": len(y),
        "positive_records": int(y.sum()),
        "prevalence": float(y.mean()),
        "average_precision": average_precision_score(y, p),
        "auroc": roc_auc_score(y, p),
        "brier_score": brier_score_loss(y, p)
    })

defect_profiles = pd.DataFrame(
    defect_profiles
)

scopes = {
    "POOLED": np.ones(len(data), dtype=bool),
    "NONEMPTY": (
        ~data["empty_prediction"]
    ).to_numpy(dtype=bool)
}

for fold in FOLDS:

    scopes[f"FOLD_{fold}"] = (
        data["outer_fold"].eq(fold)
    ).to_numpy(dtype=bool)

    scopes[f"FOLD_{fold}_NONEMPTY"] = (
        data["outer_fold"].eq(fold)
        & ~data["empty_prediction"]
    ).to_numpy(dtype=bool)

performance_rows = []

for scope, mask in scopes.items():

    frame = data.loc[mask]

    y = frame[TARGET].to_numpy(dtype=int)

    estimable = len(np.unique(y)) == 2

    for identity in MODELS:

        p = frame[
            f"{identity}_probability"
        ].to_numpy(dtype=float)

        performance_rows.append({
            "scope": scope,
            "estimator": identity,
            "records": len(frame),
            "error_records": int(y.sum()),
            "error_prevalence": float(y.mean()),
            "average_precision": (
                average_precision_score(y, p)
                if estimable else np.nan
            ),
            "auroc": (
                roc_auc_score(y, p)
                if estimable else np.nan
            ),
            "brier_score": brier_score_loss(y, p),
            "log_loss": log_loss(y, p, labels=[0, 1]),
            "analysis_role": "EXPLORATORY"
        })

performance = pd.DataFrame(
    performance_rows
)


# ============================================================
# 10. Matched exploratory comparisons
# ============================================================

comparisons = []

for scope in scopes:

    part = performance.loc[
        performance["scope"].eq(scope)
    ].set_index("estimator")

    for identity in CONFIGS:

        for reference in ["E03", "E04"]:

            comparisons.append({
                "scope": scope,
                "reference": reference,
                "comparison": identity,
                "records": int(
                    part.loc[identity, "records"]
                ),
                "ap_gain": (
                    part.loc[identity, "average_precision"]
                    - part.loc[reference, "average_precision"]
                ),
                "auroc_gain": (
                    part.loc[identity, "auroc"]
                    - part.loc[reference, "auroc"]
                ),
                "brier_score_change": (
                    part.loc[identity, "brier_score"]
                    - part.loc[reference, "brier_score"]
                ),
                "analysis_role": "EXPLORATORY"
            })

comparisons = pd.DataFrame(comparisons)


# ============================================================
# 11. Fold-stratified paired cluster bootstrap
# ============================================================

print("\nRunning paired exploratory bootstrap...")

y = data[TARGET].to_numpy(dtype=int)

group_codes, groups = pd.factorize(
    data["leakage_group"],
    sort=True
)

check(
    "Bootstrap components isolated by outer fold",
    data.groupby("leakage_group")[
        "outer_fold"
    ].nunique().eq(1).all()
)

group_folds = (
    data[["leakage_group", "outer_fold"]]
    .drop_duplicates()
    .set_index("leakage_group")
    .loc[groups, "outer_fold"]
    .to_numpy()
)

fold_groups = {
    fold: np.flatnonzero(group_folds == fold)
    for fold in FOLDS
}

bootstrap_scopes = ["POOLED", "NONEMPTY"]

prepared = {}


def prepare_ap(scores, mask):

    indices = np.flatnonzero(mask)

    indices = indices[
        np.argsort(
            -scores[indices],
            kind="stable"
        )
    ]

    values = scores[indices]

    ends = np.flatnonzero(
        np.r_[
            values[:-1] != values[1:],
            True
        ]
    )

    return indices, ends


def weighted_ap(item, weights):

    indices, ends = item

    w = weights[indices]

    positive = w * y[indices]

    positives = positive.sum()
    negatives = w.sum() - positives

    if positives == 0 or negatives == 0:
        return np.nan

    tp = np.cumsum(positive)[ends]
    total = np.cumsum(w)[ends]

    precision = np.divide(
        tp,
        total,
        out=np.zeros_like(tp, dtype=float),
        where=total > 0
    )

    return float(
        np.sum(
            precision
            * np.diff(np.r_[0, tp])
            / positives
        )
    )


for scope in bootstrap_scopes:

    for identity in MODELS:

        p = data[
            f"{identity}_probability"
        ].to_numpy(dtype=float)

        mask = scopes[scope]

        item = prepare_ap(p, mask)

        prepared[(scope, identity)] = item

        check(
            f"Bootstrap AP reproduction: {scope}/{identity}",
            np.isclose(
                weighted_ap(
                    item,
                    np.ones(len(data), dtype=int)
                ),
                average_precision_score(
                    y[mask],
                    p[mask]
                ),
                atol=1e-12,
                rtol=0
            )
        )

rng = np.random.default_rng(SEED)

draws = {
    (scope, reference, identity): []
    for scope in bootstrap_scopes
    for identity in CONFIGS
    for reference in ["E03", "E04"]
}

for replicate in range(REPLICATES):

    group_weights = np.zeros(
        len(groups),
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
            minlength=len(groups)
        )

    weights = group_weights[group_codes]

    for scope in bootstrap_scopes:

        estimates = {
            identity: weighted_ap(
                prepared[(scope, identity)],
                weights
            )
            for identity in MODELS
        }

        for identity in CONFIGS:

            for reference in ["E03", "E04"]:

                draws[
                    (scope, reference, identity)
                ].append(
                    estimates[identity]
                    - estimates[reference]
                )

    if (replicate + 1) % 2000 == 0:

        print(
            f"Bootstrap: {replicate + 1}/{REPLICATES}"
        )

interval_rows = []

for (
    scope,
    reference,
    identity
), values in draws.items():

    values = np.asarray(values)

    valid = values[np.isfinite(values)]

    fraction = len(valid) / REPLICATES

    available = fraction >= 0.95

    matched = comparisons.loc[
        comparisons["scope"].eq(scope)
        & comparisons["reference"].eq(reference)
        & comparisons["comparison"].eq(identity)
    ]

    check(
        f"Unique bootstrap comparison: {scope}/{reference}/{identity}",
        len(matched) == 1
    )

    interval_rows.append({
        "scope": scope,
        "reference": reference,
        "comparison": identity,
        "point_estimate": float(
            matched["ap_gain"].iloc[0]
        ),
        "ci95_lower": (
            float(np.quantile(valid, 0.025))
            if available else np.nan
        ),
        "ci95_upper": (
            float(np.quantile(valid, 0.975))
            if available else np.nan
        ),
        "valid_replicates": len(valid),
        "requested_replicates": REPLICATES,
        "valid_fraction": fraction,
        "interval_available": available,
        "multiplicity_adjusted": False,
        "analysis_role": "EXPLORATORY"
    })

intervals = pd.DataFrame(interval_rows)


# ============================================================
# 12. Publication figures
# ============================================================

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white"
})

colors = [
    "#64748b",
    "#2563eb",
    "#059669",
    "#d97706",
    "#7c3aed"
]

fig, ax = plt.subplots(
    figsize=(8, 4.5)
)

positions = np.arange(
    len(defect_profiles)
)

width = 0.32

ax.bar(
    positions - width / 2,
    defect_profiles["average_precision"],
    width,
    label="Average precision",
    color="#2563eb"
)

ax.bar(
    positions + width / 2,
    defect_profiles["auroc"],
    width,
    label="AUROC",
    color="#0f766e"
)

ax.set_xticks(
    positions,
    [
        "Non-conformance",
        "Non-singularity",
        "Ambiguity cues"
    ]
)

ax.set_ylim(0, 1.10)
ax.set_ylabel("Performance")
ax.set_title("Held-out defect prediction performance")
ax.legend(frameon=False)

fig.tight_layout()

save_figure(
    fig,
    "04_01_alternative_defect_prediction"
)


fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 4.8)
)

labels = [
    "E03",
    "E04",
    "NS",
    "AC",
    "ALL"
]

for ax, scope in zip(
    axes,
    bootstrap_scopes
):

    part = performance.loc[
        performance["scope"].eq(scope)
    ].set_index("estimator").loc[MODELS]

    positions = np.arange(len(MODELS))

    ax.bar(
        positions,
        part["average_precision"],
        color=colors
    )

    ax.axhline(
        part["error_prevalence"].iloc[0],
        color="#475569",
        linestyle="--",
        label="Error prevalence"
    )

    ax.set_xticks(
        positions,
        labels
    )

    ax.set_title(
        "All requirements"
        if scope == "POOLED"
        else "Nonempty predictions"
    )

    ax.set_ylim(0, 1.05)

    ax.set_ylabel("Average precision")

    ax.legend(frameon=False)

fig.suptitle(
    "Alternative defect-informed error estimators"
)

fig.tight_layout()

save_figure(
    fig,
    "04_02_alternative_error_detection"
)


fig, ax = plt.subplots(
    figsize=(8, 5)
)

part = intervals.loc[
    intervals["reference"].eq("E03")
].reset_index(drop=True)

for i, row in part.iterrows():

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
        color="#2563eb",
        s=40,
        zorder=3
    )

ax.axvline(
    0,
    linestyle="--",
    color="black"
)

ax.set_yticks(
    np.arange(len(part)),
    [
        f"{row.scope}: {row.comparison}"
        for row in part.itertuples()
    ]
)

ax.invert_yaxis()

ax.set_xlabel(
    "AP difference against E03 (95% exploratory CI)"
)

ax.set_title(
    "Incremental contribution of alternative defects"
)

fig.tight_layout()

save_figure(
    fig,
    "04_03_alternative_defect_increment"
)


# ============================================================
# 13. Export results and verify preservation
# ============================================================

save_csv(
    T / "04_defect_prediction_performance.csv",
    defect_profiles
)

save_csv(
    T / "04_error_detection_performance.csv",
    performance
)

save_csv(
    T / "04_matched_error_comparisons.csv",
    comparisons
)

save_csv(
    T / "04_bootstrap_intervals.csv",
    intervals
)

save_csv(
    T / "04_training_profiles.csv",
    pd.DataFrame(fit_profiles)
)

save_csv(
    T / "04_defect_coefficients.csv",
    pd.DataFrame(coefficients)
)

save_csv(
    T / "04_original_score_reproduction.csv",
    pd.DataFrame(reproduction_profiles)
)

save_csv(
    V / "04_alternative_defect_evaluation_scores.csv",
    data
)

check(
    "Nine original score reproductions",
    len(reproduction_profiles) == 9
)

check(
    "New prediction lock preserved",
    sha256(prediction_lock) == lock_hash
)

for item in read_json(
    prediction_lock
)["exported_artifacts"]:

    check(
        f"Prediction lock integrity: {item['path']}",
        sha256(resolve(item["path"]))
        == item["sha256"]
    )

for path, digest in SOURCES.items():

    check(
        f"Inherited source preserved: {path}",
        sha256(ROOT / path) == digest
    )

# Verify original research artifacts once more.

for artifact, digest in closure_inventory.items():

    check(
        f"Original closure preserved: {relative(artifact)}",
        sha256(artifact) == digest
    )

save_csv(
    V / "04_alternative_defect_validation_checks.csv",
    pd.DataFrame(CHECKS)
)

summary = performance.loc[
    performance["scope"].isin(
        ["POOLED", "NONEMPTY"]
    )
]

report_path = (
    R / "04_alternative_defect_evaluation.md"
)

report_path.write_text(
    "# Phase 11.04 | Alternative Defect Evaluation\n\n"
    "Development-only training of three exploratory "
    "alternative defect configurations across three folds.\n\n"
    "Original Phase 10 findings remain unchanged.\n\n"
    "## Defect prediction performance\n\n"
    "```\n"
    + defect_profiles.to_string(index=False)
    + "\n```\n\n"
    "## Error detection performance\n\n"
    "```\n"
    + summary.to_string(index=False)
    + "\n```\n\n"
    "## Exploratory paired bootstrap\n\n"
    "```\n"
    + intervals.to_string(index=False)
    + "\n```\n\n"
    "Intervals are conditional on existing fitted models, "
    "without multiplicity adjustment. The experiment was "
    "designed after the original test evaluation and "
    "requires fresh data for confirmatory claims.\n"
)

SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 11,
    "script": "04",
    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),
    "analysis_role": "EXPLORATORY",
    "original_defect_models_reused": 9,
    "original_error_estimators_reused": 6,
    "new_error_estimators_trained": 9,
    "new_defect_predictors_trained": 0,
    "development_slots": 2573,
    "heldout_requirements": len(data),
    "original_score_reproductions": 9,
    "performance_profiles": len(performance),
    "paired_comparisons": len(comparisons),
    "bootstrap_profiles": len(intervals),
    "bootstrap_replicates": REPLICATES,
    "figures_generated": 3,
    "primary_comparison_changed": False,
    "original_phase10_preserved": True,
    "frozen_artifacts_modified": False,
    "gold_operational_inputs_used": False,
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
    V / "04_alternative_defect_manifest.json"
)

manifest_path.write_text(
    json.dumps(manifest, indent=2) + "\n"
)


# ============================================================
# 14. Final terminal summary
# ============================================================

print("\n" + "=" * 72)
print("04 | FINAL ALTERNATIVE DEFECT SUMMARY")
print("=" * 72)

print("Original defect models reused  : 9")
print("Original error models reused   : 6")
print("New error estimators trained   : 9")
print("New defect predictors trained  : 0")
print("Development slots              : 2573")
print("Held-out requirements          : 1726")
print("Original score reproductions   : 9/9")

print(
    "Maximum reproduction difference:",
    f"{max(row['maximum_absolute_difference'] for row in reproduction_profiles):.3e}"
)

print(
    "Performance profiles           :",
    len(performance)
)

print(
    "Paired comparisons             :",
    len(comparisons)
)

print(
    "Bootstrap profiles             :",
    len(intervals)
)

print("Publication figures            : 3")

print(
    "Validation checks              :",
    len(CHECKS)
)

print(
    "Failed validation checks       :",
    manifest["failed_validation_checks"]
)

print("\nHELD-OUT DEFECT PREDICTION PERFORMANCE")

print(
    defect_profiles.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nERROR DETECTION PERFORMANCE")

print(
    summary[
        [
            "scope",
            "estimator",
            "records",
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
    intervals[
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

print("\nRESEARCH STATUS")
print("Alternative defect evaluation : COMPLETED")
print("Original defect models        : REUSED")
print("New error estimator training  : DEVELOPMENT ONLY")
print("Original Phase 10 conclusions : PRESERVED")
print("Research role                 : EXPLORATORY")
print("Gold operational inputs       : NONE")
print("Frozen artifacts modified     : NO")

print("\nManifest checksum:")
print(sha256(manifest_path))

print("\n" + "=" * 72)
print("04 | ALTERNATIVE DEFECT EVALUATION COMPLETED")
print("=" * 72)
