import argparse
import hashlib
import json
import time

from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.cwd().resolve()

EXT = ROOT / "experiments/research_extension"

ROB = ROOT / "experiments/robustness"

V = EXT / "outputs/validated"

T = EXT / "outputs/tables"

P = EXT / "outputs/predictions/action_risk"

M = EXT / "models/contextual_action_risk"

MANIFEST = (
    V / "08C_contextual_action_risk_training_manifest.json"
)

LOCK = (
    V / "08C_contextual_action_risk_training_lock.json"
)

CONFIGURATIONS = [
    "X06_U05",
    "X06_B05",
    "X06_UT",
    "X06_BT"
]

FOLDS = [1, 2, 3]

EXPECTED_RECORDS = {
    1: 860,
    2: 934,
    3: 779
}

MODELS = {

    "AR01": ("E03", "FINE"),

    "AR02": ("E03", "PARENT"),

    "AR03": ("E04", "FINE"),

    "AR04": ("E04", "PARENT")
}

META = [
    "requirementID",
    "projectID",
    "leakage_group",
    "outer_fold",
    "crossfit_fold",
    "configuration"
]

DTYPE = {
    "requirementID": str,
    "projectID": str,
    "leakage_group": str
}

MINIMUM_RECORDS = 50

MINIMUM_COMPONENTS = 10

ALPHA = 1.0

ROLE = "development_fit_diagnostic"

CHECKS = []

SOURCES = {}

SAVED = []

INVENTORIES = []


# ============================================================
# UTILITIES
# ============================================================

def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed
    })

    if not passed:
        raise RuntimeError(name)


def resolve(path):

    path = Path(path)

    if not path.is_absolute():

        path = ROOT / path

    return path.resolve()


def relative(path):

    return str(
        resolve(path).relative_to(ROOT)
    )


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for block in iter(

            lambda: handle.read(1024 * 1024),

            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def read_json(path):

    return json.loads(
        Path(path).read_text()
    )


def register(path, expected):

    path = resolve(path)

    check(
        f"Source exists: {relative(path)}",
        path.is_file()
    )

    actual = sha256(path)

    check(
        f"Source verified: {relative(path)}",
        actual == expected
    )

    SOURCES[relative(path)] = actual

    return path


def inventory_from(document):

    inventory = {}

    def add(path, digest):

        path = resolve(path)

        if path in inventory:

            check(
                f"Consistent checksum: {relative(path)}",

                inventory[path] == digest
            )

        inventory[path] = digest

    def walk(value):

        if isinstance(value, dict):

            if (

                isinstance(value.get("path"), str)

                and isinstance(
                    value.get("sha256"), str
                )
            ):

                add(
                    value["path"],
                    value["sha256"]
                )

            for key, item in value.items():

                if (

                    isinstance(item, str)

                    and len(item) == 64

                    and key.startswith(
                        ("experiments/", "dataset/")
                    )

                    and all(
                        c in "0123456789abcdef"
                        for c in item.lower()
                    )
                ):

                    add(key, item)

                elif isinstance(
                    item, (dict, list)
                ):

                    walk(item)

        elif isinstance(value, list):

            for item in value:

                walk(item)

    walk(document)

    return inventory


def load_manifest(path, expected):

    path = register(path, expected)

    document = read_json(path)

    inventory = inventory_from(
        document
    )

    check(
        f"Manifest inventory recovered: {path.name}",

        len(inventory) > 0
    )

    INVENTORIES.append(
        inventory
    )

    return document


def verified_source(path):

    path = resolve(path)

    expected = {

        inventory[path]

        for inventory in INVENTORIES

        if path in inventory
    }

    check(
        f"Unique registered checksum: {relative(path)}",

        len(expected) == 1
    )

    return register(

        path,

        next(iter(expected))
    )


def save_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open("x") as handle:

        json.dump(

            data,

            handle,

            indent=2,

            allow_nan=False
        )

        handle.write("\n")

    SAVED.append(path)


def save_csv(path, frame):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    frame.to_csv(

        path,

        index=False,

        mode="x"
    )

    SAVED.append(path)


def artifact(path):

    return {

        "path": relative(path),

        "sha256": sha256(path)
    }


def boolean(values):

    values = np.asarray(values)

    if values.dtype == bool:

        return values

    strings = np.char.lower(
        values.astype(str)
    )

    check(

        "Valid binary encoding",

        np.isin(

            strings,

            [
                "true", "false",
                "0", "1",
                "0.0", "1.0"
            ]

        ).all()
    )

    return np.isin(

        strings,

        ["true", "1", "1.0"]
    )


def model_path(configuration, fold, model_id):

    return (

        M / configuration / model_id

        / f"08C_{model_id}_outer_{fold:02d}.joblib"
    )


# ============================================================
# EXPLICIT DEVELOPMENT TRAINING APPROVAL
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(

    "--approve-development-training",

    action="store_true"
)

args = parser.parse_args()

if not args.approve_development_training:

    raise PermissionError(

        "Explicit development training approval required."
    )


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("08C | CONTEXTUAL ACTION-RISK MODEL TRAINING")
print("=" * 72)

started = time.perf_counter()

destinations = [

    MANIFEST,

    LOCK,

    T / "08C_contextual_action_risk_model_registry.csv",

    T / "08C_contextual_action_risk_training_profiles.csv",

    T / "08C_contextual_action_risk_coefficients.csv",

    T / "08C_contextual_action_risk_scaling_profiles.csv",

    T / "08C_contextual_action_risk_serialization.csv",

    P / "08C_contextual_action_risk_diagnostic_scores.csv",

    V / "08C_action_risk_training_validation_checks.csv"
]

for configuration in CONFIGURATIONS:

    for fold in FOLDS:

        for model_id in MODELS:

            destinations.append(

                model_path(

                    configuration,

                    fold,

                    model_id
                )
            )

for path in destinations:

    check(

        f"Output does not already exist: {relative(path)}",

        not path.exists()
    )


# ============================================================
# INHERITED RESEARCH PROVENANCE
# ============================================================

load_manifest(

    ROB / "outputs/validated/"
    "08A_robustness_action_risk_manifest.json",

    "295f52d8791abd58117f8bf0873c2446b"
    "8bbc39f4985529fcc08e89bdfd69414"
)

load_manifest(

    ROB / "outputs/validated/"
    "08_action_risk_protocol_manifest.json",

    "c3690284ee2d741752189e487514553b3"
    "5c809fea85867cf7281500b0c4543e3"
)

load_manifest(

    V / "07C_contextual_operational_features_manifest.json",

    "c3acfca1a929a27d36448ce139e2ac135"
    "b1a65a59e40d1e0b8f577f7b86c2e80"
)

load_manifest(

    V / "07C_contextual_feature_matrix_lock.json",

    "53c4dd41f0e1807562bfb7fdc26a824"
    "74de0efe17149ed87f0ec92f6ff06dd79"
)

load_manifest(

    V / "08B_contextual_hierarchical_loss_manifest.json",

    "1a85f8526601f05ebaa01918333edcc1"
    "c9cd710016c96435c29acce7457c7611"
)

supervision_lock = load_manifest(

    V / "08B_contextual_action_supervision_lock.json",

    "34f22ebc869007cd132982e272f3dcdec"
    "4cd42a18ef2061823f55bac6eea6942"
)

check(

    "Development supervision locked",

    supervision_lock["status"]
    == "ACTION_SUPERVISION_LOCKED"

    and supervision_lock["training_role"]
    == "development_oof"
)

check(

    "Original loss protocol preserved",

    supervision_lock["backoff_cost"] == 0.5

    and supervision_lock["minimum_records"]
    == MINIMUM_RECORDS

    and supervision_lock["minimum_components"]
    == MINIMUM_COMPONENTS
)

check(

    "Gold operational features prohibited",

    supervision_lock["gold_operational_features"]
    is False
)

print("Inherited action-risk protocol: PASS")
print("Contextual feature matrix lock: PASS")
print("Development supervision lock: PASS")


# ============================================================
# FEATURE SCHEMAS AND REGISTERS
# ============================================================

schema_path = verified_source(

    V / "07C_contextual_feature_schemas.json"
)

schema = read_json(
    schema_path
)

FEATURES = {

    "E03": schema["E03"],

    "E04": schema["E04"]
}

for estimator, dimensions in [

    ("E03", 155),

    ("E04", 156)
]:

    columns = FEATURES[estimator]

    check(

        f"{estimator} feature schema",

        isinstance(columns, list)

        and len(columns) == dimensions

        and len(set(columns)) == dimensions
    )

    check(

        "No gold or realized-loss operational inputs",

        not any(

            column.startswith(
                ("gold_", "realized_")
            )

            or column in [

                "child_exact_set_error",

                "fine_loss",

                "parent_loss"
            ]

            for column in columns
        )
    )

check(

    "Matched feature sets",

    FEATURES["E04"][:-1]
    == FEATURES["E03"]

    and FEATURES["E04"][-1]
    == "predicted_non_conformance_probability"
)

feature_register = pd.read_csv(

    verified_source(

        T / "07C_contextual_feature_register.csv"
    )
)

support_register = pd.read_csv(

    verified_source(

        T / "08B_contextual_action_support.csv"
    )
)

expected_feature_jobs = {

    (configuration, fold, estimator)

    for configuration in CONFIGURATIONS

    for fold in FOLDS

    for estimator in FEATURES
}

observed_feature_jobs = set(

    feature_register[

        [
            "configuration",

            "outer_fold",

            "estimator"
        ]

    ].itertuples(

        index=False,

        name=None
    )
)

check(

    "Complete 24 feature matrix register",

    len(feature_register) == 24

    and observed_feature_jobs
    == expected_feature_jobs
)

expected_support_jobs = {

    (configuration, fold, action)

    for configuration in CONFIGURATIONS

    for fold in FOLDS

    for action in ["FINE", "PARENT"]
}

observed_support_jobs = set(

    support_register[

        [
            "configuration",

            "outer_fold",

            "action"
        ]

    ].itertuples(

        index=False,

        name=None
    )
)

check(

    "Complete 24 action-support profiles",

    len(support_register) == 24

    and observed_support_jobs
    == expected_support_jobs
)

check(

    "All registered action profiles Ridge-ready",

    support_register[
        "planned_fit_status"
    ].eq(
        "READY_FOR_RIDGE"
    ).all()
)

print("All 48 planned action-risk models supported")


# ============================================================
# LOAD AND ALIGN DEVELOPMENT FEATURES
# ============================================================

def load_features(

    configuration,

    fold,

    estimator,

    supervision
):

    rows = feature_register.loc[

        feature_register["configuration"].eq(
            configuration
        )

        & feature_register["outer_fold"].eq(
            fold
        )

        & feature_register["estimator"].eq(
            estimator
        )
    ]

    check(

        "Unique registered feature matrix",

        len(rows) == 1
    )

    row = rows.iloc[0]

    path = verified_source(

        row["feature_path"]
    )

    check(

        "Feature register checksum matched",

        sha256(path)
        == row["feature_sha256"]
    )

    frame = pd.read_csv(

        path,

        dtype=DTYPE
    )

    columns = FEATURES[estimator]

    check(

        "Original ordered feature schema retained",

        [

            column

            for column in frame.columns

            if column in columns

        ] == columns
    )

    check(

        "Feature sample count",

        len(frame) == len(supervision)

        == EXPECTED_RECORDS[fold]
    )

    check(

        "Development OOF role preserved",

        frame["role"].eq(
            "development_oof"
        ).all()
    )

    check(

        "Feature matrix row identity unique",

        not frame.duplicated(
            META
        ).any()
    )

    reference_index = pd.MultiIndex.from_frame(

        supervision[META]
    )

    feature_index = pd.MultiIndex.from_frame(

        frame[META]
    )

    check(

        "Complete feature and supervision alignment",

        len(reference_index.difference(
            feature_index
        )) == 0

        and len(feature_index.difference(
            reference_index
        )) == 0
    )

    aligned = (

        frame.set_index(META)

        .loc[reference_index]

        .reset_index()
    )

    check(

        "Classification thresholds aligned",

        np.array_equal(

            aligned[
                "classification_threshold"
            ].to_numpy(dtype=float),

            supervision[
                "classification_threshold"
            ].to_numpy(dtype=float)
        )
    )

    check(

        "Development error supervision reproduced",

        np.array_equal(

            boolean(

                aligned[
                    "child_exact_set_error"
                ]
            ),

            boolean(

                supervision[
                    "child_exact_set_error"
                ]
            )
        )
    )

    x = aligned[
        columns
    ].astype(float).copy()

    check(

        "Finite operational feature values",

        np.isfinite(
            x.to_numpy()
        ).all()
    )

    return x


# ============================================================
# ORIGINAL RIDGE ACTION-RISK IMPLEMENTATION
# ============================================================

def fit_action_risk(

    configuration,

    fold,

    model_id,

    features,

    losses,

    eligible,

    groups,

    action
):

    check(

        "Development training explicitly approved",

        args.approve_development_training
    )

    x = features.to_numpy(
        dtype=float
    )

    y = np.asarray(

        losses,

        dtype=float
    )

    mask = np.asarray(

        eligible,

        dtype=bool
    )

    groups = np.asarray(
        groups
    )

    check(

        "Action-risk training dimensions",

        y.shape

        == mask.shape

        == groups.shape

        == (len(x),)
    )

    check(

        "Eligible losses valid",

        np.isfinite(
            y[mask]
        ).all()

        and (

            (y[mask] >= 0)

            & (y[mask] <= 1)

        ).all()
    )

    check(

        "Ineligible losses undefined",

        np.isnan(
            y[~mask]
        ).all()
    )

    check(

        "Valid training leakage components",

        not pd.isna(
            groups[mask]
        ).any()

        and all(

            str(group).strip()

            for group in groups[mask]
        )
    )

    eligible_records = int(
        mask.sum()
    )

    eligible_components = int(

        len(
            np.unique(groups[mask])
        )
    )

    check(

        "Original minimum training support",

        eligible_records >= MINIMUM_RECORDS

        and eligible_components
        >= MINIMUM_COMPONENTS
    )

    check(

        "Eligible loss is nonconstant",

        np.ptp(
            y[mask]
        ) > 0
    )

    registered = support_register.loc[

        support_register["configuration"].eq(
            configuration
        )

        & support_register["outer_fold"].eq(
            fold
        )

        & support_register["action"].eq(
            action
        )
    ]

    check(

        "Unique inherited support profile",

        len(registered) == 1
    )

    registered = registered.iloc[0]

    check(

        "Original eligible support reproduced",

        eligible_records
        == int(registered["eligible_records"])

        and eligible_components
        == int(registered["eligible_components"])

        and len(np.unique(y[mask]))
        == int(registered["unique_loss_values"])
    )

    fit_started = time.perf_counter()

    scaler = StandardScaler()

    z = scaler.fit_transform(
        x[mask]
    )

    model = Ridge(

        alpha=ALPHA,

        fit_intercept=True,

        solver="auto"
    )

    model.fit(

        z,

        y[mask]
    )

    check(

        "Finite fitted coefficients",

        np.isfinite(
            model.coef_
        ).all()

        and np.isfinite(
            model.intercept_
        )
    )

    check(

        "StandardScaler fitted on eligible records only",

        np.all(

            np.asarray(
                scaler.n_samples_seen_
            ) == eligible_records
        )
    )

    return {

        "configuration":
            configuration,

        "model_id":
            model_id,

        "outer_fold":
            fold,

        "action":
            action,

        "feature_columns":
            features.columns.tolist(),

        "scaler":
            scaler,

        "model":
            model,

        "constant_risk":
            None,

        "fit_status":
            "FITTED_RIDGE",

        "eligible_records":
            eligible_records,

        "eligible_components":
            eligible_components,

        "training_role":
            "development_oof",

        "score_role":
            ROLE,

        "analysis_role":
            "EXPLORATORY",

        "independent_prediction_authorized":
            False,

        "fit_seconds":

            float(
                time.perf_counter()
                - fit_started
            )
    }


# ============================================================
# IN-SAMPLE DIAGNOSTICS ONLY
# ============================================================

def diagnostic_predict(

    bundle,

    features,

    eligibility,

    role
):

    if role != ROLE:

        raise PermissionError(

            "Only development-fit diagnostics permitted."
        )

    check(

        "Diagnostic feature schema",

        features.columns.tolist()

        == bundle["feature_columns"]
    )

    x = features.to_numpy(
        dtype=float
    )

    eligible = np.asarray(

        eligibility,

        dtype=bool
    )

    raw = np.full(

        len(x),

        np.nan
    )

    if eligible.any():

        z = bundle[
            "scaler"
        ].transform(

            x[eligible]
        )

        raw[eligible] = bundle[
            "model"
        ].predict(z)

    check(

        "Eligible diagnostic risks finite",

        np.isfinite(

            raw[eligible]

        ).all()
    )

    clipped = raw.copy()

    clipped[eligible] = np.clip(

        raw[eligible],

        0.0,

        1.0
    )

    check(

        "Ineligible diagnostic risks undefined",

        np.isnan(
            clipped[~eligible]
        ).all()
    )

    return raw, clipped


# ============================================================
# DEVELOPMENT TRAINING
# ============================================================

trained = []

profiles = []

coefficients = []

scaling = []

diagnostics = []

print("\nStarting contextual action-risk training")

for fold in FOLDS:

    supervision_path = verified_source(

        EXT
        / "outputs/features/contextual/action_supervision"
        / f"08B_action_supervision_outer_{fold:02d}.csv"
    )

    supervision = pd.read_csv(

        supervision_path,

        dtype=DTYPE
    )

    check(

        "Development-only supervision",

        supervision["role"].eq(
            "development_oof"
        ).all()

        and supervision["outer_fold"].eq(
            fold
        ).all()
    )

    check(

        "Complete development supervision fold",

        len(supervision)

        == 4 * EXPECTED_RECORDS[fold]
    )

    for configuration in CONFIGURATIONS:

        subset = supervision.loc[

            supervision["configuration"].eq(
                configuration
            )

        ].copy().reset_index(drop=True)

        check(

            "Unique configuration supervision identities",

            not subset.duplicated(
                META
            ).any()
        )

        matrices = {

            estimator: load_features(

                configuration,

                fold,

                estimator,

                subset
            )

            for estimator in FEATURES
        }

        check(

            "Conventional features exactly matched",

            matrices["E03"].equals(

                matrices["E04"][
                    FEATURES["E03"]
                ]
            )
        )

        groups = subset[
            "leakage_group"
        ].to_numpy()

        for model_id, specification in MODELS.items():

            estimator, action = specification

            prefix = action.lower()

            features = matrices[
                estimator
            ]

            eligible = boolean(

                subset[
                    f"{prefix}_eligible"
                ]
            )

            losses = subset[

                f"{prefix}_loss"

            ].to_numpy(dtype=float)

            bundle = fit_action_risk(

                configuration,

                fold,

                model_id,

                features,

                losses,

                eligible,

                groups,

                action
            )

            raw, clipped = diagnostic_predict(

                bundle,

                features,

                eligible,

                ROLE
            )

            trained.append({

                "bundle": bundle,

                "features": features,

                "eligible": eligible,

                "raw": raw,

                "clipped": clipped
            })

            profiles.append({

                "configuration":
                    configuration,

                "outer_fold":
                    fold,

                "model_id":
                    model_id,

                "action":
                    action,

                "feature_estimator":
                    estimator,

                "features":
                    features.shape[1],

                "population_records":
                    len(subset),

                "eligible_records":

                    bundle["eligible_records"],

                "eligible_components":

                    bundle["eligible_components"],

                "mean_training_loss":

                    float(
                        losses[eligible].mean()
                    ),

                "mean_fitted_risk":

                    float(
                        clipped[eligible].mean()
                    ),

                "clipped_low_records":

                    int(
                        (raw[eligible] < 0).sum()
                    ),

                "clipped_high_records":

                    int(
                        (raw[eligible] > 1).sum()
                    ),

                "clipping_rate":

                    float(

                        (
                            (raw[eligible] < 0)

                            | (raw[eligible] > 1)

                        ).mean()
                    ),

                "fit_seconds":

                    bundle["fit_seconds"]
            })

            for j, feature in enumerate(

                features.columns
            ):

                coefficients.append({

                    "configuration":
                        configuration,

                    "outer_fold":
                        fold,

                    "model_id":
                        model_id,

                    "feature":
                        feature,

                    "standardized_coefficient":

                        float(

                            bundle["model"]
                            .coef_[j]
                        )
                })

                scaling.append({

                    "configuration":
                        configuration,

                    "outer_fold":
                        fold,

                    "model_id":
                        model_id,

                    "feature":
                        feature,

                    "training_mean":

                        float(

                            bundle["scaler"]
                            .mean_[j]
                        ),

                    "training_scale":

                        float(

                            bundle["scaler"]
                            .scale_[j]
                        )
                })

            diagnostic_frame = subset[
                META
            ].copy()

            diagnostic_frame["model_id"] = (
                model_id
            )

            diagnostic_frame["action"] = (
                action
            )

            diagnostic_frame["eligible"] = (
                eligible
            )

            diagnostic_frame["raw_risk"] = (
                raw
            )

            diagnostic_frame[
                "predicted_action_risk"
            ] = clipped

            diagnostic_frame["score_role"] = (
                ROLE
            )

            diagnostic_frame[
                "operational_policy_eligible"
            ] = False

            diagnostics.append(
                diagnostic_frame
            )

            print(

                f"{configuration} | "
                f"Fold {fold} | "
                f"{model_id} | "
                f"Eligible={eligible.sum()} | "
                f"PASS"
            )


# ============================================================
# COMPLETE TRAINING VALIDATION
# ============================================================

check(

    "All 48 registered estimators fitted",

    len(trained) == 48

    and len(profiles) == 48
)

check(

    "Complete model coefficient population",

    len(coefficients) == 7464

    and len(scaling) == 7464
)

diagnostic_frame = pd.concat(

    diagnostics,

    ignore_index=True
)

check(

    "Complete development diagnostic score slots",

    len(diagnostic_frame) == 41168
)

check(

    "In-sample diagnostics prohibited as policy inputs",

    not diagnostic_frame[
        "operational_policy_eligible"
    ].any()
)


# ============================================================
# MODEL SERIALIZATION AND REPRODUCTION
# ============================================================

registry = []

serialization = []

model_artifacts = []

print("\nSerializing contextual action-risk models")

for item in trained:

    bundle = item[
        "bundle"
    ]

    configuration = bundle[
        "configuration"
    ]

    fold = bundle[
        "outer_fold"
    ]

    model_id = bundle[
        "model_id"
    ]

    path = model_path(

        configuration,

        fold,

        model_id
    )

    path.parent.mkdir(

        parents=True,

        exist_ok=True
    )

    with path.open("xb") as handle:

        joblib.dump(

            bundle,

            handle,

            compress=3
        )

    SAVED.append(path)

    reloaded = joblib.load(path)

    raw, clipped = diagnostic_predict(

        reloaded,

        item["features"],

        item["eligible"],

        ROLE
    )

    eligible = item[
        "eligible"
    ]

    raw_reproduced = np.allclose(

        raw,

        item["raw"],

        atol=1e-12,

        rtol=0,

        equal_nan=True
    )

    clipped_reproduced = np.allclose(

        clipped,

        item["clipped"],

        atol=1e-12,

        rtol=0,

        equal_nan=True
    )

    check(

        "Serialized raw risks reproduced",

        raw_reproduced
    )

    check(

        "Serialized clipped risks reproduced",

        clipped_reproduced
    )

    raw_difference = float(

        np.max(

            np.abs(

                raw[eligible]

                - item["raw"][eligible]
            )
        )
    )

    clipped_difference = float(

        np.max(

            np.abs(

                clipped[eligible]

                - item["clipped"][eligible]
            )
        )
    )

    serialization.append({

        "configuration":
            configuration,

        "outer_fold":
            fold,

        "model_id":
            model_id,

        "maximum_raw_difference":
            raw_difference,

        "maximum_clipped_difference":
            clipped_difference,

        "reproduced":
            True
    })

    model_artifacts.append(

        artifact(path)
    )

    registry.append({

        "configuration":
            configuration,

        "outer_fold":
            fold,

        "model_id":
            model_id,

        "action":

            bundle["action"],

        "feature_estimator":

            MODELS[model_id][0],

        "features":

            len(
                bundle["feature_columns"]
            ),

        "model_path":
            relative(path),

        "sha256":
            sha256(path),

        "fit_status":

            bundle["fit_status"],

        "eligible_records":

            bundle["eligible_records"],

        "eligible_components":

            bundle["eligible_components"],

        "analysis_role":
            "EXPLORATORY",

        "independent_prediction_authorized":
            False
    })

registry_frame = pd.DataFrame(
    registry
)

profile_frame = pd.DataFrame(
    profiles
)

coefficient_frame = pd.DataFrame(
    coefficients
)

scaling_frame = pd.DataFrame(
    scaling
)

serialization_frame = pd.DataFrame(
    serialization
)

check(

    "All serialized models verified",

    len(registry_frame) == 48

    and serialization_frame[
        "reproduced"
    ].all()
)


# ============================================================
# SAVE TRAINING ARTIFACTS
# ============================================================

save_csv(

    T / "08C_contextual_action_risk_model_registry.csv",

    registry_frame
)

save_csv(

    T / "08C_contextual_action_risk_training_profiles.csv",

    profile_frame
)

save_csv(

    T / "08C_contextual_action_risk_coefficients.csv",

    coefficient_frame
)

save_csv(

    T / "08C_contextual_action_risk_scaling_profiles.csv",

    scaling_frame
)

save_csv(

    T / "08C_contextual_action_risk_serialization.csv",

    serialization_frame
)

save_csv(

    P / "08C_contextual_action_risk_diagnostic_scores.csv",

    diagnostic_frame
)


# ============================================================
# TRAINING LOCK
# ============================================================

save_json(

    LOCK,

    {
        "research_name": "DSHC",

        "phase": 11,

        "status": "ACTION_RISK_MODELS_LOCKED",

        "analysis_role": "EXPLORATORY",

        "training_role": "development_oof",

        "configurations": CONFIGURATIONS,

        "models_trained": 48,

        "development_slots": 2573,

        "alpha": ALPHA,

        "minimum_records": MINIMUM_RECORDS,

        "minimum_components": MINIMUM_COMPONENTS,

        "backoff_cost": 0.5,

        "heldout_features_loaded": False,

        "heldout_outcomes_loaded": False,

        "independent_prediction_authorized": False,

        "diagnostic_scores_operational_policy_eligible":
            False,

        "exported_artifacts": model_artifacts
    }
)

lock_digest = sha256(LOCK)

for item in model_artifacts:

    check(

        "Persistent model checksum verified",

        sha256(

            resolve(item["path"])

        ) == item["sha256"]
    )

save_csv(

    V / "08C_action_risk_training_validation_checks.csv",

    pd.DataFrame(CHECKS)
)


# ============================================================
# FINAL TRAINING MANIFEST
# ============================================================

maximum_difference = float(

    serialization_frame[
        [
            "maximum_raw_difference",
            "maximum_clipped_difference"
        ]
    ].to_numpy().max()
)

failed = sum(

    not item["passed"]

    for item in CHECKS
)

elapsed = float(

    time.perf_counter()

    - started
)

save_json(

    MANIFEST,

    {
        "research_name": "DSHC",

        "phase": 11,

        "script": "08C",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "analysis_role": "EXPLORATORY",

        "training_role": "development_oof",

        "development_slots": 2573,

        "classifier_configurations": 4,

        "action_risk_models_trained": 48,

        "ridge_alpha": ALPHA,

        "coefficient_records": 7464,

        "diagnostic_score_slots": 41168,

        "serialized_models": 48,

        "maximum_serialization_difference":
            maximum_difference,

        "heldout_features_loaded": False,

        "heldout_outcomes_loaded": False,

        "independent_prediction_authorized": False,

        "original_phase10_preserved": True,

        "frozen_artifacts_modified": False,

        "validation_checks": len(CHECKS),

        "failed_validation_checks": failed,

        "execution_seconds": elapsed,

        "training_lock_sha256": lock_digest,

        "source_artifacts": SOURCES,

        "exported_artifacts": [

            artifact(path)

            for path in SAVED
        ]
    }
)


# ============================================================
# TERMINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)

print("08C | FINAL CONTEXTUAL ACTION-RISK TRAINING SUMMARY")

print("=" * 72)

print("Contextual configurations       : 4")
print("Development slots               : 2573")
print("Action-risk estimators trained  : 48")
print("Conventional estimators         : 24")
print("Defect-informed estimators      : 24")
print("Serialized model bundles        : 48")
print("Coefficient records             : 7464")
print("Diagnostic score slots          : 41168")

print(

    "Maximum serialization difference: "
    f"{maximum_difference:.3e}"
)

print(
    f"Execution seconds               : "
    f"{elapsed:.2f}"
)

print(
    f"Validation checks               : "
    f"{len(CHECKS)}"
)

print(
    f"Failed validation checks        : "
    f"{failed}"
)

print("\nACTION-RISK TRAINING PROFILES")

print(

    profile_frame.to_string(

        index=False,

        float_format=lambda value:
            f"{value:.6f}"
    )
)

defect_coefficients = coefficient_frame.loc[

    coefficient_frame["feature"].eq(

        "predicted_non_conformance_probability"
    )
]

print("\nDEFECT COEFFICIENT PROFILES")

print(

    defect_coefficients.to_string(

        index=False,

        float_format=lambda value:
            f"{value:.6f}"
    )
)

print("\nRESEARCH STATUS")

print("Contextual action-risk training : COMPLETED")
print("Original Ridge protocol         : PRESERVED")
print("Matched feature schemas         : VALIDATED")
print("Serialized model reproduction   : PASS")
print("Contextual model artifacts      : LOCKED")
print("Held-out inference              : NOT PERFORMED")
print("Held-out outcomes loaded        : NO")
print("In-sample policy inputs         : PROHIBITED")
print("Original Phase 10 conclusions   : PRESERVED")
print("Research role                   : EXPLORATORY")
print("Frozen artifacts modified       : NO")

print("\nTRAINING LOCK CHECKSUM")

print(lock_digest)

print("\nMANIFEST CHECKSUM")

print(sha256(MANIFEST))

print("\n" + "=" * 72)

print("08C | CONTEXTUAL ACTION-RISK TRAINING COMPLETED")

print("=" * 72)
