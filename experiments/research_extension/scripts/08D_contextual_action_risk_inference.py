import argparse
import hashlib
import importlib.util
import json

from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.cwd().resolve()

EXP = ROOT / "experiments"

EXT = EXP / "research_extension"

BASE = EXP / "baselines"

IND = EXP / "independent_evaluation"

V = EXT / "outputs/validated"

T = EXT / "outputs/tables"

P = EXT / "outputs/predictions/action_risk/contextual"

FREEZE = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

MANIFEST = (
    V / "08D_contextual_action_risk_inference_manifest.json"
)

LOCK = (
    V / "08D_contextual_action_risk_prediction_lock.json"
)

CONFIGURATIONS = [
    "X06_U05",
    "X06_B05",
    "X06_UT",
    "X06_BT"
]

FOLDS = [1, 2, 3]

EXPECTED_RECORDS = {
    1: 562,
    2: 507,
    3: 657
}

EXPECTED_ELIGIBILITY = {
    "X06_U05": 1157,
    "X06_B05": 1640,
    "X06_UT": 1702,
    "X06_BT": 1572
}

EXPECTED_FINE = {
    "X06_U05": 760,
    "X06_B05": 1565,
    "X06_UT": 1585,
    "X06_BT": 1442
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
    "outer_fold"
]

DTYPE = {
    "requirementID": str,
    "projectID": str,
    "leakage_group": str
}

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


def frozen_file(name):

    matches = list(
        FREEZE.rglob(name)
    )

    check(

        f"Unique frozen source: {name}",

        len(matches) == 1
    )

    return verified_source(
        matches[0]
    )


def load_module(name, path, expected):

    path = register(path, expected)

    spec = importlib.util.spec_from_file_location(

        name,

        path
    )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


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


def align(reference, other, columns):

    check(

        "Reference IDs unique",

        reference["requirementID"].is_unique
    )

    check(

        "Source IDs unique",

        other["requirementID"].is_unique
    )

    check(

        "Requirement populations identical",

        set(reference["requirementID"])

        == set(other["requirementID"])
    )

    aligned = (

        other.set_index("requirementID")

        .loc[reference["requirementID"]]

        .reset_index()
    )

    for column in columns:

        if column == "requirementID":
            continue

        check(

            f"Aligned metadata: {column}",

            np.array_equal(

                reference[column].astype(str),

                aligned[column].astype(str)
            )
        )

    return aligned


# ============================================================
# EXPLICIT EXPLORATORY INFERENCE APPROVAL
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(

    "--approve-exploratory-inference",

    action="store_true"
)

args = parser.parse_args()

if not args.approve_exploratory_inference:

    raise PermissionError(

        "Explicit exploratory inference approval required."
    )


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("08D | CONTEXTUAL HELD-OUT ACTION-RISK INFERENCE")
print("=" * 72)

destinations = [

    MANIFEST,

    LOCK,

    T / "08D_contextual_action_risk_profiles.csv",

    T / "08D_contextual_action_coverage_profiles.csv",

    T / "08D_contextual_matched_risk_diagnostics.csv",

    V / "08D_action_risk_inference_validation_checks.csv"
]

for fold in FOLDS:

    destinations.append(

        P / f"08D_action_risk_outer_{fold:02d}.csv"
    )

for path in destinations:

    check(

        f"Output does not already exist: {relative(path)}",

        not path.exists()
    )


# ============================================================
# INHERITED ARTIFACT PROVENANCE
# ============================================================

load_manifest(

    IND / "outputs/validated/"
    "phase10_06_scientific_closure_manifest.json",

    "2968afebc1fc318c4548d101d42b08ccb"
    "3bdffc7a6bae5338d262a3a16699e12"
)

load_manifest(

    V / "06D_heldout_contextual_inference_manifest.json",

    "d2f08b7484f063eb9e84e169b22abee24"
    "5ee2902a7dfacce1f5adfc55a9cbeb5"
)

load_manifest(

    V / "06D_contextual_prediction_lock.json",

    "d5f200cc7930fd40deebf6f87914460b"
    "5cde909880380c320d1391c33dec71de"
)

load_manifest(

    V / "07E_comparative_defect_error_manifest.json",

    "7d552bb47c0ac36d5a68d9d022001718"
    "7840762a26d4d9942688980706a4453c"
)

load_manifest(

    V / "07E_contextual_error_prediction_lock.json",

    "c322e40c2a263e0cf12ad1293515fc24"
    "b07e1723c66a8ae0c28f3a236596344c"
)

load_manifest(

    V / "08A_traditional_action_risk_manifest.json",

    "81a7431472e6c3bd6ec8c63491158f69"
    "db7a567498d6e53294a36390650c5bd1"
)

load_manifest(

    V / "08C_contextual_action_risk_training_manifest.json",

    "d4dec176720b2f9d718bb03bec2d71b8"
    "dab20fdf4316ce717e56fa9596639637"
)

training_lock = load_manifest(

    V / "08C_contextual_action_risk_training_lock.json",

    "6e3c95160ea387d7650f5051692ce706"
    "cfa2e1e8fe706b2716b103151c802a66"
)

check(

    "Contextual action-risk models locked",

    training_lock["status"]
    == "ACTION_RISK_MODELS_LOCKED"

    and training_lock["models_trained"] == 48
)

check(

    "Original development-only training preserved",

    training_lock["training_role"]
    == "development_oof"

    and training_lock["heldout_features_loaded"]
    is False

    and training_lock["heldout_outcomes_loaded"]
    is False
)

check(

    "Original Ridge alpha preserved",

    training_lock["alpha"] == 1.0
)

print("Contextual classifier prediction lock: PASS")
print("Contextual action-risk model lock: PASS")
print("Traditional action-risk provenance: PASS")


# ============================================================
# ORIGINAL FEATURE UTILITIES
# ============================================================

operational = load_module(

    "dshc_contextual_action_operational",

    BASE / "scripts/dshc_operational_features.py",

    "64c8197e8f7ece7c2db6944dac588720"
    "f0710dbefffb2237916333bb4a8dd116"
)

canonical = load_module(

    "dshc_contextual_action_canonical",

    BASE / "scripts/dshc_canonical_features.py",

    "2d3b6af67cafe9540a77534bf2e5f08f"
    "443b40c382c75580b28fd376f496f10d"
)

check(

    "Original feature threshold",

    operational.THRESHOLD == 0.5
)

taxonomy = read_json(

    frozen_file(
        "03_hierarchical_taxonomy.json"
    )
)

PARENTS = taxonomy[
    "parent_target_columns"
]

CHILDREN = taxonomy[
    "child_target_columns"
]

TARGETS = PARENTS + CHILDREN

check(

    "Original hierarchical dimensions",

    len(PARENTS) == 9

    and len(CHILDREN) == 40

    and len(set(TARGETS)) == 49
)

definition = read_json(

    frozen_file(

        "07_text_feature_definition.json"
    )
)

LINGUISTIC = definition[
    "feature_columns"
]

check(

    "Original linguistic dimensions",

    len(LINGUISTIC) == 29
)

linguistic = pd.read_csv(

    frozen_file(
        "07_primary_text_control_features.csv"
    ),

    usecols=[
        "requirementID",
        *LINGUISTIC
    ],

    dtype=DTYPE
)

check(

    "Unique linguistic feature IDs",

    linguistic["requirementID"].is_unique
)

print("Original operational utilities: VERIFIED")


# ============================================================
# LOAD REGISTERED CONTEXTUAL ACTION-RISK MODELS
# ============================================================

registry = pd.read_csv(

    verified_source(

        T / "08C_contextual_action_risk_model_registry.csv"
    )
)

expected_jobs = {

    (configuration, fold, model_id)

    for configuration in CONFIGURATIONS

    for fold in FOLDS

    for model_id in MODELS
}

observed_jobs = set(

    registry[

        [
            "configuration",

            "outer_fold",

            "model_id"
        ]

    ].itertuples(

        index=False,

        name=None
    )
)

check(

    "Complete 48 contextual action-risk jobs",

    len(registry) == 48

    and observed_jobs == expected_jobs
)

bundles = {}

for row in registry.itertuples(index=False):

    identity = (

        row.configuration,

        int(row.outer_fold),

        row.model_id
    )

    path = verified_source(
        row.model_path
    )

    check(

        "Serialized model checksum",

        sha256(path) == row.sha256
    )

    bundle = joblib.load(path)

    estimator, action = MODELS[
        row.model_id
    ]

    dimensions = (

        155 if estimator == "E03"

        else 156
    )

    columns = bundle[
        "feature_columns"
    ]

    check(

        f"Contextual model identity: {identity}",

        bundle["configuration"]
        == row.configuration

        and bundle["outer_fold"]
        == int(row.outer_fold)

        and bundle["model_id"]
        == row.model_id

        and bundle["action"] == action
    )

    check(

        "Action-risk feature schema",

        len(columns) == dimensions

        and len(set(columns)) == dimensions
    )

    check(

        "No prohibited operational inputs",

        not any(

            column.startswith(
                ("gold_", "realized_")
            )

            or column in [

                "fine_loss",

                "parent_loss",

                "child_exact_set_error"
            ]

            for column in columns
        )
    )

    check(

        "Original model guard preserved",

        bundle[
            "independent_prediction_authorized"
        ] is False
    )

    check(

        "Development-trained Ridge bundle",

        bundle["training_role"]
        == "development_oof"

        and bundle["fit_status"]
        == "FITTED_RIDGE"

        and bundle["model"].alpha == 1.0

        and bundle["constant_risk"] is None
    )

    bundles[identity] = bundle

print("Contextual action-risk models verified: 48")


# ============================================================
# OPERATIONAL FEATURE RECONSTRUCTION
# ============================================================

def reconstruct(frame, x, defects):

    thresholds = frame[
        "classification_threshold"
    ].unique()

    check(

        "Single contextual fold threshold",

        len(thresholds) == 1

        and 0 < float(thresholds[0]) < 1
    )

    threshold = float(
        thresholds[0]
    )

    probabilities = frame[

        [
            f"prob__{target}"

            for target in TARGETS
        ]

    ].to_numpy(dtype=float)

    trainable = boolean(

        frame[

            [

                f"trainable__{target}"

                for target in TARGETS
            ]

        ].to_numpy()
    )

    prevalence = frame[

        [

            f"prevalence__{target}"

            for target in TARGETS
        ]

    ].to_numpy(dtype=float)

    predictions = boolean(

        frame[

            [

                f"pred__{target}"

                for target in TARGETS
            ]

        ].to_numpy()
    )

    check(

        "Complete contextual classifier dimensions",

        probabilities.shape

        == trainable.shape

        == prevalence.shape

        == predictions.shape

        == (len(frame), 49)
    )

    for values in [

        probabilities,

        prevalence,

        defects
    ]:

        check(

            "Finite probability values within range",

            np.isfinite(values).all()

            and (

                (values >= 0)

                & (values <= 1)

            ).all()
        )

    check(

        "Contextual classification threshold reproduced",

        np.array_equal(

            predictions,

            (probabilities >= threshold)

            & trainable
        )
    )

    check(

        "Valid held-out linguistic features",

        x.shape == (len(frame), 29)

        and np.isfinite(x).all()
    )

    previous = operational.THRESHOLD

    try:

        operational.THRESHOLD = threshold

        built = operational.build_features(

            probabilities=probabilities,

            trainable=trainable,

            prevalence=prevalence,

            linguistic=x,

            defect_probability=defects,

            target_names=TARGETS,

            linguistic_names=LINGUISTIC,

            parent_count=9
        )

    finally:

        operational.THRESHOLD = previous

    check(

        "Original operational threshold restored",

        operational.THRESHOLD == previous
    )

    check(

        "Matched conventional features",

        built["E03"].equals(

            built["E04"][
                built["E03"].columns
            ]
        )
    )

    fine = predictions[:, 9:].any(
        axis=1
    )

    parent = (

        predictions[:, :9].any(axis=1)

        | fine
    )

    return built, fine, parent


# ============================================================
# EXPLORATORY NUMERICAL ACTION-RISK INFERENCE
# ============================================================

def predict_action_risk(

    bundle,

    features,

    eligible,

    configuration,

    fold
):

    check(

        "Exploratory numerical inference approved",

        args.approve_exploratory_inference
    )

    check(

        "Prediction model identity preserved",

        bundle["configuration"]
        == configuration

        and bundle["outer_fold"] == fold
    )

    check(

        "Exact model feature schema",

        features.columns.tolist()

        == bundle["feature_columns"]
    )

    eligible = np.asarray(

        eligible,

        dtype=bool
    )

    x = features.to_numpy(
        dtype=float
    )

    check(

        "Complete prediction input dimensions",

        eligible.shape == (len(x),)

        and np.isfinite(x).all()
    )

    raw = np.full(

        len(x),

        np.nan
    )

    if eligible.any():

        z = bundle["scaler"].transform(

            x[eligible]
        )

        raw[eligible] = bundle[
            "model"
        ].predict(z)

    check(

        "Eligible action risk finite",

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

        "Eligible clipped risks within range",

        (

            (clipped[eligible] >= 0)

            & (clipped[eligible] <= 1)

        ).all()
    )

    check(

        "Ineligible risks undefined",

        np.isnan(
            raw[~eligible]
        ).all()

        and np.isnan(
            clipped[~eligible]
        ).all()
    )

    return raw, clipped


# ============================================================
# HELD-OUT INFERENCE
# ============================================================

outputs = {}

profiles = []

coverage = []

matched = []

heldout_ids = set()

heldout_groups = set()

print("\nStarting contextual action-risk inference")

for fold in FOLDS:

    n = EXPECTED_RECORDS[fold]

    predictions = pd.read_csv(

        verified_source(

            EXT / "outputs/predictions/contextual"

            / (
                f"06D_contextual_predictions_"
                f"outer_{fold:02d}.csv"
            )
        ),

        dtype=DTYPE
    )

    original = pd.read_csv(

        verified_source(

            IND / "outputs/predictions/locked"

            / f"test_outer_{fold:02d}_predictions.csv"
        ),

        usecols=[

            *META,

            "D02_probability"
        ],

        dtype=DTYPE
    )

    previous_error_predictions = pd.read_csv(

        verified_source(

            EXT / "outputs/predictions/downstream/contextual"

            / (
                f"07E_contextual_error_predictions_"
                f"outer_{fold:02d}.csv"
            )
        ),

        usecols=[

            *META,

            "configuration",

            "D02_probability",

            "empty_child_prediction"
        ],

        dtype=DTYPE
    )

    check(

        "Complete fold prediction populations",

        len(predictions) == 4 * n

        and len(previous_error_predictions)
        == 4 * n

        and len(original) == n
    )

    check(

        "Complete contextual configuration population",

        set(predictions["configuration"])
        == set(CONFIGURATIONS)

        and set(
            previous_error_predictions["configuration"]
        ) == set(CONFIGURATIONS)
    )

    check(

        "No gold inputs in contextual predictions",

        not any(

            column.startswith(
                ("gold_", "realized_")
            )

            for column in predictions.columns
        )
    )

    check(

        "Held-out partition identity",

        original["outer_fold"].eq(fold).all()

        and original["requirementID"].is_unique
    )

    ids = set(

        original["requirementID"]
    )

    groups = set(

        original["leakage_group"]
    )

    check(

        "Outer test requirement populations disjoint",

        not heldout_ids.intersection(ids)
    )

    check(

        "Outer test leakage components disjoint",

        not heldout_groups.intersection(groups)
    )

    heldout_ids.update(ids)

    heldout_groups.update(groups)

    fold_outputs = []

    for configuration in CONFIGURATIONS:

        frame = predictions.loc[

            predictions["configuration"].eq(
                configuration
            )

        ].copy().reset_index(drop=True)

        check(

            "Held-out contextual inference role",

            frame["role"].eq("test").all()

            and frame["outer_fold"].eq(fold).all()

            and len(frame) == n
        )

        reference = align(

            frame,

            original,

            META
        )

        previous = align(

            frame,

            previous_error_predictions.loc[

                previous_error_predictions[
                    "configuration"
                ].eq(configuration)
            ],

            META
        )

        defects = reference[
            "D02_probability"
        ].to_numpy(dtype=float)

        check(

            "Original defect probabilities reproduced",

            np.allclose(

                defects,

                previous[
                    "D02_probability"
                ].to_numpy(dtype=float),

                atol=1e-12,

                rtol=0
            )
        )

        language = linguistic.loc[

            linguistic["requirementID"].isin(

                frame["requirementID"]
            )
        ]

        language = align(

            frame,

            language,

            ["requirementID"]
        )

        x = language[
            LINGUISTIC
        ].to_numpy(dtype=float)

        built, fine, parent = reconstruct(

            frame,

            x,

            defects
        )

        check(

            "Original contextual fine eligibility reproduced",

            np.array_equal(

                fine,

                ~boolean(

                    previous[
                        "empty_child_prediction"
                    ]
                )
            )
        )

        automated = fine | parent

        data = frame[

            [

                *META,

                "configuration",

                "classification_threshold"
            ]

        ].copy()

        data["role"] = "test"

        data["analysis_role"] = "EXPLORATORY"

        data["D02_probability"] = defects

        data["fine_eligible"] = fine

        data["parent_eligible"] = parent

        data["automated_eligible"] = automated

        for model_id, specification in MODELS.items():

            estimator, action = specification

            bundle = bundles[

                (

                    configuration,

                    fold,

                    model_id
                )
            ]

            features = canonical.canonicalize(

                built[estimator],

                bundle["feature_columns"]
            )

            eligible = (

                fine if action == "FINE"

                else parent
            )

            raw, clipped = predict_action_risk(

                bundle,

                features,

                eligible,

                configuration,

                fold
            )

            data[

                f"{model_id}_raw_risk"

            ] = raw

            data[

                f"{model_id}_risk"

            ] = clipped

            profiles.append({

                "configuration":
                    configuration,

                "outer_fold":
                    fold,

                "model_id":
                    model_id,

                "action":
                    action,

                "features":
                    features.shape[1],

                "records":
                    n,

                "eligible_records":

                    int(eligible.sum()),

                "mean_predicted_risk":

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
                    )
            })

        for action, first, second, eligible in [

            ("FINE", "AR01", "AR03", fine),

            ("PARENT", "AR02", "AR04", parent)
        ]:

            a = data[
                f"{first}_risk"
            ].to_numpy()[eligible]

            b = data[
                f"{second}_risk"
            ].to_numpy()[eligible]

            matched.append({

                "configuration":
                    configuration,

                "outer_fold":
                    fold,

                "action":
                    action,

                "eligible_records":
                    len(a),

                "mean_absolute_risk_change":

                    float(
                        np.abs(b - a).mean()
                    ),

                "mean_signed_risk_change":

                    float(
                        (b - a).mean()
                    )
            })

        required = int(
            np.ceil(0.8 * n)
        )

        coverage.append({

            "configuration":
                configuration,

            "outer_fold":
                fold,

            "records":
                n,

            "fine_eligible":

                int(fine.sum()),

            "parent_eligible":

                int(parent.sum()),

            "automated_eligible":

                int(automated.sum()),

            "maximum_coverage":

                float(automated.mean()),

            "required_80":
                required,

            "coverage_80_feasible":

                int(automated.sum())
                >= required
        })

        fold_outputs.append(
            data
        )

        print(

            f"Fold {fold} | "
            f"{configuration} | "
            f"Records={n} | "
            f"Fine={fine.sum()} | "
            f"Parent={parent.sum()} | PASS"
        )

    outputs[fold] = pd.concat(

        fold_outputs,

        ignore_index=True
    )


# ============================================================
# COMPLETE INFERENCE VALIDATION
# ============================================================

combined = pd.concat(

    outputs.values(),

    ignore_index=True
)

check(

    "Complete held-out requirement population",

    len(heldout_ids) == 1726

    and len(heldout_groups) == 75
)

check(

    "Complete contextual action-risk predictions",

    len(combined) == 6904
)

check(

    "All action-risk models executed",

    len(profiles) == 48
)

check(

    "Complete matched risk diagnostics",

    len(matched) == 24
)

check(

    "Unique held-out configuration identity",

    not combined.duplicated(

        [

            "configuration",

            "outer_fold",

            "requirementID"
        ]

    ).any()
)

check(

    "No gold outcome columns exported",

    not any(

        column.startswith(
            ("gold_", "realized_")
        )

        or column in [

            "fine_loss",

            "parent_loss",

            "child_exact_set_error"
        ]

        for column in combined.columns
    )
)

for configuration in CONFIGURATIONS:

    subset = combined.loc[

        combined["configuration"].eq(
            configuration
        )
    ]

    check(

        f"{configuration}: fine eligibility reproduced",

        int(subset["fine_eligible"].sum())

        == EXPECTED_FINE[configuration]
    )

    check(

        f"{configuration}: automation eligibility reproduced",

        int(subset["automated_eligible"].sum())

        == EXPECTED_ELIGIBILITY[configuration]
    )

print("\nOriginal contextual eligibility profiles: PASS")


# ============================================================
# LOCK HELD-OUT ACTION-RISK PREDICTIONS
# ============================================================

prediction_artifacts = []

for fold, frame in outputs.items():

    path = (

        P / f"08D_action_risk_outer_{fold:02d}.csv"
    )

    save_csv(

        path,

        frame
    )

    prediction_artifacts.append(

        artifact(path)
    )

    print(

        f"Outer fold {fold} | "
        f"Predictions locked"
    )

save_json(

    LOCK,

    {
        "research_name": "DSHC",

        "phase": 11,

        "status": "PREDICTIONS_LOCKED",

        "analysis_role": "EXPLORATORY",

        "configurations": CONFIGURATIONS,

        "models_executed": 48,

        "heldout_requirements": 1726,

        "prediction_records": 6904,

        "action_risk_slots": 27616,

        "gold_outcomes_loaded": False,

        "additional_model_training": False,

        "exported_artifacts":
            prediction_artifacts
    }
)

lock_digest = sha256(LOCK)

for item in prediction_artifacts:

    check(

        "Persistent prediction checksum verified",

        sha256(

            resolve(item["path"])

        ) == item["sha256"]
    )


# ============================================================
# SAVE DIAGNOSTICS
# ============================================================

profile_frame = pd.DataFrame(
    profiles
)

coverage_frame = pd.DataFrame(
    coverage
)

matched_frame = pd.DataFrame(
    matched
)

save_csv(

    T / "08D_contextual_action_risk_profiles.csv",

    profile_frame
)

save_csv(

    T / "08D_contextual_action_coverage_profiles.csv",

    coverage_frame
)

save_csv(

    T / "08D_contextual_matched_risk_diagnostics.csv",

    matched_frame
)

save_csv(

    V / "08D_action_risk_inference_validation_checks.csv",

    pd.DataFrame(CHECKS)
)


# ============================================================
# FINAL MANIFEST
# ============================================================

failed = sum(

    not item["passed"]

    for item in CHECKS
)

save_json(

    MANIFEST,

    {
        "research_name": "DSHC",

        "phase": 11,

        "script": "08D",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "analysis_role": "EXPLORATORY",

        "classifier_configurations": 4,

        "action_risk_models_executed": 48,

        "heldout_requirements": 1726,

        "heldout_leakage_components": 75,

        "prediction_records": 6904,

        "action_risk_slots": 27616,

        "matched_risk_profiles": 24,

        "gold_outcomes_loaded": False,

        "realized_hierarchical_losses_evaluated": False,

        "additional_model_training": False,

        "original_model_guards_modified": False,

        "original_phase10_preserved": True,

        "frozen_artifacts_modified": False,

        "prediction_lock_sha256":
            lock_digest,

        "validation_checks": len(CHECKS),

        "failed_validation_checks":
            failed,

        "source_artifacts":
            SOURCES,

        "exported_artifacts": [

            artifact(path)

            for path in SAVED
        ]
    }
)


# ============================================================
# FINAL TERMINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)

print("08D | FINAL CONTEXTUAL ACTION-RISK INFERENCE SUMMARY")

print("=" * 72)

print("Contextual configurations        : 4")
print("Action-risk models executed      : 48")
print("Held-out requirements            : 1726")
print("Leakage components               : 75")
print("Locked prediction records        : 6904")
print("Action-risk prediction slots     : 27616")
print("Matched risk diagnostic profiles : 24")

print(

    f"Validation checks                : "
    f"{len(CHECKS)}"
)

print(

    f"Failed validation checks         : "
    f"{failed}"
)

print("\nCONTEXTUAL COVERAGE PROFILES")

print(

    coverage_frame.to_string(

        index=False,

        float_format=lambda value:
            f"{value:.6f}"
    )
)

print("\nMATCHED ACTION-RISK DIAGNOSTICS")

print(

    matched_frame.to_string(

        index=False,

        float_format=lambda value:
            f"{value:.6f}"
    )
)

print("\nRESEARCH STATUS")

print("Contextual action-risk inference : COMPLETED")
print("Original defect probabilities    : REPRODUCED")
print("Original contextual eligibility  : REPRODUCED")
print("Held-out action-risk predictions : LOCKED")
print("Gold outcomes loaded             : NO")
print("Additional model training        : NO")
print("Eight-configuration evaluation   : PENDING")
print("Original Phase 10 conclusions    : PRESERVED")
print("Research role                    : EXPLORATORY")
print("Frozen artifacts modified        : NO")

print("\nPREDICTION LOCK CHECKSUM")

print(lock_digest)

print("\nMANIFEST CHECKSUM")

print(sha256(MANIFEST))

print("\n" + "=" * 72)

print("08D | CONTEXTUAL ACTION-RISK INFERENCE COMPLETED")

print("=" * 72)
