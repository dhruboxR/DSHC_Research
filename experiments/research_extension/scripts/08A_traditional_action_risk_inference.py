import argparse
import hashlib
import importlib.util
import json

from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.cwd().resolve()

EXP = ROOT / "experiments"

EXT = EXP / "research_extension"

ROB = EXP / "robustness"

BASE = EXP / "baselines"

IND = EXP / "independent_evaluation"

V = EXT / "outputs/validated"

T = EXT / "outputs/tables"

P = EXT / "outputs/predictions/action_risk/traditional"

FREEZE = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

MANIFEST = (
    V / "08A_traditional_action_risk_manifest.json"
)

LOCK = (
    V / "08A_traditional_action_risk_prediction_lock.json"
)

CONFIGURATIONS = [
    "B02",
    "R-B01",
    "R-B02",
    "R-B03"
]

MODELS = {
    "AR01": ("E03", "FINE"),
    "AR02": ("E03", "PARENT"),
    "AR03": ("E04", "FINE"),
    "AR04": ("E04", "PARENT")
}

EXPECTED_RECORDS = {
    1: 562,
    2: 507,
    3: 657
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


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def resolve(path):

    path = Path(path)

    if not path.is_absolute():
        path = ROOT / path

    return path.resolve()


def relative(path):

    return str(resolve(path).relative_to(ROOT))


def read_json(path):

    return json.loads(
        Path(path).read_text()
    )


def register(path, expected):

    path = resolve(path)

    check(
        f"Source available: {relative(path)}",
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
                    and all(
                        c in "0123456789abcdef"
                        for c in item.lower()
                    )
                    and key.startswith(
                        ("experiments/", "dataset/")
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

    inventory = inventory_from(document)

    check(
        f"Manifest inventory recovered: {path.name}",
        len(inventory) > 0
    )

    INVENTORIES.append(inventory)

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

    return verified_source(matches[0])


def save_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "x",
        encoding="utf-8"
    ) as handle:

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


def load_module(name, path, expected):

    path = register(path, expected)

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(module)

    return module


def boolean(values):

    values = np.asarray(values)

    if values.dtype == bool:
        return values

    strings = np.char.lower(
        values.astype(str)
    )

    check(
        "Boolean encoding valid",
        np.isin(
            strings,
            ["true", "false", "0", "1", "0.0", "1.0"]
        ).all()
    )

    return np.isin(
        strings,
        ["true", "1", "1.0"]
    )


def align(reference, other, columns):

    check(
        "Reference requirement IDs unique",
        reference["requirementID"].is_unique
    )

    check(
        "Source requirement IDs unique",
        other["requirementID"].is_unique
    )

    check(
        "Source population matches reference",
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
# EXPLORATORY EXECUTION AUTHORIZATION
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
print("08A | TRADITIONAL ACTION-RISK INFERENCE")
print("=" * 72)


check(
    "Manifest does not exist",
    not MANIFEST.exists()
)

check(
    "Prediction lock does not exist",
    not LOCK.exists()
)

for fold in [1, 2, 3]:

    destination = (
        P / f"08A_action_risk_outer_{fold:02d}.csv"
    )

    check(
        f"Fold {fold} output does not exist",
        not destination.exists()
    )


# ============================================================
# INHERITED PROVENANCE
# ============================================================

robustness_manifest = load_manifest(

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

    ROB / "outputs/validated/"
    "11_phase8_scientific_closure_manifest.json",

    "3e5a2bae3c0f4e82c31004a58ac51607"
    "549a5043a830eb249c0ef7920d717466"
)

load_manifest(

    IND / "outputs/validated/"
    "phase10_06_scientific_closure_manifest.json",

    "2968afebc1fc318c4548d101d42b08ccb"
    "3bdffc7a6bae5338d262a3a16699e12"
)

load_manifest(

    V / "05B_classifier_prediction_lock.json",

    "bb19fdb9d578b15f7baf0ea2959264f312"
    "f9bb774763958c5148eebd98e08188"
)

load_manifest(

    V / "07E_comparative_defect_error_manifest.json",

    "7d552bb47c0ac36d5a68d9d022001718"
    "7840762a26d4d9942688980706a4453c"
)

print("Inherited artifact provenance: PASS")


# ============================================================
# OPERATIONAL FEATURE UTILITIES
# ============================================================

operational = load_module(

    "dshc_extension_action_operational",

    BASE / "scripts/dshc_operational_features.py",

    "64c8197e8f7ece7c2db6944dac588720"
    "f0710dbefffb2237916333bb4a8dd116"
)

canonical = load_module(

    "dshc_extension_action_canonical",

    BASE / "scripts/dshc_canonical_features.py",

    "2d3b6af67cafe9540a77534bf2e5f08f"
    "443b40c382c75580b28fd376f496f10d"
)

check(
    "Original operational threshold preserved",
    operational.THRESHOLD == 0.5
)

taxonomy = read_json(
    frozen_file("03_hierarchical_taxonomy.json")
)

PARENTS = taxonomy[
    "parent_target_columns"
]

CHILDREN = taxonomy[
    "child_target_columns"
]

TARGETS = PARENTS + CHILDREN

check(
    "Hierarchy dimensions preserved",
    len(PARENTS) == 9
    and len(CHILDREN) == 40
    and len(set(TARGETS)) == 49
)

feature_definition = read_json(
    frozen_file(
        "07_text_feature_definition.json"
    )
)

LINGUISTIC = feature_definition[
    "feature_columns"
]

check(
    "Linguistic dimensions preserved",
    len(LINGUISTIC) == 29
)

linguistic_path = frozen_file(
    "07_primary_text_control_features.csv"
)

linguistic = pd.read_csv(
    linguistic_path,
    usecols=[
        "requirementID",
        *LINGUISTIC
    ],
    dtype=DTYPE
)

check(
    "Linguistic IDs unique",
    linguistic["requirementID"].is_unique
)

print("Operational feature sources verified")


# ============================================================
# MODEL REGISTRY
# ============================================================

registry_path = verified_source(

    ROB / "outputs/tables/"
    "08A_action_risk_model_registry.csv"
)

registry = pd.read_csv(
    registry_path
)

expected_jobs = {
    (configuration, fold, model_id)
    for configuration in CONFIGURATIONS
    for fold in [1, 2, 3]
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
    "All 48 registered model jobs available",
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

    path = verified_source(row.model_path)

    check(
        f"Registry model hash: {identity}",
        sha256(path) == row.sha256
    )

    bundle = joblib.load(path)

    estimator, action = MODELS[row.model_id]

    dimensions = (
        155 if estimator == "E03"
        else 156
    )

    columns = bundle[
        "feature_columns"
    ]

    check(
        f"Model identity: {identity}",
        bundle["configuration"]
        == row.configuration
        and bundle["outer_fold"]
        == int(row.outer_fold)
        and bundle["model_id"]
        == row.model_id
    )

    check(
        f"Model action: {identity}",
        str(bundle["action"]).upper()
        == action
    )

    check(
        f"Model dimensions: {identity}",
        len(columns) == dimensions
        and len(set(columns)) == dimensions
    )

    check(
        f"No prohibited model features: {identity}",
        not any(
            name.startswith(
                ("gold_", "realized_")
            )
            for name in columns
        )
    )

    check(
        f"Ridge model status: {identity}",
        bundle["fit_status"] == "FITTED_RIDGE"
        and bundle["model"].alpha == 1.0
    )

    check(
        f"Original model authorization unchanged: {identity}",
        bundle[
            "independent_prediction_authorized"
        ] is False
    )

    bundles[identity] = bundle

print("Original action-risk models verified: 48")


# ============================================================
# FEATURE RECONSTRUCTION
# ============================================================

def reconstruct(frame, linguistic_values, defects):

    thresholds = frame[
        "classification_threshold"
    ].unique()

    check(
        "Single registered classification threshold",
        len(thresholds) == 1
    )

    threshold = float(thresholds[0])

    check(
        "Classification threshold valid",
        0 < threshold < 1
    )

    probabilities = frame[
        [f"prob__{target}" for target in TARGETS]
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
        "Classifier array dimensions",
        probabilities.shape
        == trainable.shape
        == prevalence.shape
        == predictions.shape
        == (len(frame), 49)
    )

    check(
        "Valid classifier probabilities",
        np.isfinite(probabilities).all()
        and (
            (probabilities >= 0)
            & (probabilities <= 1)
        ).all()
    )

    check(
        "Valid training prevalence",
        np.isfinite(prevalence).all()
        and (
            (prevalence >= 0)
            & (prevalence <= 1)
        ).all()
    )

    check(
        "Threshold predictions reproduced",
        np.array_equal(
            predictions,
            (probabilities >= threshold)
            & trainable
        )
    )

    check(
        "Valid defect probabilities",
        np.isfinite(defects).all()
        and (
            (defects >= 0)
            & (defects <= 1)
        ).all()
    )

    previous_threshold = operational.THRESHOLD

    try:

        operational.THRESHOLD = threshold

        built = operational.build_features(

            probabilities=probabilities,

            trainable=trainable,

            prevalence=prevalence,

            linguistic=linguistic_values,

            defect_probability=defects,

            target_names=TARGETS,

            linguistic_names=LINGUISTIC,

            parent_count=9
        )

    finally:

        operational.THRESHOLD = (
            previous_threshold
        )

    check(
        "Threshold restored",
        operational.THRESHOLD
        == previous_threshold
    )

    check(
        "Shared conventional features identical",
        built["E03"].equals(
            built["E04"][
                built["E03"].columns
            ]
        )
    )

    fine = predictions[:, 9:].any(axis=1)

    parent = (
        predictions[:, :9].any(axis=1)
        | fine
    )

    return built, fine, parent


# ============================================================
# EXPLORATORY NUMERICAL INFERENCE
# ============================================================

def predict_action_risk(
    bundle,
    features,
    eligible,
    fold,
    configuration
):

    # Separate extension interface.
    # Original model guards and artifacts remain unchanged.

    check(
        "Exploratory inference approved",
        args.approve_exploratory_inference
    )

    check(
        "Action model identity preserved",
        bundle["outer_fold"] == fold
        and bundle["configuration"]
        == configuration
    )

    check(
        "Exact feature order preserved",
        features.columns.tolist()
        == bundle["feature_columns"]
    )

    x = features.to_numpy(dtype=float)

    eligible = np.asarray(
        eligible,
        dtype=bool
    )

    check(
        "Valid risk inference inputs",
        np.isfinite(x).all()
        and eligible.shape == (len(x),)
    )

    raw = np.full(
        len(x),
        np.nan
    )

    if eligible.any():

        z = bundle["scaler"].transform(
            x[eligible]
        )

        raw[eligible] = (
            bundle["model"].predict(z)
        )

    check(
        "Eligible action risks finite",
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
        "Ineligible risks undefined",
        np.isnan(raw[~eligible]).all()
        and np.isnan(
            clipped[~eligible]
        ).all()
    )

    return raw, clipped


# ============================================================
# B02 ORIGINAL RISK COLUMN RECOVERY
# ============================================================

def risk_column(columns, model_id):

    if model_id not in MODELS:
        raise ValueError(
            f"Unknown action-risk model: {model_id}"
        )

    check(
        f"Original clipped risk column: {model_id}",
        model_id in columns
    )

    check(
        f"Original raw risk column: {model_id}",
        f"{model_id}_raw" in columns
    )

    return model_id


# ============================================================
# HELD-OUT ACTION-RISK INFERENCE
# ============================================================

outputs = {}

profiles = []

reproductions = []

heldout_ids = set()

print("\nStarting traditional action-risk inference")

for fold in [1, 2, 3]:

    predictions_path = verified_source(

        EXT / "outputs/predictions/coverage_aware"
        / f"05B_classifier_predictions_outer_{fold:02d}.csv"
    )

    original_path = verified_source(

        IND / "outputs/predictions/locked"
        / f"test_outer_{fold:02d}_predictions.csv"
    )

    predictions = pd.read_csv(
        predictions_path,
        dtype=DTYPE
    )

    check(
        "No gold columns in classifier predictions",
        not any(
            column.startswith("gold_")
            for column in predictions.columns
        )
    )

    header = pd.read_csv(
        original_path,
        nrows=0
    ).columns.tolist()

    original_columns = {
        model_id: risk_column(
            header,
            model_id
        )
        for model_id in MODELS
    }

    usecols = [
        *META,
        "D02_probability",
        "fine_eligible",
        "parent_eligible",
        *original_columns.values()
    ]

    original = pd.read_csv(

        original_path,

        usecols=usecols,

        dtype=DTYPE
    )

    n = EXPECTED_RECORDS[fold]

    check(
        f"Fold {fold} original population",
        len(original) == n
        and original["requirementID"].is_unique
    )

    check(
        f"Fold {fold} held-out identity",
        original["outer_fold"].eq(fold).all()
    )

    ids = set(
        original["requirementID"]
    )

    check(
        "Outer test folds disjoint",
        not heldout_ids.intersection(ids)
    )

    heldout_ids.update(ids)

    check(
        "Four configurations registered",
        set(predictions["configuration"])
        == set(CONFIGURATIONS)
        and len(predictions) == 4 * n
    )

    fold_outputs = []

    for configuration in CONFIGURATIONS:

        frame = predictions.loc[

            predictions["configuration"]
            == configuration

        ].copy().reset_index(drop=True)

        check(
            "Exploratory held-out role",
            frame["role"].eq("test").all()
        )

        check(
            "Classifier fold identity",
            len(frame) == n
            and frame["outer_fold"].eq(fold).all()
        )

        reference = align(
            frame,
            original,
            META
        )

        linguistic_subset = linguistic.loc[

            linguistic["requirementID"].isin(
                frame["requirementID"]
            )
        ]

        aligned_linguistic = align(

            frame,

            linguistic_subset,

            ["requirementID"]
        )

        linguistic_values = aligned_linguistic[
            LINGUISTIC
        ].to_numpy(dtype=float)

        defects = reference[
            "D02_probability"
        ].to_numpy(dtype=float)

        built, fine, parent = reconstruct(

            frame,

            linguistic_values,

            defects
        )

        output = frame[
            [
                *META,
                "configuration",
                "classification_threshold"
            ]
        ].copy()

        output["role"] = "test"

        output["analysis_role"] = "EXPLORATORY"

        output["D02_probability"] = defects

        output["fine_eligible"] = fine

        output["parent_eligible"] = parent

        output["automated_eligible"] = (
            fine | parent
        )

        if configuration == "B02":

            check(
                "Original B02 fine eligibility reproduced",
                np.array_equal(
                    fine,
                    boolean(
                        reference["fine_eligible"]
                    )
                )
            )

            check(
                "Original B02 parent eligibility reproduced",
                np.array_equal(
                    parent,
                    boolean(
                        reference["parent_eligible"]
                    )
                )
            )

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

                fold,

                configuration
            )

            output[
                f"{model_id}_raw_risk"
            ] = raw

            output[
                f"{model_id}_risk"
            ] = clipped

            profiles.append({

                "configuration": configuration,

                "outer_fold": fold,

                "model_id": model_id,

                "action": action,

                "features": features.shape[1],

                "records": n,

                "eligible_records": int(
                    eligible.sum()
                ),

                "mean_predicted_risk": (
                    float(clipped[eligible].mean())
                    if eligible.any()
                    else np.nan
                ),

                "clipped_low_records": int(
                    (raw[eligible] < 0).sum()
                ),

                "clipped_high_records": int(
                    (raw[eligible] > 1).sum()
                )
            })

            if configuration == "B02":

                expected = reference[

                    original_columns[model_id]

                ].to_numpy(dtype=float)

                reproduced = np.allclose(

                    expected,

                    clipped,

                    atol=1e-12,

                    rtol=0,

                    equal_nan=True
                )

                check(
                    f"B02 risk reproduction: "
                    f"fold {fold}/{model_id}",
                    reproduced
                )

                difference = (

                    float(
                        np.max(
                            np.abs(
                                expected[eligible]
                                - clipped[eligible]
                            )
                        )
                    )

                    if eligible.any()

                    else 0.0
                )

                reproductions.append({

                    "outer_fold": fold,

                    "model_id": model_id,

                    "eligible_records": int(
                        eligible.sum()
                    ),

                    "maximum_absolute_difference":
                        difference,

                    "reproduced": bool(reproduced)
                })

        fold_outputs.append(output)

        print(
            f"Fold {fold} | {configuration} | "
            f"Records={n} | "
            f"Fine={fine.sum()} | "
            f"Parent={parent.sum()} | PASS"
        )

    outputs[fold] = pd.concat(

        fold_outputs,

        ignore_index=True
    )


# ============================================================
# FINAL PREDICTION VALIDATION
# ============================================================

check(
    "Complete held-out population",
    len(heldout_ids) == 1726
)

check(
    "All action-risk model profiles produced",
    len(profiles) == 48
)

check(
    "All original B02 risk reproductions passed",
    len(reproductions) == 12
    and all(
        row["reproduced"]
        for row in reproductions
    )
)

combined = pd.concat(

    outputs.values(),

    ignore_index=True
)

check(
    "Complete four-configuration predictions",
    len(combined) == 6904
)

check(
    "Unique configuration/fold/requirement identity",
    not combined.duplicated(
        [
            "configuration",
            "outer_fold",
            "requirementID"
        ]
    ).any()
)

check(
    "No gold outcomes in exported predictions",
    not any(
        column.startswith(
            ("gold_", "realized_")
        )
        for column in combined.columns
    )
)


# ============================================================
# PREDICTION LOCK
# ============================================================

prediction_artifacts = []

for fold, frame in outputs.items():

    path = (
        P / f"08A_action_risk_outer_{fold:02d}.csv"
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
        f"Risk predictions locked"
    )

save_json(

    LOCK,

    {
        "research_name": "DSHC",

        "phase": 11,

        "status": "PREDICTIONS_LOCKED",

        "analysis_role": "EXPLORATORY",

        "configurations": CONFIGURATIONS,

        "records": 6904,

        "heldout_requirements": 1726,

        "models_reused": 48,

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
# COVERAGE PROFILES
# ============================================================

coverage = []

for configuration in CONFIGURATIONS:

    for fold in [1, 2, 3]:

        subset = combined.loc[

            combined["configuration"].eq(
                configuration
            )

            & combined["outer_fold"].eq(fold)
        ]

        n = len(subset)

        eligible = int(
            subset["automated_eligible"].sum()
        )

        required = int(
            np.ceil(0.8 * n)
        )

        coverage.append({

            "configuration": configuration,

            "outer_fold": fold,

            "records": n,

            "fine_eligible": int(
                subset["fine_eligible"].sum()
            ),

            "parent_eligible": int(
                subset["parent_eligible"].sum()
            ),

            "automated_eligible": eligible,

            "maximum_coverage": eligible / n,

            "required_80": required,

            "coverage_80_feasible":
                eligible >= required
        })

coverage_frame = pd.DataFrame(coverage)

profile_frame = pd.DataFrame(profiles)

reproduction_frame = pd.DataFrame(
    reproductions
)

save_csv(

    T / "08A_action_risk_inference_profiles.csv",

    profile_frame
)

save_csv(

    T / "08A_action_risk_coverage_profiles.csv",

    coverage_frame
)

save_csv(

    T / "08A_B02_risk_reproduction.csv",

    reproduction_frame
)

save_csv(

    V / "08A_action_risk_validation_checks.csv",

    pd.DataFrame(CHECKS)
)


# ============================================================
# FINAL MANIFEST
# ============================================================

failed = sum(

    not item["passed"]

    for item in CHECKS
)

maximum_difference = float(

    reproduction_frame[
        "maximum_absolute_difference"
    ].max()
)

save_json(

    MANIFEST,

    {
        "research_name": "DSHC",

        "phase": 11,

        "script": "08A",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "analysis_role": "EXPLORATORY",

        "classifier_configurations": 4,

        "action_risk_models_reused": 48,

        "heldout_requirements": 1726,

        "prediction_records": 6904,

        "action_risk_slots": 27616,

        "original_B02_risk_reproductions": 12,

        "maximum_B02_reproduction_difference":
            maximum_difference,

        "gold_outcomes_loaded": False,

        "hierarchical_losses_evaluated": False,

        "additional_model_training": False,

        "original_model_guards_modified": False,

        "original_phase10_preserved": True,

        "frozen_artifacts_modified": False,

        "validation_checks": len(CHECKS),

        "failed_validation_checks": failed,

        "prediction_lock_sha256": lock_digest,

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

print("08A | FINAL ACTION-RISK INFERENCE SUMMARY")

print("=" * 72)

print("Classifier configurations       : 4")
print("Original action-risk models     : 48")
print("Held-out requirements           : 1726")
print("Locked prediction records       : 6904")
print("Action-risk prediction slots    : 27616")
print("Original B02 risk reproductions : 12/12")

print(
    "Maximum reproduction difference : "
    f"{maximum_difference:.3e}"
)

print(
    f"Validation checks               : "
    f"{len(CHECKS)}"
)

print(
    f"Failed validation checks        : "
    f"{failed}"
)

print("\nACTION-RISK COVERAGE PROFILES")

print(
    coverage_frame.to_string(
        index=False
    )
)

print("\nB02 RISK REPRODUCTION")

print(
    reproduction_frame.to_string(
        index=False
    )
)

print("\nRESEARCH STATUS")

print("Traditional action-risk inference : COMPLETED")
print("Original action-risk models       : REUSED")
print("Original B02 reproduction         : PASS")
print("Held-out action-risk predictions  : LOCKED")
print("Gold outcomes loaded              : NO")
print("Realized hierarchical evaluation : PENDING")
print("Additional model training         : NO")
print("Original Phase 10 conclusions     : PRESERVED")
print("Research role                     : EXPLORATORY")
print("Frozen artifacts modified         : NO")

print("\nPREDICTION LOCK CHECKSUM")

print(lock_digest)

print("\nMANIFEST CHECKSUM")

print(sha256(MANIFEST))

print("\n" + "=" * 72)

print("08A | TRADITIONAL ACTION-RISK INFERENCE COMPLETED")

print("=" * 72)
