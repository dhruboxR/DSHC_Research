import argparse
import ast
import hashlib
import json

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--approve-training",
    action="store_true"
)

args = parser.parse_args()

ROOT = Path.cwd()

WORK = ROOT / "experiments/robustness"

OUTPUT = WORK / "outputs"

TABLES = OUTPUT / "tables"
VALIDATED = OUTPUT / "validated"
CONFIGS = WORK / "configs"

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

SELECTIVE = (
    ROOT /
    "experiments/selective_classification"
)

for directory in [TABLES, VALIDATED, CONFIGS]:
    directory.mkdir(parents=True, exist_ok=True)

CONFIGURATIONS = [
    "B02",
    "R-B01",
    "R-B02",
    "R-B03"
]

FOLDS = [1, 2, 3]

EXPECTED_RECORDS = {
    1: 860,
    2: 934,
    3: 779
}

MODELS = {
    "AR01": {
        "action": "FINE",
        "features": "E03",
        "dimensions": 155
    },
    "AR02": {
        "action": "PARENT",
        "features": "E03",
        "dimensions": 155
    },
    "AR03": {
        "action": "FINE",
        "features": "E04",
        "dimensions": 156
    },
    "AR04": {
        "action": "PARENT",
        "features": "E04",
        "dimensions": 156
    }
}

META = [
    "requirementID",
    "projectID",
    "leakage_group",
    "outer_fold",
    "crossfit_fold"
]

KEYS = [
    "outer_fold",
    "crossfit_fold",
    "requirementID"
]

DEFECT_FEATURE = (
    "predicted_non_conformance_probability"
)

CHECKS = []
SAVED = []
VERIFIED = {}


# ============================================================
# UTILITIES
# ============================================================

def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "validation": name,
        "passed": passed
    })

    if not passed:
        raise RuntimeError(name)


def relative(path):
    return str(path.relative_to(ROOT))


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):

    check(
        f"JSON exists: {relative(path)}",
        path.is_file()
    )

    return json.loads(path.read_text())


def save_json(data, path):

    path.write_text(
        json.dumps(data, indent=2) + "\n"
    )

    SAVED.append(path)


def save_csv(data, path):

    pd.DataFrame(data).to_csv(
        path,
        index=False
    )

    SAVED.append(path)


def read_csv(path):

    check(
        f"CSV exists: {relative(path)}",
        path.is_file()
    )

    frame = pd.read_csv(
        path,
        dtype={
            "requirementID": str,
            "projectID": str,
            "leakage_group": str
        }
    )

    for col in ["outer_fold", "crossfit_fold"]:

        if col in frame.columns:
            frame[col] = frame[col].astype(int)

    return frame


def as_boolean(values):

    normalized = (
        values.astype(str)
        .str.strip()
        .str.lower()
    )

    check(
        "Eligibility representation valid",
        normalized.isin(
            ["true", "false", "1", "0"]
        ).all()
    )

    return normalized.isin(["true", "1"])


def verify_manifest(path):

    manifest = read_json(path)

    check(
        f"Manifest passed: {relative(path)}",
        manifest.get(
            "all_validation_checks_passed",
            manifest.get("validation_passed", False)
        ) is True
    )

    artifacts = manifest.get(
        "exported_artifacts"
    )

    check(
        f"Exported artifacts available: {relative(path)}",
        isinstance(artifacts, (list, dict))
        and len(artifacts) > 0
    )

    if isinstance(artifacts, dict):

        artifacts = [
            {
                "path": name,
                "sha256": (
                    value["sha256"]
                    if isinstance(value, dict)
                    else value
                )
            }
            for name, value in artifacts.items()
        ]

    for item in artifacts:

        target = ROOT / item["path"]

        check(
            f"Inherited artifact exists: {item['path']}",
            target.is_file()
        )

        actual = sha256(target)

        check(
            f"Inherited checksum: {item['path']}",
            actual == item["sha256"]
        )

        VERIFIED[relative(target)] = actual

    return manifest


# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 8 | ABLATION AND ROBUSTNESS EVALUATION")
print("08 | ROBUSTNESS ACTION-RISK PROTOCOL")
print("=" * 72)

manifest_07a = (
    VALIDATED /
    "07A_robustness_error_estimator_manifest.json"
)

verify_manifest(manifest_07a)

for prefix in ["05_", "06A_", "07_"]:

    matches = sorted(
        VALIDATED.glob(f"{prefix}*manifest.json")
    )

    check(
        f"Unique prerequisite manifest: {prefix}",
        len(matches) == 1
    )

    verify_manifest(matches[0])


# ============================================================
# 2. FROZEN RELEASE VERIFICATION
# ============================================================

release_path = (
    FREEZE / "DSHC_v1_release_manifest.json"
)

release = read_json(release_path)

release_hash = sha256(release_path)

check(
    "Frozen release manifest checksum",
    release_hash ==
    "a109f60d8e1aec0cf51440acf0724379ab0724a81796bf8dbb37790d8d81511b"
)

frozen_artifacts = release["artifacts"]

check(
    "Frozen artifact count",
    len(frozen_artifacts) == 422
)

FROZEN_HASHES = {}

for item in frozen_artifacts:

    path = FREEZE / item["path"]

    check(
        f"Frozen artifact exists: {item['path']}",
        path.is_file()
    )

    actual = sha256(path)

    check(
        f"Frozen checksum: {item['path']}",
        actual == item["sha256"]
    )

    FROZEN_HASHES[path] = actual


# ============================================================
# 3. RECOVER FROZEN ACTION-RISK SPECIFICATION
# ============================================================

matches = list(
    FREEZE.rglob(
        "11C_final_experimental_specification.json"
    )
)

check(
    "Unique frozen experimental specification",
    len(matches) == 1
)

specification_path = matches[0]

check(
    "Specification belongs to frozen inventory",
    specification_path in FROZEN_HASHES
)

specification = read_json(
    specification_path
)

risk_config = specification[
    "action_risk_configuration"
]

expected_risk_config = {

    "estimator": "Ridge regression",

    "regularization_alpha": 1.0,

    "fit_intercept": True,

    "feature_scaling": "StandardScaler",

    "hyperparameter_tuning": False,

    "prediction_range": [0, 1],

    "prediction_clipping": True,

    "minimum_eligible_training_records": 50,

    "minimum_eligible_training_components": 10,

    "primary_action_score_recalibration": False,

    "gold_defects_operational_inputs": False,

    "calibration_used_for_action_model_fitting": False,

    "test_used_for_action_model_fitting": False
}

for key, expected in expected_risk_config.items():

    check(
        f"Frozen action-risk configuration: {key}",
        risk_config[key] == expected
    )


# ============================================================
# 4. RECOVER ORIGINAL PHASE 7 IMPLEMENTATION
# ============================================================

source_audit = []

registered_source_matches = []

for path in sorted(
    (SELECTIVE / "scripts").glob("*.py")
):

    source = path.read_text()

    tree = ast.parse(source)

    functions = [
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    ]

    classes = [
        node.name
        for node in tree.body
        if isinstance(node, ast.ClassDef)
    ]

    relevant = (
        "Ridge" in source
        or "AR01" in source
        or "AR03" in source
    )

    if relevant:

        source_audit.append({
            "source": relative(path),
            "sha256": sha256(path),
            "functions": ";".join(functions),
            "classes": ";".join(classes),
            "contains_ridge": "Ridge" in source,
            "contains_scaler": "StandardScaler" in source
        })

    if (
        "Ridge" in source
        and "StandardScaler" in source
        and classes
    ):

        registered_source_matches.append(path)

check(
    "Original action-risk implementation recovered",
    len(registered_source_matches) >= 1
)


# ============================================================
# 5. LOAD ROBUSTNESS ACTION SUPERVISION
# ============================================================

loss_path = (
    OUTPUT / "metrics" /
    "05_robustness_action_loss_supervision.csv"
)

losses = read_csv(loss_path)

required_loss_columns = KEYS + [
    "configuration",
    "backoff_cost",
    "fine_eligible",
    "parent_eligible",
    "fine_loss",
    "parent_loss"
]

check(
    "Action supervision schema",
    set(required_loss_columns) <= set(losses.columns)
)

check(
    "All action-loss records available",
    len(losses) == 30876
)

check(
    "Registered classifier configurations",
    set(losses["configuration"]) ==
    set(CONFIGURATIONS)
)

check(
    "Registered backoff costs",
    set(losses["backoff_cost"]) ==
    {0.25, 0.5, 0.75}
)

# Train only on the primary loss specification.

primary_losses = losses.loc[
    np.isclose(losses["backoff_cost"], 0.5)
].copy()

check(
    "Primary action supervision count",
    len(primary_losses) == 10292
)

check(
    "Primary supervision keys unique",
    not primary_losses.duplicated(
        ["configuration"] + KEYS
    ).any()
)

for action in ["fine", "parent"]:

    eligible = as_boolean(
        primary_losses[f"{action}_eligible"]
    )

    target = primary_losses[f"{action}_loss"]

    check(
        f"{action}: eligible losses finite",
        np.isfinite(target[eligible]).all()
    )

    check(
        f"{action}: eligible losses within range",
        target[eligible].between(0, 1).all()
    )

    check(
        f"{action}: ineligible losses undefined",
        target[~eligible].isna().all()
    )


# ============================================================
# 6. VALIDATE MATCHED ACTION-RISK TRAINING MATRICES
# ============================================================

training_plan = []
support_profiles = []
feature_profiles = []

for configuration in CONFIGURATIONS:

    for fold in FOLDS:

        prefix = f"{configuration}/Fold {fold}"

        subset = primary_losses.loc[
            (
                primary_losses["configuration"]
                == configuration
            )
            & (
                primary_losses["outer_fold"] == fold
            )
        ].copy()

        check(
            f"{prefix}: expected supervision population",
            len(subset) == EXPECTED_RECORDS[fold]
        )

        matrices = {}
        feature_columns = {}
        feature_paths = {}

        for estimator, dimensions in [
            ("E03", 155),
            ("E04", 156)
        ]:

            path = (
                OUTPUT / "features" /
                f"fold_{fold}" /
                configuration /
                f"06A_{estimator}_features.csv"
            )

            check(
                f"{prefix}/{estimator}: registered artifact",
                relative(path) in VERIFIED
            )

            frame = read_csv(path)

            check(
                f"{prefix}/{estimator}: metadata available",
                set(META) <= set(frame.columns)
            )

            check(
                f"{prefix}/{estimator}: record count",
                len(frame) == EXPECTED_RECORDS[fold]
            )

            check(
                f"{prefix}/{estimator}: unique keys",
                not frame.duplicated(KEYS).any()
            )

            check(
                f"{prefix}/{estimator}: valid fold",
                frame["outer_fold"].eq(fold).all()
            )

            check(
                f"{prefix}/{estimator}: component IDs",
                frame["leakage_group"].notna().all()
            )

            columns = [
                column for column in frame.columns
                if column not in META
            ]

            check(
                f"{prefix}/{estimator}: dimensions",
                len(columns) == dimensions
            )

            check(
                f"{prefix}/{estimator}: no gold inputs",
                not any(
                    name.startswith("gold_")
                    for name in columns
                )
            )

            check(
                f"{prefix}/{estimator}: finite features",
                np.isfinite(
                    frame[columns].to_numpy(dtype=float)
                ).all()
            )

            frame = frame.sort_values(
                KEYS
            ).reset_index(drop=True)

            matrices[estimator] = frame

            feature_columns[estimator] = columns

            feature_paths[estimator] = path

            feature_profiles.append({
                "configuration": configuration,
                "outer_fold": fold,
                "estimator": estimator,
                "records": len(frame),
                "dimensions": dimensions,
                "source": relative(path),
                "sha256": sha256(path)
            })

        e03 = matrices["E03"]
        e04 = matrices["E04"]

        check(
            f"{prefix}: identical metadata",
            e03[META].equals(e04[META])
        )

        common = feature_columns["E03"]

        check(
            f"{prefix}: matched feature schema",
            feature_columns["E04"] ==
            common + [DEFECT_FEATURE]
        )

        check(
            f"{prefix}: identical shared features",
            np.array_equal(
                e03[common].to_numpy(),
                e04[common].to_numpy()
            )
        )

        check(
            f"{prefix}: valid defect probability",
            e04[DEFECT_FEATURE].between(0, 1).all()
        )

        aligned = e03[META].merge(
            subset,
            on=KEYS,
            how="left",
            validate="one_to_one",
            indicator=True
        )

        check(
            f"{prefix}: exact supervision alignment",
            len(aligned) == EXPECTED_RECORDS[fold]
            and aligned["_merge"].eq("both").all()
        )

        fine = as_boolean(
            aligned["fine_eligible"]
        )

        parent = as_boolean(
            aligned["parent_eligible"]
        )

        check(
            f"{prefix}: FINE implies PARENT eligibility",
            (~fine | parent).all()
        )

        for action in ["FINE", "PARENT"]:

            action_key = action.lower()

            eligible = as_boolean(
                aligned[f"{action_key}_eligible"]
            )

            target = aligned.loc[
                eligible,
                f"{action_key}_loss"
            ].to_numpy(dtype=float)

            records = int(eligible.sum())

            components = int(
                aligned.loc[
                    eligible,
                    "leakage_group"
                ].nunique()
            )

            support_pass = (
                records >= 50
                and components >= 10
            )

            target_variation = (
                len(np.unique(target))
                if records else 0
            )

            if not support_pass:
                fit_status = "UNAVAILABLE"

            elif target_variation == 1:
                fit_status = "CONSTANT_MEAN_FALLBACK"

            else:
                fit_status = "RIDGE_FIT"

            support_profiles.append({
                "configuration": configuration,
                "outer_fold": fold,
                "action": action,
                "eligible_records": records,
                "eligible_components": components,
                "unique_loss_values": target_variation,
                "mean_observed_loss": (
                    float(target.mean())
                    if records else np.nan
                ),
                "support_pass": support_pass,
                "planned_fit_status": fit_status
            })

            for model_id, model_config in MODELS.items():

                if model_config["action"] != action:
                    continue

                estimator = model_config["features"]

                training_plan.append({
                    "configuration": configuration,
                    "outer_fold": fold,
                    "model_id": model_id,
                    "action": action,
                    "feature_estimator": estimator,
                    "feature_dimensions":
                        model_config["dimensions"],
                    "feature_source":
                        relative(feature_paths[estimator]),
                    "feature_sha256":
                        sha256(feature_paths[estimator]),
                    "supervision_source":
                        relative(loss_path),
                    "supervision_sha256":
                        sha256(loss_path),
                    "backoff_cost": 0.5,
                    "eligible_records": records,
                    "eligible_components": components,
                    "planned_fit_status": fit_status,
                    "support_pass": support_pass,
                    "training_authorized": (
                        args.approve_training
                        and support_pass
                    ),
                    "role": "development_oof"
                })


# ============================================================
# 7. RECONCILE EXPECTED ELIGIBILITY
# ============================================================

support = pd.DataFrame(support_profiles)

plan = pd.DataFrame(training_plan)

check(
    "Expected action population profiles",
    len(support) == 24
)

check(
    "Expected model configurations",
    len(plan) == 48
)

check(
    "Unique model training jobs",
    not plan.duplicated([
        "configuration",
        "outer_fold",
        "model_id"
    ]).any()
)

expected_eligibility = {

    "B02": {
        "FINE": 552,
        "PARENT": 976
    },

    "R-B01": {
        "FINE": 1076,
        "PARENT": 1585
    },

    "R-B02": {
        "FINE": 2232,
        "PARENT": 2526
    },

    "R-B03": {
        "FINE": 2213,
        "PARENT": 2495
    }
}

for configuration, actions in (
    expected_eligibility.items()
):

    for action, expected in actions.items():

        count = support.loc[
            (
                support["configuration"]
                == configuration
            )
            & (
                support["action"] == action
            ),
            "eligible_records"
        ].sum()

        check(
            f"{configuration}/{action}: original eligibility",
            count == expected
        )

# Ensure both methods share the same available action set.

for configuration in CONFIGURATIONS:

    for fold in FOLDS:

        jobs = plan.loc[
            (
                plan["configuration"]
                == configuration
            )
            & (
                plan["outer_fold"] == fold
            )
        ].set_index("model_id")

        for conventional, informed in [
            ("AR01", "AR03"),
            ("AR02", "AR04")
        ]:

            for col in [
                "eligible_records",
                "eligible_components",
                "support_pass",
                "planned_fit_status"
            ]:

                check(
                    f"{configuration}/{fold}/{col}: "
                    f"{conventional} vs {informed}",
                    jobs.loc[conventional, col] ==
                    jobs.loc[informed, col]
                )


# ============================================================
# 8. REGISTER AUTHORIZATION
# ============================================================

ridge_fits = int(
    plan["planned_fit_status"].eq("RIDGE_FIT").sum()
)

fallback_models = int(
    plan["planned_fit_status"].eq(
        "CONSTANT_MEAN_FALLBACK"
    ).sum()
)

unavailable_models = int(
    plan["planned_fit_status"].eq("UNAVAILABLE").sum()
)

authorization = {

    "research_name": "DSHC",

    "protocol_id": "PHASE8_ACTION_RISK_ROBUSTNESS",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "researcher_explicit_approval":
        args.approve_training,

    "development_action_risk_training_authorized":
        args.approve_training,

    "classifier_configurations":
        CONFIGURATIONS,

    "outer_folds": FOLDS,

    "model_configurations": MODELS,

    "action_risk_configuration": risk_config,

    "maximum_registered_models": 48,

    "planned_ridge_fits": ridge_fits,

    "planned_constant_fallback_models":
        fallback_models,

    "unavailable_models": unavailable_models,

    "primary_backoff_cost": 0.5,

    "primary_classifier": "B02",

    "primary_defect_predictor": "D02",

    "primary_comparison": ["S04", "S05"],

    "primary_coverage": 0.8,

    "robustness_only": True,

    "fitted_error_scores_used_as_features": False,

    "gold_operational_inputs": False,

    "empirical_policy_selection_authorized": False,

    "independent_evaluation_authorized": False,

    "formal_hypothesis_testing_authorized": False,

    "reserved_calibration_access_authorized": False,

    "outer_test_access_authorized": False,

    "frozen_release_manifest_sha256": release_hash,

    "model_training_performed": False
}


# ============================================================
# 9. FINAL INTEGRITY VALIDATION
# ============================================================

for path, expected in FROZEN_HASHES.items():

    check(
        f"Frozen artifact preserved: {relative(path)}",
        sha256(path) == expected
    )

for name, expected in VERIFIED.items():

    check(
        f"Inherited artifact preserved: {name}",
        sha256(ROOT / name) == expected
    )

check(
    "Frozen release manifest preserved",
    sha256(release_path) == release_hash
)


# ============================================================
# 10. SAVE OUTPUTS
# ============================================================

save_csv(
    plan,
    TABLES / "08_action_risk_training_plan.csv"
)

save_csv(
    support,
    TABLES / "08_action_training_support.csv"
)

save_csv(
    feature_profiles,
    TABLES / "08_action_risk_feature_profiles.csv"
)

save_csv(
    source_audit,
    TABLES / "08_action_risk_source_audit.csv"
)

save_json(
    authorization,
    CONFIGS / "08_action_risk_authorization.json"
)

save_csv(
    CHECKS,
    TABLES / "08_action_risk_validation_checks.csv"
)

manifest = {

    "script": "08_action_risk_protocol",

    "protocol_registered": True,

    "all_validation_checks_passed": True,

    "researcher_explicit_approval":
        args.approve_training,

    "development_action_risk_training_authorized":
        args.approve_training,

    "registered_models": len(plan),

    "planned_ridge_fits": ridge_fits,

    "constant_fallback_models": fallback_models,

    "unavailable_models": unavailable_models,

    "frozen_artifacts_verified":
        len(FROZEN_HASHES),

    "validation_checks": len(CHECKS),

    "model_training_performed": False,

    "exported_artifacts": [
        {
            "path": relative(path),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]
}

save_json(
    manifest,
    VALIDATED / "08_action_risk_protocol_manifest.json"
)


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

status = (
    "AUTHORIZED"
    if args.approve_training
    else "PENDING APPROVAL"
)

print("\n" + "=" * 72)
print("08 | FINAL ROBUSTNESS ACTION-RISK PROTOCOL SUMMARY")
print("=" * 72)

print(
    f"Inherited artifacts verified : "
    f"{len(VERIFIED)}"
)

print(
    f"Frozen artifacts verified    : "
    f"{len(FROZEN_HASHES)}"
)

print("Classifier configurations    : 4")
print("Action-risk configurations   : 4")
print("Outer development folds      : 3")

print(
    f"Action population profiles   : "
    f"{len(support)}"
)

print(
    f"Training support passes      : "
    f"{int(support['support_pass'].sum())}/24"
)

print(f"Registered model jobs        : {len(plan)}")
print(f"Planned Ridge fits           : {ridge_fits}")
print(f"Constant fallback models     : {fallback_models}")
print(f"Unavailable models           : {unavailable_models}")
print(f"Validation checks            : {len(CHECKS)}")
print("Failed validation checks     : 0")

print("\nACTION TRAINING SUPPORT")

print(
    support[
        [
            "configuration",
            "outer_fold",
            "action",
            "eligible_records",
            "eligible_components",
            "support_pass"
        ]
    ].to_string(index=False)
)

print("\nRESEARCH STATUS")
print("Action-risk protocol         : REGISTERED")
print("Frozen Ridge configuration   : PRESERVED")
print("Matched action supervision   : VALIDATED")
print("Matched features             : VALIDATED")
print(f"Action-risk training         : {status}")
print("Actual model training        : NO")
print("Empirical policy selection   : BLOCKED")
print("Primary classifier           : B02 PRESERVED")
print("Primary comparison           : S04 VS S05 PRESERVED")
print("Primary coverage target      : 80% PRESERVED")
print("Primary hypotheses H1/H2/H3   : UNTESTED")
print("Formal hypothesis testing    : BLOCKED")
print("Reserved calibration access  : BLOCKED")
print("Outer test access            : BLOCKED")
print("Frozen artifacts modified    : NO")

print("\nRECOVERED ACTION-RISK UTILITIES")

for path in registered_source_matches:
    print(relative(path))

print("=" * 72)
print("08 | ROBUSTNESS ACTION-RISK PROTOCOL COMPLETED")
print("=" * 72)
