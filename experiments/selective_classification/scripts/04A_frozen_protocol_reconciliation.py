from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.util
import sys
import json

import numpy as np
import pandas as pd


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

BASE = ROOT / "experiments/baselines"
ASSOC = ROOT / "experiments/defect_error_association"
ERROR = ROOT / "experiments/error_prediction"
WORK = ROOT / "experiments/selective_classification"

OUT = WORK / "outputs"
V = OUT / "validated"
T = OUT / "tables"
C = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

META = [
    "outer_fold", "crossfit_fold",
    "requirementID", "projectID", "leakage_group"
]

FOLDS = {1: 860, 2: 934, 3: 779}

CHECKS, SAVED, VERIFIED = [], [], {}

parser = argparse.ArgumentParser()

parser.add_argument(
    "--authorize-training",
    action="store_true"
)

args = parser.parse_args()
APPROVED = args.authorize_training


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    return pd.read_csv(
        path,
        dtype={
            "requirementID": str,
            "projectID": str,
            "leakage_group": str
        },
        keep_default_na=False
    )


def check(name, condition):
    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL"
    })

    if not passed:
        raise RuntimeError(name)


def save_csv(path, data):
    pd.DataFrame(data).to_csv(path, index=False)
    SAVED.append(path)


def save_json(path, data):
    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )
    )

    SAVED.append(path)


def verified_file(path):
    relative = str(path.relative_to(ROOT))

    check(
        f"Verified source: {relative}",
        relative in VERIFIED
        and sha256(path) == VERIFIED[relative]
    )

    return path


def boolean_column(series):
    values = series.astype(str).str.lower()

    if not values.isin(["true", "false"]).all():
        raise ValueError("Invalid Boolean field")

    return values.eq("true")


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 7 | SELECTIVE HIERARCHICAL CLASSIFICATION")
print("04A | FROZEN PROTOCOL RECONCILIATION")
print("=" * 72)


# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

# Prevent rerunning authorization after subsequent
# training artifacts have already been registered.

check(
    "No subsequent Phase 7 manifests",
    not any(
        path.name[:2].isdigit()
        and int(path.name[:2]) >= 5
        for path in V.glob("*manifest.json")
    )
)

for directory in [
    BASE / "outputs/validated",
    ASSOC / "outputs/validated",
    ERROR / "outputs/validated",
    V
]:

    for path in sorted(directory.glob("*manifest.json")):

        if directory == V and path.name.startswith("04A_"):
            continue

        manifest = read_json(path)

        if "exported_artifacts" not in manifest:
            continue

        check(
            path.name,
            manifest["all_validation_checks_passed"]
        )

        for artifact in manifest["exported_artifacts"]:

            relative = artifact["path"]
            expected = artifact["sha256"]

            if sha256(ROOT / relative) != expected:
                raise RuntimeError(
                    f"Checksum mismatch: {relative}"
                )

            if relative in VERIFIED:
                assert VERIFIED[relative] == expected

            VERIFIED[relative] = expected


release_path = FREEZE / "DSHC_v1_release_manifest.json"

release = read_json(release_path)
release_hash = sha256(release_path)

initial = read_json(
    V / "00_phase7_workspace_manifest.json"
)

check(
    "Frozen release unchanged",
    release_hash == initial["frozen_release_manifest_sha256"]
)

inventory = {
    item["path"]: item["sha256"]
    for item in release["artifacts"]
}

check(
    "Frozen artifact count",
    len(inventory) == 422
)

for relative, expected in inventory.items():
    assert sha256(FREEZE / relative) == expected


def frozen_file(filename):

    matches = [
        relative
        for relative in inventory
        if Path(relative).name == filename
    ]

    check(
        f"Unique frozen file: {filename}",
        len(matches) == 1
    )

    return FREEZE / matches[0]


# ============================================================
# 2. AUTHORIZATION AND PRIOR VALIDATION
# ============================================================

auth = read_json(
    verified_file(C / "00_phase7_authorization.json")
)

check(
    "Development implementation authorized",
    auth["development_implementation_allowed"]
)

check(
    "Original training authorization remains blocked",
    not auth["action_risk_model_fitting_allowed"]
)

check(
    "Reserved partitions and formal inference blocked",
    not auth["outer_test_access_allowed"]
    and not auth["reserved_calibration_access_allowed"]
    and not auth["formal_hypothesis_testing_allowed"]
)

check(
    "Prohibited operational inputs remain blocked",
    not auth["gold_labels_allowed_as_operational_features"]
    and not auth["gold_defects_allowed_as_operational_features"]
    and not auth["phase6_in_sample_scores_as_action_risks_allowed"]
)

previous = read_json(
    V / "04_action_risk_estimator_manifest.json"
)

check(
    "Synthetic implementation completed",
    previous["synthetic_validation_completed"]
    and previous["serialization_validated"]
    and previous["support_handling_validated"]
)

loss_manifest = read_json(
    V / "03_action_supervision_manifest.json"
)

check(
    "Frozen loss supervision validated",
    loss_manifest["frozen_loss_utility_reconciliation_completed"]
    and loss_manifest["action_loss_supervision_constructed"]
)


# ============================================================
# 3. EXACT FROZEN ACTION-RISK CONFIGURATION
# ============================================================

spec = read_json(
    frozen_file("11C_final_experimental_specification.json")
)

frozen_config = spec["action_risk_configuration"]

expected_config = {
    "estimator": "Ridge regression",
    "regularization_alpha": 1.0,
    "fit_intercept": True,
    "feature_scaling": "StandardScaler",

    "scaling_fit_scope":
        "Eligible development OOF rows for the corresponding action",

    "training_target":
        "Observed hierarchical loss of the candidate action on development OOF predictions",

    "training_scope": "Outer development OOF only",

    "unavailable_actions_in_training":
        "Exclude from corresponding action fitting",

    "prediction_range": [0.0, 1.0],
    "prediction_clipping": True,
    "hyperparameter_tuning": False,

    "constant_loss_target_policy":
        "Return training-only mean loss; report lack of target variation",

    "minimum_eligible_training_records": 50,
    "minimum_eligible_training_components": 10,

    "insufficient_support_policy":
        "Mark action estimator unavailable; use the same available action set for both methods",

    "minimum_support_thresholds_empirically_validated": False,
    "primary_action_score_recalibration": False,
    "gold_defects_operational_inputs": False,
    "calibration_used_for_action_model_fitting": False,
    "test_used_for_action_model_fitting": False,
    "estimator_fitted": False
}

for key, expected in expected_config.items():

    check(
        f"Frozen configuration: {key}",
        frozen_config[key] == expected
    )

implemented = read_json(
    verified_file(
        C / "04_action_risk_estimator_contract.json"
    )
)

mapping = {
    "algorithm": "Ridge",
    "alpha": frozen_config["regularization_alpha"],
    "fit_intercept": frozen_config["fit_intercept"],
    "feature_scaling": frozen_config["feature_scaling"],
    "prediction_clipping": frozen_config["prediction_range"],
    "minimum_training_records":
        frozen_config["minimum_eligible_training_records"],
    "minimum_training_components":
        frozen_config["minimum_eligible_training_components"],
    "hyperparameter_tuning": False,
    "fit_eligible_rows_only": True
}

for key, expected in mapping.items():

    check(
        f"Implemented configuration: {key}",
        implemented[key] == expected
    )

feature_contract = read_json(
    verified_file(
        BASE / "configs/13A_canonical_feature_contract.json"
    )
)

FEATURES = feature_contract["feature_columns"]

check(
    "Matched primary features preserved",
    len(FEATURES["E03"]) == 155
    and len(FEATURES["E04"]) == 156
    and FEATURES["E04"] == FEATURES["E03"] + [
        "predicted_non_conformance_probability"
    ]
)

MODEL_REGISTER = {
    "AR01": ("E03", "FINE"),
    "AR02": ("E03", "PARENT"),
    "AR03": ("E04", "FINE"),
    "AR04": ("E04", "PARENT")
}

for model_id, (feature_set, action) in MODEL_REGISTER.items():

    entry = implemented["model_register"][model_id]

    check(
        f"Action-risk register: {model_id}",
        entry["feature_set"] == feature_set
        and entry["action"] == action
        and entry["feature_columns"] == FEATURES[feature_set]
    )


# ============================================================
# 4. LOAD FROZEN CANDIDATE UTILITY
# ============================================================

sys.dont_write_bytecode = True

metrics_path = frozen_file(
    "dshc_evaluation_metrics.py"
)

candidate_path = frozen_file(
    "dshc_selective_policy_v2.py"
)

sys.path.insert(0, str(metrics_path.parent))


def load_module(name, path):

    module_spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(module_spec)

    sys.modules[name] = module
    module_spec.loader.exec_module(module)

    return module


metrics = load_module(
    "dshc_evaluation_metrics",
    metrics_path
)

selective = load_module(
    "dshc_selective_policy_v2",
    candidate_path
)

taxonomy = read_json(
    frozen_file("03_hierarchical_taxonomy.json")
)

child_to_parent = taxonomy["child_to_parent"]

children = set(taxonomy["child_labels"])
parents = set(taxonomy["parent_labels"])

label_order = {
    label: i
    for i, label in enumerate(
        taxonomy["parent_labels"] + taxonomy["child_labels"]
    )
}

check(
    "Frozen taxonomy universes agree",
    set(child_to_parent) == children
    and set(child_to_parent.values()) == parents
)


def encode(labels):

    return json.dumps(
        sorted(labels, key=label_order.get),
        ensure_ascii=False
    )


# ============================================================
# 5. RECONCILE ALL DEVELOPMENT CANDIDATES
# ============================================================

profiles = []
support_profiles = []
feature_sources = []

for fold, expected in FOLDS.items():

    directory = V / f"fold_{fold}"

    candidate_file = verified_file(
        directory / "01_hierarchical_candidates.csv"
    )

    supervision_file = verified_file(
        directory / "03_action_loss_supervision.csv"
    )

    candidates = read_csv(candidate_file)
    supervision = read_csv(supervision_file)

    check(
        f"Fold {fold}: population alignment",
        len(candidates) == expected
        and len(supervision) == expected
        and candidates[META].equals(supervision[META])
        and candidates["requirementID"].is_unique
        and candidates["outer_fold"].eq(fold).all()
    )

    fine_mask = boolean_column(
        candidates["fine_eligible"]
    )

    parent_mask = boolean_column(
        candidates["parent_eligible"]
    )

    check(
        f"Fold {fold}: supervision eligibility alignment",
        fine_mask.equals(
            boolean_column(supervision["fine_eligible"])
        )
        and parent_mask.equals(
            boolean_column(supervision["parent_eligible"])
        )
    )

    corrected_fine = []
    corrected_parent = []

    fine_changes = 0
    parent_changes = 0

    for i, row in enumerate(candidates.to_dict("records")):

        raw_parents = set(
            json.loads(row["raw_predicted_parents"])
        )

        raw_children = set(
            json.loads(row["raw_predicted_children"])
        )

        result = selective.construct_action_candidates(
            raw_parents,
            raw_children,
            child_to_parent
        )

        new_fine = set(result["FINE"])
        new_parent = set(result["PARENT"])

        old_fine = set(
            json.loads(row["fine_candidate"])
        )

        old_parent = set(
            json.loads(row["parent_candidate"])
        )

        check(
            f"Fold {fold}/row {i}: frozen action eligibility",
            bool(new_fine) == bool(fine_mask.iloc[i])
            and bool(new_parent) == bool(parent_mask.iloc[i])
        )

        check(
            f"Fold {fold}/row {i}: eligible FINE unchanged",
            not fine_mask.iloc[i]
            or new_fine == old_fine
        )

        check(
            f"Fold {fold}/row {i}: PARENT unchanged",
            new_parent == old_parent
        )

        check(
            f"Fold {fold}/row {i}: FINE contains child",
            not new_fine
            or bool(new_fine & children)
        )

        if new_fine != old_fine:

            check(
                f"Fold {fold}/row {i}: permitted representation correction",
                not raw_children
                and bool(raw_parents)
                and not new_fine
                and old_fine == raw_parents
            )

            fine_changes += 1

        parent_changes += int(
            new_parent != old_parent
        )

        corrected_fine.append(new_fine)
        corrected_parent.append(new_parent)

    reconciled = candidates.copy()

    reconciled["fine_candidate"] = [
        encode(labels) for labels in corrected_fine
    ]

    reconciled["parent_candidate"] = [
        encode(labels) for labels in corrected_parent
    ]

    reconciled["fine_candidate_count"] = [
        len(labels) for labels in corrected_fine
    ]

    reconciled["parent_candidate_count"] = [
        len(labels) for labels in corrected_parent
    ]

    reconciled["fine_child_count"] = [
        len(labels & children)
        for labels in corrected_fine
    ]

    reconciled["fine_extra_parent_count"] = [
        len(labels & parents)
        for labels in corrected_fine
    ]

    check(
        f"Fold {fold}: expected representation corrections",
        fine_changes == int((parent_mask & ~fine_mask).sum())
        and parent_changes == 0
    )

    # Check all previous loss targets, including sensitivity.
    # Their values remain applicable because no eligible
    # candidate or eligibility mask has changed.

    for action, mask in [
        ("FINE", fine_mask),
        ("PARENT", parent_mask)
    ]:

        for suffix in ["", "_cost025", "_cost075"]:

            column = (
                f"realized_{action.lower()}_loss{suffix}"
            )

            losses = pd.to_numeric(
                supervision[column].replace("", np.nan),
                errors="raise"
            )

            check(
                f"Fold {fold}/{action}{suffix}: loss integrity",
                np.isfinite(losses[mask]).all()
                and losses[mask].between(0, 1).all()
                and losses[~mask].isna().all()
            )

        eligible = supervision.loc[mask]

        records = len(eligible)

        components = eligible["leakage_group"].nunique()

        support_pass = (
            records >= frozen_config[
                "minimum_eligible_training_records"
            ]
            and components >= frozen_config[
                "minimum_eligible_training_components"
            ]
        )

        support_profiles.append({
            "outer_fold": fold,
            "action": action,
            "eligible_records": records,
            "eligible_components": components,
            "support_pass": support_pass
        })

    # Verify the matched operational training matrices.

    matrices = {}

    for estimator in ["E03", "E04"]:

        path = verified_file(
            ERROR / "outputs/validated"
            / f"fold_{fold}"
            / f"01_{estimator}_training_features.csv"
        )

        frame = read_csv(path)

        check(
            f"Fold {fold}/{estimator}: exact feature schema",
            frame.columns.tolist() == META + FEATURES[estimator]
        )

        check(
            f"Fold {fold}/{estimator}: metadata alignment",
            frame[META].equals(supervision[META])
        )

        check(
            f"Fold {fold}/{estimator}: finite features",
            np.isfinite(
                frame[FEATURES[estimator]].to_numpy(dtype=float)
            ).all()
        )

        matrices[estimator] = frame

        feature_sources.append({
            "outer_fold": fold,
            "feature_set": estimator,
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path)
        })

    check(
        f"Fold {fold}: identical shared feature values",
        np.array_equal(
            matrices["E03"][FEATURES["E03"]].to_numpy(),
            matrices["E04"][FEATURES["E03"]].to_numpy()
        )
    )

    check(
        f"Fold {fold}: valid predicted defect probability",
        matrices["E04"][
            "predicted_non_conformance_probability"
        ].between(0, 1).all()
    )

    output_path = (
        directory / "04A_reconciled_hierarchical_candidates.csv"
    )

    save_csv(output_path, reconciled)

    profiles.append({
        "outer_fold": fold,
        "records": expected,
        "fine_representation_corrections": fine_changes,
        "parent_representation_corrections": parent_changes,
        "fine_eligible_records": int(fine_mask.sum()),
        "parent_eligible_records": int(parent_mask.sum()),
        "eligible_candidate_changes": 0,
        "eligibility_changes": 0,
        "loss_supervision_changes": 0
    })


# ============================================================
# 6. FINAL RECONCILIATION
# ============================================================

profiles = pd.DataFrame(profiles)
support = pd.DataFrame(support_profiles)

corrections = int(
    profiles["fine_representation_corrections"].sum()
)

check(
    "All development slots reconciled",
    profiles["records"].sum() == 2573
)

check(
    "Expected parent-only corrections",
    corrections == 424
)

check(
    "Eligible FINE population preserved",
    profiles["fine_eligible_records"].sum() == 552
)

check(
    "Eligible PARENT population preserved",
    profiles["parent_eligible_records"].sum() == 976
)

check(
    "All six action training support checks passed",
    len(support) == 6
    and support["support_pass"].all()
)

check(
    "No eligible candidates or supervision changed",
    profiles["eligible_candidate_changes"].sum() == 0
    and profiles["eligibility_changes"].sum() == 0
    and profiles["loss_supervision_changes"].sum() == 0
)

save_csv(
    T / "04A_candidate_reconciliation_profiles.csv",
    profiles
)

save_csv(
    T / "04A_action_training_support.csv",
    support
)

save_csv(
    T / "04A_verified_operational_feature_sources.csv",
    feature_sources
)


# ============================================================
# 7. DEVELOPMENT TRAINING AUTHORIZATION
# ============================================================

authorization = {
    "research_name": "DSHC",
    "research_question": "RQ3",

    "primary_classifier": "B02",
    "primary_defect_predictor": "D02",
    "primary_comparison": ["S04", "S05"],
    "primary_coverage_target": 0.8,

    "frozen_action_risk_configuration": frozen_config,

    "implementation_solver": "auto",
    "solver_explicitly_specified_in_frozen_configuration": False,

    "model_register": {
        model_id: {
            "feature_set": feature_set,
            "feature_columns": FEATURES[feature_set],
            "action": action,
            "target": f"realized_{action.lower()}_loss"
        }
        for model_id, (feature_set, action)
        in MODEL_REGISTER.items()
    },

    "frozen_specification_reconciled": True,
    "frozen_candidate_utility_reconciled": True,
    "frozen_loss_utility_reconciled": True,

    "eligible_action_populations_preserved": True,
    "existing_loss_supervision_preserved": True,

    "minimum_support_checks_passed": True,
    "minimum_support_thresholds_empirically_validated": False,

    "researcher_explicit_training_approval": APPROVED,

    "development_action_risk_training_authorized": APPROVED,
    "training_scope": "Separate outer development OOF",

    "authorized_folds": [1, 2, 3],
    "authorized_models": list(MODEL_REGISTER),

    "expected_development_model_fits": 12,

    "same_available_action_set_required": True,

    "development_training_interface_pending": True,
    "synthetic_estimator_module_preserved": True,

    "gold_operational_features_allowed": False,
    "phase6_in_sample_scores_as_action_risks_allowed": False,
    "in_sample_performance_claims_allowed": False,
    "in_sample_policy_selection_allowed": False,
    "naive_meta_cross_validation_allowed": False,

    "primary_coverage_target_changed": False,
    "primary_hypothesis_status": "UNTESTED",

    "formal_hypothesis_testing_authorized": False,
    "reserved_calibration_access_authorized": False,
    "outer_test_execution_authorized": False,
    "full_transformer_budget_authorized": False,

    "action_risk_training_performed": False,
    "frozen_artifacts_modified": False
}

save_json(
    C / "04A_development_action_risk_authorization.json",
    authorization
)


# ============================================================
# 8. ARTIFACT PRESERVATION
# ============================================================

for relative, expected in VERIFIED.items():

    assert sha256(ROOT / relative) == expected

for relative, expected in inventory.items():

    assert sha256(FREEZE / relative) == expected

check(
    "Frozen release preserved",
    sha256(release_path) == release_hash
)

check("Inherited artifacts preserved", True)

save_csv(
    T / "04A_protocol_reconciliation_validation_checks.csv",
    CHECKS
)


# ============================================================
# 9. FINAL REPORT AND MANIFEST
# ============================================================

status = "AUTHORIZED" if APPROVED else "PENDING APPROVAL"

report = f"""
========================================================================
04A | FINAL FROZEN PROTOCOL RECONCILIATION SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Candidate slots reconciled   : 2573
FINE representation fixes    : {corrections}
Eligible candidate changes   : 0
Eligibility changes          : 0
Loss supervision changes     : 0
FINE training targets        : 552
PARENT training targets      : 976
Training support checks      : 6/6
Action-risk configurations   : 4
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

RESEARCH STATUS
Frozen Ridge configuration   : RECONCILED
Frozen candidate utility     : RECONCILED
Frozen loss utility          : RECONCILED
Matched operational features : VALIDATED
Original artifacts           : PRESERVED
Development training approval: {status}
Development fitting interface: PENDING
Actual action-risk training  : NOT STARTED
Primary coverage target      : 80% PRESERVED
Primary hypothesis H3        : UNTESTED
Formal hypothesis testing    : BLOCKED
Reserved calibration access  : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

report_path = (
    OUT / "reports/04A_frozen_protocol_reconciliation_report.txt"
)

report_path.write_text(report)
SAVED.append(report_path)

manifest = {
    **authorization,

    "phase": 7,
    "script": "04A",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,

    "candidate_slots_reconciled": 2573,
    "fine_representation_corrections": corrections,

    "eligible_candidate_changes": 0,
    "eligibility_changes": 0,
    "loss_supervision_changes": 0,

    "fine_training_targets": 552,
    "parent_training_targets": 976,

    "training_support_checks_passed": 6,

    "protocol_reconciliation_completed": True,

    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,

    "independent_evaluation_performed": False,
    "empirical_hypotheses_tested": False,

    "exported_artifacts": [
        {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]
}

save_json(
    V / "04A_frozen_protocol_reconciliation_manifest.json",
    manifest
)

print(report)
