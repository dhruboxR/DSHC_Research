from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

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

FREEZE = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

CHECKS = []
SAVED = []
VERIFIED = {}

FOLDS = {1: 860, 2: 934, 3: 779}

META = [
    "outer_fold",
    "crossfit_fold",
    "requirementID",
    "projectID",
    "leakage_group"
]


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()


def read_json(path):

    return json.loads(path.read_text())


def read_csv(path, **kwargs):

    return pd.read_csv(
        path,
        dtype={
            "requirementID": str,
            "projectID": str,
            "leakage_group": str
        },
        keep_default_na=False,
        **kwargs
    )


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL"
    })

    if not passed:
        raise RuntimeError(name)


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


def save_csv(path, data):

    pd.DataFrame(data).to_csv(path, index=False)
    SAVED.append(path)


def verify_source(path):

    relative = str(path.relative_to(ROOT))

    check(
        f"Source provenance: {relative}",
        relative in VERIFIED
        and sha256(path) == VERIFIED[relative]
    )


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 7 | SELECTIVE HIERARCHICAL CLASSIFICATION")
print("00 | WORKSPACE INITIALIZATION")
print("=" * 72)


# ============================================================
# 1. WORKSPACE VALIDATION
# ============================================================

directories = [
    WORK / "scripts",
    WORK / "configs",
    WORK / "models",
    WORK / "logs"
] + [
    OUT / name for name in [
        "reports",
        "tables",
        "figures",
        "validated",
        "predictions",
        "metrics"
    ]
]

for path in directories:

    check(
        f"Workspace: {path.name}",
        path.is_dir()
    )


# ============================================================
# 2. INHERITED ARTIFACT VERIFICATION
# ============================================================

collections = {}

for phase, directory in [
    ("phase4", BASE / "outputs/validated"),
    ("phase5", ASSOC / "outputs/validated"),
    ("phase6", ERROR / "outputs/validated")
]:

    manifests = {}

    for path in sorted(
        directory.glob("*manifest.json")
    ):

        manifest = read_json(path)

        if "exported_artifacts" not in manifest:
            continue

        script = str(manifest["script"])

        check(
            f"{phase}/{script}: validation passed",
            manifest["all_validation_checks_passed"]
        )

        check(
            f"{phase}/{script}: unique manifest",
            script not in manifests
        )

        manifests[script] = manifest

        for artifact in manifest["exported_artifacts"]:

            relative = artifact["path"]
            expected = artifact["sha256"]

            if sha256(ROOT / relative) != expected:

                raise RuntimeError(
                    f"Artifact checksum mismatch: {relative}"
                )

            if relative in VERIFIED:

                assert VERIFIED[relative] == expected

            VERIFIED[relative] = expected

    collections[phase] = manifests


p4 = collections["phase4"]
p5 = collections["phase5"]
p6 = collections["phase6"]

required_p4 = {
    f"{i:02d}" for i in range(14)
} | {
    "08A", "08B", "08C", "08D", "13A"
}

check(
    "Phase 4 scripts complete",
    required_p4 <= set(p4)
)

check(
    "Phase 5 scripts complete",
    {f"{i:02d}" for i in range(10)}
    <= set(p5)
)

check(
    "Phase 6 scripts complete",
    {f"{i:02d}" for i in range(10)}
    <= set(p6)
)


# ============================================================
# 3. SCIENTIFIC AUTHORIZATION
# ============================================================

closure = p6["09"]

check(
    "Previous scientific closures approved",
    p4["13A"]["phase4_scientific_closure_approved"]
    and p5["09"]["phase5_scientific_closure_approved"]
)

check(
    "Phase 6 scientific closure approved",
    closure["phase6_scientific_closure_approved"]
)

check(
    "Explicit researcher approval",
    closure["researcher_explicit_closure_approval"]
)

check(
    "Phase 7 development implementation authorized",
    closure[
        "phase7_development_implementation_authorized"
    ]
)

check(
    "Primary classifier preserved",
    closure["primary_classifier"] == "B02"
)

check(
    "Primary defect predictor preserved",
    closure["primary_defect_predictor"] == "D02"
)

check(
    "Primary E03/E04 comparison preserved",
    closure["primary_comparison"] == ["E03", "E04"]
)

check(
    "H2 remains untested",
    closure["primary_hypothesis_status"] == "UNTESTED"
)

check(
    "H1 remains untested",
    p5["09"]["primary_hypothesis_status"]
    == "UNTESTED"
)

check(
    "Reserved partitions remain blocked",
    not closure["outer_test_execution_authorized"]
    and not closure[
        "reserved_calibration_access_authorized"
    ]
)

check(
    "Formal hypothesis testing remains blocked",
    not closure[
        "formal_hypothesis_testing_authorized"
    ]
)

check(
    "Action-risk fitting requires separate authorization",
    not closure[
        "phase7_action_risk_training_automatically_authorized"
    ]
)

check(
    "Training diagnostic scores prohibited for policy selection",
    not closure[
        "training_scores_policy_selection_eligible"
    ]
)

check(
    "Oracle excluded from operational prediction",
    not closure["oracle_operationally_eligible"]
)


# ============================================================
# 4. FROZEN RELEASE VERIFICATION
# ============================================================

release_path = (
    FREEZE / "DSHC_v1_release_manifest.json"
)

release = read_json(release_path)
release_hash = sha256(release_path)

check(
    "Original frozen release unchanged",
    release_hash == p6["00"][
        "frozen_release_manifest_sha256"
    ]
)

check(
    "Frozen artifact count",
    len(release["artifacts"]) == 422
)

frozen_inventory = {}

for artifact in release["artifacts"]:

    path = FREEZE / artifact["path"]

    assert sha256(path) == artifact["sha256"], path

    frozen_inventory[artifact["path"]] = artifact["sha256"]

check(
    "Unique frozen artifact paths",
    len(frozen_inventory) == 422
)


# ============================================================
# 5. RECOVER FROZEN SELECTIVE PREDICTION POLICIES
# ============================================================

required_protocols = [
    "03_hierarchical_taxonomy.json",
    "07_error_estimator_feature_sets.json",
    "07_feature_numerical_policy.json",
    "08_hierarchical_loss_policy.json",
    "08_selective_prediction_policy.json",
    "08_selective_comparison_policy.json",
    "08_metric_aggregation_policy.json",
    "11A_integration_protocol_amendments.json",
    "11C_final_experimental_specification.json"
]

protocols = {}
protocol_register = []

for filename in required_protocols:

    matches = [
        relative
        for relative in frozen_inventory
        if Path(relative).name == filename
    ]

    check(
        f"Unique frozen protocol: {filename}",
        len(matches) == 1
    )

    relative = matches[0]
    path = FREEZE / relative

    document = read_json(path)

    check(
        f"Valid protocol document: {filename}",
        isinstance(document, (dict, list))
        and len(document) > 0
    )

    protocols[filename] = document

    protocol_register.append({
        "filename": filename,
        "frozen_path": relative,
        "sha256": frozen_inventory[relative],
        "status": "VERIFIED"
    })

save_csv(
    T / "00_frozen_selective_protocol_register.csv",
    protocol_register
)

save_json(
    V / "00_frozen_selective_protocol_snapshot.json",
    protocols
)


# ============================================================
# 6. PRIMARY CLASSIFICATION AND FEATURE CONTRACTS
# ============================================================

contract_path = (
    BASE / "configs/13A_canonical_feature_contract.json"
)

verify_source(contract_path)

contract = read_json(contract_path)
FEATURES = contract["feature_columns"]

check(
    "E03 feature dimension",
    len(FEATURES["E03"]) == 155
)

check(
    "E04 feature dimension",
    len(FEATURES["E04"]) == 156
)

check(
    "Matched defect-informed feature configuration",
    FEATURES["E04"] == FEATURES["E03"] + [
        "predicted_non_conformance_probability"
    ]
)

check(
    "Gold operational features prohibited",
    not any(
        name.startswith("gold_")
        for name in FEATURES["E04"]
    )
)

check(
    "Primary classification error target preserved",
    contract["primary_error_target"]
    == "child_exact_set_error"
)


# ============================================================
# 7. DEVELOPMENT INPUT PROVENANCE
# ============================================================

profiles = []

for fold, expected in FOLDS.items():

    paths = {
        "operational":
            BASE / "outputs/predictions/integrated"
            / f"fold_{fold}"
            / "06_traditional_operational_predictions.csv",

        "gold":
            BASE / "outputs/metrics/integrated"
            / f"fold_{fold}"
            / "06_traditional_gold_outcomes.csv",

        "E03":
            ERROR / "outputs/validated"
            / f"fold_{fold}"
            / "01_E03_training_features.csv",

        "E04":
            ERROR / "outputs/validated"
            / f"fold_{fold}"
            / "01_E04_training_features.csv",

        "supervision":
            ERROR / "outputs/validated"
            / f"fold_{fold}"
            / "01_error_supervision.csv"
    }

    metadata = {}

    for name, path in paths.items():

        verify_source(path)

        frame = read_csv(
            path,
            usecols=META
        )

        frame = (
            frame[META]
            .sort_values(META[:3])
            .reset_index(drop=True)
        )

        check(
            f"Fold {fold}/{name}: population integrity",
            len(frame) == expected
            and frame["requirementID"].is_unique
            and frame["outer_fold"].eq(fold).all()
        )

        metadata[name] = frame

        profiles.append({
            "outer_fold": fold,
            "source": name,
            "records": len(frame),
            "projects": frame["projectID"].nunique(),
            "leakage_components":
                frame["leakage_group"].nunique(),
            "source_path": str(path.relative_to(ROOT)),
            "sha256": sha256(path)
        })

    reference = metadata["operational"]

    for name, frame in metadata.items():

        check(
            f"Fold {fold}/{name}: metadata reconciliation",
            frame.equals(reference)
        )

profiles = pd.DataFrame(profiles)

check(
    "Fifteen development input sources verified",
    len(profiles) == 15
)

check(
    "Development OOF slots reconciled",
    profiles.loc[
        profiles["source"].eq("operational"),
        "records"
    ].sum() == 2573
)

save_csv(
    T / "00_selective_development_input_profiles.csv",
    profiles
)


# ============================================================
# 8. ACTION-RISK MODEL REGISTER
# ============================================================

action_models = [
    {
        "model": "AR01",
        "feature_set": "E03",
        "features": 155,
        "action": "FINE",
        "target": "realized_fine_loss",
        "policy": "S04"
    },
    {
        "model": "AR02",
        "feature_set": "E03",
        "features": 155,
        "action": "PARENT",
        "target": "realized_parent_loss",
        "policy": "S04"
    },
    {
        "model": "AR03",
        "feature_set": "E04",
        "features": 156,
        "action": "FINE",
        "target": "realized_fine_loss",
        "policy": "S05"
    },
    {
        "model": "AR04",
        "feature_set": "E04",
        "features": 156,
        "action": "PARENT",
        "target": "realized_parent_loss",
        "policy": "S05"
    }
]

save_csv(
    T / "00_proposed_action_risk_model_register.csv",
    action_models
)

save_json(
    C / "00_phase7_authorization.json",
    {
        "research_name": "DSHC",
        "phase": 7,
        "research_question": "RQ3",
        "primary_classifier": "B02",
        "primary_defect_predictor": "D02",
        "primary_comparison": ["S04", "S05"],
        "primary_coverage_target": 0.8,
        "primary_practical_risk_reduction": 0.02,

        "available_actions": [
            "FINE", "PARENT", "REVIEW"
        ],

        "development_implementation_allowed": True,

        "development_candidate_construction_allowed": True,
        "development_action_loss_construction_allowed": True,
        "synthetic_policy_validation_allowed": True,

        "action_risk_model_register_status":
            "PENDING_EXACT_FROZEN_PROTOCOL_RECONCILIATION",

        "action_risk_model_fitting_allowed": False,

        "gold_labels_allowed_for_loss_supervision": True,
        "gold_labels_allowed_as_operational_features": False,
        "gold_defects_allowed_as_operational_features": False,

        "oracle_operationally_eligible": False,

        "phase6_in_sample_scores_as_action_risks_allowed":
            False,

        "in_sample_performance_claims_allowed": False,
        "naive_meta_cross_validation_allowed": False,
        "pooled_independent_slot_analysis_allowed": False,

        "coverage_feasibility_assessment_required": True,
        "frozen_action_policy_reconciliation_required": True,
        "frozen_loss_utility_reconciliation_required": True,

        "formal_hypothesis_testing_allowed": False,
        "reserved_calibration_access_allowed": False,
        "outer_test_access_allowed": False,
        "full_transformer_budget_allowed": False,
        "frozen_artifact_modification_allowed": False
    }
)


# ============================================================
# 9. OUTSTANDING METHODOLOGICAL REQUIREMENTS
# ============================================================

requirements_path = (
    ERROR / "outputs/tables"
    / "08_remaining_methodological_requirements.csv"
)

verify_source(requirements_path)

requirements = read_csv(requirements_path)

check(
    "Inherited methodological requirements preserved",
    len(requirements) == 8
    and requirements["status"].eq("PENDING").all()
)

new_requirements = pd.DataFrame([
    {
        "id": "P7-IR01",
        "requirement":
            "Reconcile action-risk specifications with frozen protocol",
        "status": "PENDING"
    },
    {
        "id": "P7-IR02",
        "requirement":
            "Reconcile candidate construction and hierarchical loss",
        "status": "PENDING"
    },
    {
        "id": "P7-IR03",
        "requirement":
            "Measure FINE and PARENT eligibility",
        "status": "PENDING"
    },
    {
        "id": "P7-IR04",
        "requirement":
            "Assess development feasibility of 80% coverage",
        "status": "PENDING"
    },
    {
        "id": "P7-IR05",
        "requirement":
            "Validate matched S04 and S05 candidate populations",
        "status": "PENDING"
    }
])

save_csv(
    T / "00_phase7_methodological_requirements.csv",
    new_requirements
)


# ============================================================
# 10. ARTIFACT PRESERVATION
# ============================================================

for relative, expected in VERIFIED.items():

    assert sha256(ROOT / relative) == expected

for relative, expected in frozen_inventory.items():

    assert sha256(
        FREEZE / relative
    ) == expected

check(
    "Frozen release manifest preserved",
    sha256(release_path) == release_hash
)

check(
    "Inherited artifacts preserved",
    True
)

save_csv(
    T / "00_workspace_validation_checks.csv",
    CHECKS
)


# ============================================================
# 11. FINAL REPORT
# ============================================================

report = f"""
========================================================================
00 | FINAL PHASE 7 WORKSPACE SUMMARY
========================================================================
Phase 4 scripts verified      : {len(p4)}
Phase 5 scripts verified      : {len(p5)}
Phase 6 scripts verified      : {len(p6)}
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Frozen protocols recovered   : {len(protocols)}
Development input sources    : {len(profiles)}
Development OOF slots        : 2573
Proposed action-risk models  : {len(action_models)}
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

RESEARCH STATUS
Phase 6 scientific closure    : APPROVED
Phase 7 workspace             : INITIALIZED
Primary classifier            : B02
Primary defect predictor      : D02
Primary comparison            : S04 VS S05
Primary coverage target       : 80%
Frozen policy reconciliation  : PENDING
Candidate construction        : NOT STARTED
Coverage feasibility          : UNKNOWN
Action-risk model training    : BLOCKED
Primary hypotheses H1/H2/H3   : UNTESTED
Formal hypothesis testing     : BLOCKED
Reserved calibration access   : BLOCKED
Outer test access              : BLOCKED
Frozen artifacts modified     : NO
"""

report_path = (
    OUT / "reports/00_workspace_initialization_report.txt"
)

report_path.write_text(report)
SAVED.append(report_path)


# ============================================================
# 12. FINAL MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",
    "phase": 7,
    "script": "00",
    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "phase4_scripts_verified": len(p4),
    "phase5_scripts_verified": len(p5),
    "phase6_scripts_verified": len(p6),

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,

    "frozen_release_manifest_sha256": release_hash,
    "frozen_inventory_sha256": release[
        "inventory_sha256"
    ],

    "frozen_protocols_recovered": len(protocols),
    "development_input_sources_verified": len(profiles),
    "development_oof_slots": 2573,

    "primary_comparison": ["S04", "S05"],
    "primary_coverage_target": 0.8,

    "phase7_workspace_initialized": True,
    "phase6_scientific_closure_verified": True,

    "frozen_policy_reconciliation_completed": False,
    "candidate_construction_completed": False,
    "coverage_feasibility_assessed": False,

    "action_risk_training_authorized": False,
    "action_risk_training_performed": False,

    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,

    "empirical_hypotheses_tested": False,
    "outer_test_execution_authorized": False,
    "reserved_calibration_access_authorized": False,
    "frozen_artifacts_modified": False,

    "exported_artifacts": [
        {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]
}

save_json(
    V / "00_phase7_workspace_manifest.json",
    manifest
)

print(report)
