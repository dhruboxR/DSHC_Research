import argparse
import hashlib
import json

from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


ROOT = Path.cwd()

WORK = ROOT / "experiments/independent_evaluation"

FROZEN = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

CONFIG = WORK / "configs"
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"

for directory in [CONFIG, TABLES, VALIDATED]:
    directory.mkdir(parents=True, exist_ok=True)

EXPECTED_MANIFEST_HASH = (
    "a109f60d8e1aec0cf51440acf0724379"
    "ab0724a81796bf8dbb37790d8d81511b"
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--approve-protocol",
    action="store_true"
)

args = parser.parse_args()

CHECKS = []
SAVED = []
SOURCES = {}


def check(name, condition):

    condition = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if condition else "FAIL"
    })

    if not condition:
        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def relative(path):
    return str(path.relative_to(ROOT))


def locate(name):

    matches = list(FROZEN.rglob(name))

    check(
        f"Unique frozen source: {name}",
        len(matches) == 1
    )

    path = matches[0]

    SOURCES[relative(path)] = sha256(path)

    return path


def save_json(path, content):

    path.write_text(
        json.dumps(content, indent=2) + "\n"
    )

    SAVED.append(path)


def save_table(name, records):

    path = TABLES / name

    pd.DataFrame(records).to_csv(
        path,
        index=False
    )

    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
print("01B | PRACTICAL EFFECT AND CALIBRATION RECONCILIATION")
print("=" * 72)


# ----------------------------------------------------------
# 1. Frozen artifact integrity
# ----------------------------------------------------------

release_path = locate(
    "DSHC_v1_release_manifest.json"
)

check(
    "Frozen release manifest unchanged",
    sha256(release_path) == EXPECTED_MANIFEST_HASH
)

release = json.loads(release_path.read_text())

artifacts = release["artifacts"]

check(
    "Frozen artifact count",
    len(artifacts) == 422
)

frozen_hashes = {}

for artifact in artifacts:

    path = FROZEN / artifact["path"]

    check(
        f"Frozen artifact exists: {artifact['path']}",
        path.is_file()
    )

    actual = sha256(path)

    check(
        f"Frozen checksum: {artifact['path']}",
        actual == artifact["sha256"]
    )

    frozen_hashes[path] = actual


# ----------------------------------------------------------
# 2. Recover inherited contracts
# ----------------------------------------------------------

required = [
    CONFIG / "00_phase9_authorization.json",
    CONFIG / "01_independent_inference_architecture.json",
    CONFIG / "01A_final_partition_contract.json",
    VALIDATED /
    "01A_final_partition_reconciliation_manifest.json",
    ROOT / "experiments/baselines/configs/"
    "10_approved_baseline_amendment.json"
]

for path in required:

    check(
        f"Inherited source available: {path.name}",
        path.is_file()
    )

    SOURCES[relative(path)] = sha256(path)


baseline = json.loads(required[-1].read_text())

check(
    "Primary classifier preserved",
    baseline["primary_classifier"] == "B02"
)

check(
    "Primary defect predictor preserved",
    baseline["primary_defect_predictor"] == "D02"
)

check(
    "Primary classification threshold preserved",
    baseline["classification_threshold"] == 0.5
)


# ----------------------------------------------------------
# 3. Recover frozen scientific specifications
# ----------------------------------------------------------

spec_path = locate(
    "11C_final_experimental_specification.json"
)

spec = json.loads(spec_path.read_text())

criteria = spec["practical_effect_criteria"]
bootstrap = spec["bootstrap_policy"]

protocol_path = locate(
    "11C_final_scientific_protocol.md"
)

protocol_text = protocol_path.read_text()

metrics_path = locate(
    "08_evaluation_metrics_and_hierarchical_loss.md"
)

metrics_text = metrics_path.read_text()

hypothesis_path = locate(
    "10_experimental_hypotheses_and_decision_gates.md"
)

hypothesis_text = hypothesis_path.read_text()

original_criteria_path = locate(
    "10_practical_effect_criteria.json"
)

original_criteria = json.loads(
    original_criteria_path.read_text()
)


# ----------------------------------------------------------
# 4. Reconcile practical effect approval
# ----------------------------------------------------------

check(
    "Documentary AP11 approval recovered",
    "AP11: APPROVED" in protocol_text
)

check(
    "Frozen machine-readable approval discrepancy",
    criteria["thresholds_approved"] is False
)

check(
    "Original criteria remain unchanged",
    original_criteria["thresholds_approved"] is False
)

expected_criteria = {
    "H1_minimum_adjusted_risk_difference": 0.03,
    "H2_minimum_average_precision_gain": 0.03,
    "H3_minimum_hierarchical_risk_reduction": 0.02,
    "H3_maximum_specificity_loss": 0.05,
    "H3_maximum_correct_child_recall_loss": 0.02,
    "H3_primary_coverage": 0.80,
    "ordinary_confidence_level": 0.95,
    "multiplicity_adjusted_confidence_level":
        1 - 0.05 / 3
}

for key, expected in expected_criteria.items():

    check(
        f"Frozen criterion preserved: {key}",
        abs(float(criteria[key]) - expected) < 1e-12
    )

check(
    "Changes after test evaluation prohibited",
    criteria["change_after_test_evaluation_allowed"]
    is False
)

check(
    "Primary hypotheses preserved",
    spec["primary_hypotheses"] == [
        "H1", "H2", "H3"
    ]
)

check(
    "Primary error detection metric preserved",
    spec["primary_error_detection_metric"]
    == "average_precision"
)

check(
    "Primary error comparison preserved",
    spec["primary_error_comparison"]
    == ["E03", "E04"]
)

check(
    "Primary selective comparison preserved",
    spec["primary_selective_comparison"]
    == ["S04", "S05"]
)

check(
    "Primary coverage preserved",
    spec["primary_coverage"] == 0.80
)


# ----------------------------------------------------------
# 5. Scientific decision register
# ----------------------------------------------------------

decisions = [
    {
        "hypothesis": "H1",
        "estimand": "Adjusted risk difference",
        "direction": "Positive",
        "minimum_effect": 0.03,
        "research_role": "PRIMARY",
        "evaluation_status": "UNTESTED"
    },
    {
        "hypothesis": "H2",
        "estimand": "AP(E04) - AP(E03)",
        "direction": "Positive",
        "minimum_effect": 0.03,
        "research_role": "PRIMARY",
        "evaluation_status": "UNTESTED"
    },
    {
        "hypothesis": "H3",
        "estimand": "Risk(S04) - Risk(S05)",
        "direction": "Positive",
        "minimum_effect": 0.02,
        "research_role": "PRIMARY",
        "evaluation_status": "UNTESTED"
    }
]

constraints = [
    {
        "constraint": "H3 matched coverage",
        "value": 0.80,
        "interpretation": "Fixed primary target"
    },
    {
        "constraint": "H3 maximum specificity loss",
        "value": 0.05,
        "interpretation": "Descriptive success criterion"
    },
    {
        "constraint": "H3 maximum correct-child recall loss",
        "value": 0.02,
        "interpretation": "Descriptive success criterion"
    },
    {
        "constraint": "Ordinary confidence level",
        "value": 0.95,
        "interpretation": "Two-sided confidence intervals"
    },
    {
        "constraint": "Multiplicity adjusted confidence level",
        "value": 1 - 0.05 / 3,
        "interpretation": "Bonferroni across H1/H2/H3"
    }
]

check(
    "Descriptive tolerances documented",
    "noninferiority guarantees" in hypothesis_text
)


# ----------------------------------------------------------
# 6. Calibration protocol reconciliation
# ----------------------------------------------------------

check(
    "Reserved calibration documented",
    "reserved calibration" in metrics_text.lower()
)

check(
    "Matched coverage documented",
    "matched coverage budgets" in metrics_text.lower()
)

check(
    "Actual held-out coverage documented",
    "actual held-out coverage" in metrics_text.lower()
)

check(
    "Primary action risk recalibration prohibited",
    spec["action_risk_configuration"][
        "primary_action_score_recalibration"
    ] is False
)

check(
    "Calibration excluded from action model fitting",
    spec["action_risk_configuration"][
        "calibration_used_for_action_model_fitting"
    ] is False
)

calibration_register = [
    {
        "operation": "Base classifier model selection",
        "allowed": False,
        "condition": "Development partitions only"
    },
    {
        "operation": "Defect predictor model selection",
        "allowed": False,
        "condition": "Development partitions only"
    },
    {
        "operation": "Error estimator fitting",
        "allowed": False,
        "condition": "Development OOF only"
    },
    {
        "operation": "Action-risk model fitting",
        "allowed": False,
        "condition": "Eligible development OOF only"
    },
    {
        "operation": "Change primary classification threshold",
        "allowed": False,
        "condition": "Preserve 0.5"
    },
    {
        "operation": "Primary action-risk recalibration",
        "allowed": False,
        "condition": "Frozen specification"
    },
    {
        "operation": "Matched 80% coverage comparison",
        "allowed": True,
        "condition": (
            "Identical coverage budget and action availability; "
            "undefined risk when infeasible"
        )
    },
    {
        "operation": "Calibration-derived selective thresholds",
        "allowed": True,
        "condition": (
            "Reserved calibration only after separate "
            "authorization; report actual held-out coverage"
        )
    },
    {
        "operation": "Probability recalibration",
        "allowed": False,
        "condition": (
            "Pending method-specific implementation "
            "and authorization"
        )
    },
    {
        "operation": "Outer test model selection",
        "allowed": False,
        "condition": "Prohibited"
    }
]


# ----------------------------------------------------------
# 7. Bootstrap protocol validation
# ----------------------------------------------------------

expected_bootstrap = {
    "resampling_unit": "leakage_group",
    "stratification_variable": "outer_fold",
    "replicates": 10000,
    "seed": 2026,
    "minimum_valid_replicate_fraction": 0.95,
    "resample_components_with_replacement": True,
    "retain_all_records_within_sampled_component": True,
    "same_resample_for_both_methods": True,
    "recompute_nonlinear_metrics_per_replicate": True,
    "models_refitted_per_bootstrap": False,
    "association_regression_refitted_per_bootstrap": True,
    "formal_population_coverage_guaranteed": False
}

for key, expected in expected_bootstrap.items():

    check(
        f"Bootstrap policy preserved: {key}",
        bootstrap[key] == expected
    )


# ----------------------------------------------------------
# 8. Versioned reconciliation record
# ----------------------------------------------------------

status = (
    "APPROVED"
    if args.approve_protocol
    else "PENDING APPROVAL"
)

approval_path = (
    CONFIG / "01B_practical_effect_calibration_contract.json"
)

if approval_path.exists():

    existing = json.loads(approval_path.read_text())

    check(
        "Existing approval cannot be downgraded",
        not (
            existing.get("researcher_explicit_approval")
            and not args.approve_protocol
        )
    )

contract = {
    "research_name": "DSHC",
    "phase": 9,
    "amendment_id": "DSHC_v1_Evaluation_Reconciliation_01",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "researcher_explicit_approval": args.approve_protocol,
    "reconciliation_status": status,

    "approval_discrepancy": {
        "documentary_AP11_approved": True,
        "frozen_JSON_thresholds_approved": False,
        "original_artifacts_modified": False
    },

    "approval_timing": (
        "After development diagnostics and before "
        "independent outer test evaluation"
    ),

    "independent_preregistration_claim": False,

    "scientific_criteria": {
        **criteria,
        "thresholds_approved": args.approve_protocol
    },

    "primary_classifier": "B02",
    "primary_defect_predictor": "D02",
    "classification_threshold": 0.5,
    "primary_error_comparison": ["E03", "E04"],
    "primary_selective_comparison": ["S04", "S05"],
    "primary_coverage": 0.80,

    "bootstrap_policy": bootstrap,

    "calibration_operation_rules": calibration_register,

    "calibration_method_details_finalized": False,
    "probability_recalibration_implemented": False,
    "specificity_metric_reconciliation_pending": True,
    "correct_child_recall_reconciliation_pending": True,

    "practitioner_validated_thresholds": False,
    "formal_noninferiority_guarantee": False,
    "formal_population_coverage_guarantee": False,

    "additional_training_authorized": False,
    "independent_prediction_authorized": False,
    "reserved_calibration_access_authorized": False,
    "outer_test_access_authorized": False,
    "formal_hypothesis_testing_authorized": False,

    "hypotheses_tested": False,
    "frozen_release_manifest_sha256":
        EXPECTED_MANIFEST_HASH,

    "source_artifacts": SOURCES
}


# ----------------------------------------------------------
# 9. Artifact preservation
# ----------------------------------------------------------

for path, expected in frozen_hashes.items():

    check(
        f"Frozen artifact preserved: {path.name}",
        sha256(path) == expected
    )

for source, expected in SOURCES.items():

    check(
        f"Source preserved: {source}",
        sha256(ROOT / source) == expected
    )


# ----------------------------------------------------------
# 10. Save outputs
# ----------------------------------------------------------

save_json(approval_path, contract)

save_table(
    "01B_scientific_decision_register.csv",
    decisions
)

save_table(
    "01B_practical_effect_constraints.csv",
    constraints
)

save_table(
    "01B_calibration_operation_register.csv",
    calibration_register
)

save_table(
    "01B_validation_checks.csv",
    CHECKS
)

manifest = {
    "script": Path(__file__).name,
    "status": "COMPLETED",
    "reconciliation_status": status,
    "frozen_artifacts_verified": len(frozen_hashes),
    "validation_checks": len(CHECKS),
    "failed_validation_checks": 0,
    "input_artifacts": SOURCES,
    "artifacts": [
        {
            "path": relative(path),
            "sha256": sha256(path)
        }
        for path in SAVED
    ],
    "model_training_performed": False,
    "reserved_calibration_access": False,
    "outer_test_access": False,
    "hypotheses_tested": False
}

save_json(
    VALIDATED /
    "01B_practical_effect_calibration_manifest.json",
    manifest
)


# ----------------------------------------------------------
# 11. Compact terminal summary
# ----------------------------------------------------------

print("\n" + "=" * 72)
print("01B | FINAL SCIENTIFIC PROTOCOL RECONCILIATION")
print("=" * 72)

print(f"Frozen artifacts verified    : {len(frozen_hashes)}")
print(f"Primary hypotheses           : {len(decisions)}")
print(f"Decision constraints         : {len(constraints)}")
print(f"Calibration operation rules  : {len(calibration_register)}")
print(f"Bootstrap policy checks      : {len(expected_bootstrap)}")
print(f"Validation checks            : {len(CHECKS)}")
print("Failed validation checks     : 0")

print("\nRESEARCH STATUS")
print("AP11 discrepancy             : RECONCILED")
print(f"Practical effect approval    : {status}")
print(f"Calibration scope approval   : {status}")
print("Calibration method details   : PENDING IMPLEMENTATION")
print("Primary classifier           : B02 PRESERVED")
print("Primary defect predictor     : D02 PRESERVED")
print("Primary coverage target      : 80% PRESERVED")
print("Bootstrap protocol           : PRESERVED")
print("Additional model training    : BLOCKED")
print("Independent prediction       : BLOCKED")
print("Primary hypotheses H1/H2/H3   : UNTESTED")
print("Formal hypothesis testing    : BLOCKED")
print("Reserved calibration access  : BLOCKED")
print("Outer test access            : BLOCKED")
print("Frozen artifacts modified    : NO")

print("\n" + "=" * 72)
print("01B | PROTOCOL RECONCILIATION COMPLETED")
print("=" * 72)
