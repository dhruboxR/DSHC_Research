from pathlib import Path
from datetime import datetime, timezone

import argparse
import hashlib
import json

import pandas as pd


# ============================================================
# DSHC RESEARCH
# PHASE 4 | BASELINE IMPLEMENTATION
# 10 | SCIENTIFIC BASELINE DECISION AND PROTOCOL AMENDMENT
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
WORK = ROOT / "experiments/baselines"
OUT = WORK / "outputs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

VALIDATED = OUT / "validated"
TABLES = OUT / "tables"
REPORTS = OUT / "reports"
CONFIGS = WORK / "configs"

PROTOCOL = ROOT / "documentation/experimental_protocol"

REPORT = []
CHECKS = []
SAVED = []

TIMESTAMP = datetime.now(timezone.utc).isoformat()

parser = argparse.ArgumentParser()

parser.add_argument(
    "--approve-baselines",
    action="store_true"
)

args = parser.parse_args()


def log(message=""):
    print(message, flush=True)
    REPORT.append(str(message))


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    SAVED.append(path)


def save_csv(path, rows):

    pd.DataFrame(rows).to_csv(path, index=False)
    SAVED.append(path)


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL"
    })

    log(f"{name:64s}: {'PASS' if passed else 'FAIL'}")

    if not passed:
        raise RuntimeError(name)


log("=" * 80)
log("DSHC RESEARCH")
log("PHASE 4 | BASELINE IMPLEMENTATION")
log("10 | SCIENTIFIC BASELINE DECISION AND PROTOCOL AMENDMENT")
log("=" * 80)

log(f"Execution time: {TIMESTAMP}")

# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

log("\n1. INHERITED ARTIFACT VERIFICATION")

verified = {}
completed_scripts = set()

for path in sorted(VALIDATED.glob("*manifest.json")):

    if path.name.startswith("10_"):
        continue

    manifest = read_json(path)

    if "exported_artifacts" not in manifest:
        continue

    check(
        f"Script {manifest['script']} validation",
        manifest["all_validation_checks_passed"]
    )

    completed_scripts.add(str(manifest["script"]))

    for artifact in manifest["exported_artifacts"]:

        relative = artifact["path"]
        expected = artifact["sha256"]

        if sha256(ROOT / relative) != expected:
            raise RuntimeError(f"Changed artifact: {relative}")

        if relative in verified:
            assert verified[relative] == expected

        verified[relative] = expected

required_scripts = {
    "00", "01", "02", "03", "04",
    "05", "06", "07", "08",
    "08A", "08B", "08C", "08D", "09"
}

check(
    "All fourteen prerequisite scripts completed",
    required_scripts <= completed_scripts
)

release_path = FREEZE / "DSHC_v1_release_manifest.json"
release = read_json(release_path)
release_hash = sha256(release_path)

initialization = read_json(
    VALIDATED /
    "00_baseline_workspace_initialization_manifest.json"
)

check(
    "Frozen release manifest unchanged",
    release_hash ==
    initialization["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check(
    "All 422 frozen artifacts verified",
    len(release["artifacts"]) == 422
)

log(f"Inherited artifacts verified: {len(verified)}")

# ============================================================
# 2. REVIEW BASELINE PROPOSAL
# ============================================================

log("\n2. BASELINE PROPOSAL REVIEW")

proposal_path = (
    CONFIGS / "09_primary_baseline_decision_proposal.json"
)

proposal = read_json(proposal_path)

check(
    "Proposal remains unapproved",
    proposal["status"] == "PROPOSED_NOT_APPROVED"
)

check(
    "Proposed primary classifier is B02",
    proposal["proposed_primary_classifier"] == "B02"
)

check(
    "Proposed primary defect predictor is D02",
    proposal["proposed_primary_defect_model"] == "D02"
)

check(
    "Primary defect remains non-conformance",
    proposal["primary_defect"] == "non_conformance"
)

for field in [
    "research_question_changes",
    "dataset_changes",
    "partition_changes",
    "classification_threshold_changes",
    "primary_error_comparison_changes",
    "primary_selective_comparison_changes"
]:

    check(
        f"Unchanged policy: {field}",
        proposal[field] is False
    )

# ============================================================
# 3. RECONCILE DEVELOPMENT EVIDENCE
# ============================================================

log("\n3. DEVELOPMENT EVIDENCE")

classification = pd.read_csv(
    TABLES / "09_classification_evidence_register.csv"
)

defects = pd.read_csv(
    TABLES / "09_defect_evidence_register.csv"
)

concentration = pd.read_csv(
    TABLES / "09_transformer_category_concentration.csv"
)

b02 = classification.loc[
    classification["model_id"].eq("B02")
].iloc[0]

d02 = defects.loc[
    defects["model_id"].eq("D02")
    & defects["target"].eq("non_conformance")
].iloc[0]

check(
    "B02 complete development OOF available",
    int(b02["evaluated_slots"]) == 2573
)

check(
    "B02 eligible for development integration",
    bool(b02["eligible_for_full_development_integration"])
)

check(
    "D02 non-conformance metrics available",
    pd.notna(d02["average_precision"])
    and pd.notna(d02["auroc"])
)

check(
    "Transformer category concentration documented",
    len(concentration) == 3
)

evidence = {
    "B02_mean_child_micro_f1":
        float(b02["mean_child_micro_f1"]),

    "B02_mean_child_macro_f1":
        float(b02["mean_child_macro_f1"]),

    "B02_mean_exact_set_error":
        float(b02["mean_exact_set_error"]),

    "B02_mean_empty_prediction_rate":
        float(b02["mean_empty_prediction_rate"]),

    "D02_non_conformance_average_precision":
        float(d02["average_precision"]),

    "D02_non_conformance_auroc":
        float(d02["auroc"]),

    "D02_non_conformance_f1":
        float(d02["f1"]),

    "D02_non_conformance_brier_score":
        float(d02["brier_score"]),

    "W2_minimum_predicted_categories":
        int(concentration["predicted_active_child_labels"].min()),

    "W2_maximum_predicted_categories":
        int(concentration["predicted_active_child_labels"].max())
}

for key, value in evidence.items():
    log(f"{key}: {value:.4f}")

# ============================================================
# 4. VERIFY DEVELOPMENT PREDICTION CONTRACT
# ============================================================

log("\n4. DEVELOPMENT PREDICTION CONTRACT")

expected_counts = {
    1: 860,
    2: 934,
    3: 779
}

KEYS = [
    "outer_fold",
    "crossfit_fold",
    "requirementID"
]

prediction_contract = []

for fold, expected in expected_counts.items():

    operational = pd.read_csv(
        OUT / "predictions/integrated" /
        f"fold_{fold}/06_traditional_operational_predictions.csv",
        dtype={"requirementID": str}
    )

    gold = pd.read_csv(
        OUT / "metrics/integrated" /
        f"fold_{fold}/06_traditional_gold_outcomes.csv",
        dtype={"requirementID": str}
    )

    check(
        f"Fold {fold}: correct development records",
        len(operational) == len(gold) == expected
    )

    check(
        f"Fold {fold}: prediction and gold alignment",
        operational[KEYS].equals(gold[KEYS])
    )

    check(
        f"Fold {fold}: unique development identifiers",
        not operational.duplicated(
            ["outer_fold", "requirementID"]
        ).any()
    )

    classifier_columns = [
        column for column in operational.columns
        if column.startswith("B02__prob__")
    ]

    check(
        f"Fold {fold}: B02 probability dimensions",
        len(classifier_columns) == 49
    )

    check(
        f"Fold {fold}: D02 non-conformance prediction available",
        "D02__prob__non_conformance"
        in operational.columns
    )

    check(
        f"Fold {fold}: no raw defect outcomes in operational table",
        not {
            "non_conformance",
            "non_singularity",
            "ambiguity_cue_present"
        }.intersection(operational.columns)
    )

    prediction_contract.append({
        "outer_fold": fold,
        "development_records": expected,
        "classifier": "B02",
        "defect_predictor": "D02",
        "classification_dimensions": 49,
        "primary_defect": "non_conformance"
    })

# ============================================================
# 5. SCIENTIFIC DECISION REGISTER
# ============================================================

log("\n5. SCIENTIFIC DECISION REGISTER")

decision_status = (
    "APPROVED" if args.approve_baselines
    else "PENDING"
)

decisions = [
    (
        "BD01",
        "B02 as primary classification fallback"
    ),
    (
        "BD02",
        "D02 as primary non-conformance predictor"
    ),
    (
        "BD03",
        "Retain B01, D00 and D01 comparators"
    ),
    (
        "BD04",
        "Preserve original B03 and exploratory variants"
    ),
    (
        "BD05",
        "Defer full transformer experiments"
    ),
    (
        "BD06",
        "Retain frozen taxonomy, targets and partitions"
    ),
    (
        "BD07",
        "Retain original research questions and hypotheses"
    ),
    (
        "BD08",
        "Retain original threshold and primary comparisons"
    ),
    (
        "BD09",
        "Restrict subsequent development to approved partitions"
    ),
    (
        "BD10",
        "Keep calibration and outer test execution blocked"
    )
]

decision_rows = [
    {
        "decision_id": identifier,
        "decision": description,
        "status": decision_status
    }
    for identifier, description in decisions
]

log(pd.DataFrame(decision_rows).to_string(index=False))

# ============================================================
# 6. REVIEW-ONLY EXIT
# ============================================================

if not args.approve_baselines:

    log("\nREVIEW-ONLY EXECUTION")
    log("All prerequisite checks passed.")
    log("Scientific baseline approval: PENDING")
    log("Protocol amendment created: NO")
    log("Model training performed: NO")
    log("Outer test access: BLOCKED")

    raise SystemExit(0)

# ============================================================
# 7. RECORD VERSIONED PROTOCOL AMENDMENT
# ============================================================

log("\n7. RECORD VERSIONED PROTOCOL AMENDMENT")

authorization_path = (
    CONFIGS / "00_experimental_authorization.json"
)

original_authorization = read_json(authorization_path)

check(
    "Original outer test prediction remains prohibited",
    original_authorization["outer_test_prediction_allowed"]
    is False
)

check(
    "Original outer test metric computation prohibited",
    original_authorization["outer_test_metric_computation_allowed"]
    is False
)

check(
    "Original full transformer execution prohibited",
    original_authorization["full_transformer_execution_allowed"]
    is False
)

amendment = {
    "research_name": "DSHC",
    "amendment_id": "DSHC_v1_Baseline_Amendment_01",
    "approved_at": TIMESTAMP,

    "approval_method": "Explicit researcher command-line approval",
    "researcher_explicit_approval": True,

    "frozen_release": "DSHC_v1",
    "frozen_release_manifest_sha256": release_hash,
    "frozen_inventory_sha256": release["inventory_sha256"],

    "baseline_proposal_sha256": sha256(proposal_path),

    "original_authorization_sha256":
        sha256(authorization_path),

    "primary_classifier": "B02",
    "primary_defect_predictor": "D02",
    "primary_defect": "non_conformance",

    "classification_comparators": ["B01"],
    "defect_comparators": ["D00", "D01"],

    "secondary_defect": "non_singularity",
    "exploratory_defect": "ambiguity_cue_present",

    "transformer_status": {
        "B03": "Preserved feasibility evidence",
        "B03_W1": "Preserved exploratory evidence",
        "B03_W2": "Deferred optional extension",
        "B04": "Deferred",
        "D03": "Deferred"
    },

    "decision_evidence": evidence,

    "classification_threshold": 0.5,
    "primary_classification_metric": "child_micro_f1",
    "primary_error_target": "child_exact_set_error",
    "primary_error_comparison": ["E03", "E04"],
    "primary_selective_comparison": ["S04", "S05"],

    "research_questions_modified": False,
    "hypotheses_modified": False,
    "taxonomy_modified": False,
    "dataset_modified": False,
    "partitions_modified": False,

    "original_protocol_preserved": True,

    "decision_based_on_development_evidence": True,

    "development_feature_implementation_allowed": True,

    "reserved_calibration_access_authorized": False,
    "outer_test_execution_authorized": False,
    "full_transformer_budget_authorized": False,

    "empirical_hypotheses_tested": False
}

amendment_path = (
    CONFIGS / "10_approved_baseline_amendment.json"
)

save_json(amendment_path, amendment)

# ============================================================
# 8. DOCUMENT SCIENTIFIC RATIONALE
# ============================================================

protocol_path = (
    PROTOCOL / "10_phase4_baseline_protocol_amendment.md"
)

protocol_text = f"""# DSHC Baseline Protocol Amendment

**Amendment:** DSHC_v1_Baseline_Amendment_01

**Approval date:** {TIMESTAMP}

## Decision

B02 is approved as the primary classification fallback.
D02 is approved as the primary non-conformance predictor.

B01, D00 and D01 remain traditional comparators.

## Development Evidence

- B02 mean child micro-F1: {evidence['B02_mean_child_micro_f1']:.4f}
- B02 mean exact-set error: {evidence['B02_mean_exact_set_error']:.4f}
- D02 non-conformance AP: {evidence['D02_non_conformance_average_precision']:.4f}
- D02 non-conformance AUROC: {evidence['D02_non_conformance_auroc']:.4f}

B03 exhibited empty prediction collapse under the
tested unweighted training configuration.

Weighted variants reduced empty predictions, but W2
emitted only two or three child categories per inspected
nested validation fold.

Weighted probability interpretation remains unresolved.

## Scope and Limitations

This decision uses development evidence rather than
independent outer test outcomes.

The exploratory transformer results do not establish
general superiority of traditional classifiers.

The computational budget is feasible in principle,
but full transformer experiments remain deferred.

## Preserved Experimental Design

The frozen dataset, annotation policies, taxonomy,
partitions, research questions and hypotheses remain
unchanged.

The primary error-estimator comparison remains E03/E04.
The primary selective comparison remains S04/S05.

## Authorization

Development feature implementation is authorized.

Reserved calibration access, outer test evaluation
and full transformer execution remain prohibited.

No empirical research hypothesis has been tested.

The original frozen protocol and authorization
configuration remain unchanged.
"""

protocol_path.write_text(
    protocol_text,
    encoding="utf-8"
)

SAVED.append(protocol_path)

# ============================================================
# 9. FINAL ARTIFACT PRESERVATION
# ============================================================

log("\n9. ARTIFACT PRESERVATION")

for relative, expected in verified.items():

    assert sha256(ROOT / relative) == expected

check("Inherited artifacts preserved", True)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check("All 422 frozen artifacts preserved", True)

check(
    "Frozen release manifest preserved",
    sha256(release_path) == release_hash
)

check(
    "Original authorization configuration preserved",
    sha256(authorization_path)
    == amendment["original_authorization_sha256"]
)

# ============================================================
# 10. SAVE APPROVAL RECORDS
# ============================================================

save_csv(
    TABLES / "10_scientific_baseline_decision_register.csv",
    decision_rows
)

save_csv(
    TABLES / "10_approved_prediction_contract.csv",
    prediction_contract
)

save_csv(
    TABLES / "10_scientific_approval_validation_checks.csv",
    CHECKS
)

manifest = {
    "research_name": "DSHC",
    "phase": 4,
    "script": "10",
    "created_at": TIMESTAMP,

    "verified_inherited_artifacts": len(verified),
    "frozen_artifacts_verified": 422,

    "prerequisite_scripts_verified": len(required_scripts),

    "scientific_decisions_approved": len(decisions),

    "validation_checks": len(CHECKS),

    "all_validation_checks_passed": all(
        row["status"] == "PASS"
        for row in CHECKS
    ),

    "primary_classifier": "B02",
    "primary_defect_predictor": "D02",
    "primary_defect": "non_conformance",

    "researcher_explicit_approval": True,
    "primary_baseline_decision_approved": True,
    "baseline_protocol_amendment_approved": True,

    "approved_amendment_path":
        str(amendment_path.relative_to(ROOT)),

    "approved_amendment_sha256": sha256(amendment_path),

    "development_feature_implementation_authorized": True,

    "uncertainty_features_implemented": False,
    "error_estimators_trained": False,

    "model_training_performed": False,
    "full_transformer_budget_authorized": False,

    "reserved_calibration_access_authorized": False,
    "outer_test_execution_authorized": False,

    "empirical_hypotheses_tested": False,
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
    VALIDATED /
    "10_scientific_baseline_approval_manifest.json",
    manifest
)

# ============================================================
# 11. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("10 | FINAL SCIENTIFIC BASELINE APPROVAL SUMMARY")
log("=" * 80)

log(f"Prerequisite scripts verified : {len(required_scripts)}")
log(f"Inherited artifacts verified : {len(verified)}")
log("Frozen artifacts verified    : 422")
log(f"Scientific decisions approved: {len(decisions)}")
log(f"Validation checks            : {len(CHECKS)}")

log("\nRESEARCH STATUS")

log("Primary classifier           : B02")
log("Primary defect predictor     : D02")
log("Primary defect               : NON-CONFORMANCE")
log("Scientific baseline approval : APPROVED")
log("Baseline protocol amendment  : APPROVED")
log("Original protocol preserved  : YES")
log("Development feature work     : AUTHORIZED")
log("Full transformer budget      : NOT APPROVED")
log("Reserved calibration access  : BLOCKED")
log("Outer test access            : BLOCKED")
log("Model training               : NO")
log("Research hypotheses tested   : NO")

log("\nSAVED OUTPUTS")

for path in SAVED:
    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("10 | SCIENTIFIC BASELINE APPROVAL COMPLETED")
log("=" * 80)

(
    REPORTS /
    "10_scientific_baseline_approval_report.txt"
).write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
