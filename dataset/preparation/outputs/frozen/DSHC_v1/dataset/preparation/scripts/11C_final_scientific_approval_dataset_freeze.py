from pathlib import Path
from datetime import datetime

import argparse
import hashlib
import json
import shutil

import pandas as pd
import numpy as np

# ============================================================
# DSHC RESEARCH
# PHASE 3 | FINAL SCIENTIFIC REVIEW
# 11C | SCIENTIFIC APPROVAL AND CONTROLLED DATASET FREEZE
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

EXP = ROOT / "dataset/exploration/outputs"
PREP = ROOT / "dataset/preparation/outputs"

TABLE_DIR = PREP / "tables"
REPORT_DIR = PREP / "reports"
VALIDATED_DIR = PREP / "validated"
SCRIPT_DIR = ROOT / "dataset/preparation/scripts"
SPLIT_DIR = PREP / "splits"

PROTOCOL_DIR = ROOT / "documentation/experimental_protocol"

FREEZE_DIR = PREP / "frozen" / "DSHC_v1"

SOURCE = EXP / "validated/Promise++_utf8_candidate.csv"

REPORT = []
CHECKS = []
SAVED = []

parser = argparse.ArgumentParser()

parser.add_argument(
    "--approve",
    action="store_true",
    help="Record explicit researcher approval of the reviewed protocol."
)

args = parser.parse_args()


def log(message=""):
    print(message)
    REPORT.append(str(message))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def read_csv(path):
    return pd.read_csv(
        path,
        encoding="utf-8",
        dtype=str,
        keep_default_na=False,
        na_filter=False
    )


def save_csv(path, records):

    if not isinstance(records, pd.DataFrame):
        records = pd.DataFrame(records)

    records.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    SAVED.append(path)


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    SAVED.append(path)


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL"
    })

    log(
        f"{name:65s}: "
        f"{'PASS' if passed else 'FAIL'}"
    )

    assert passed, name


log("=" * 80)
log("DSHC RESEARCH")
log("PHASE 3 | FINAL SCIENTIFIC REVIEW")
log("11C | SCIENTIFIC APPROVAL AND CONTROLLED DATASET FREEZE")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

log(
    "Execution mode: "
    + (
        "EXPLICIT APPROVAL"
        if args.approve
        else "REVIEW ONLY"
    )
)

# ============================================================
# 1. INHERITED ARTIFACT INTEGRITY
# ============================================================

log("\n1. INHERITED ARTIFACT INTEGRITY")
log("-" * 80)

candidate = read_json(
    VALIDATED_DIR /
    "11_candidate_dataset_freeze_manifest.json"
)

readiness = read_json(
    VALIDATED_DIR /
    "11_final_protocol_readiness_manifest.json"
)

correction = read_json(
    VALIDATED_DIR /
    "11A_corrective_integration_manifest.json"
)

annotation = read_json(
    VALIDATED_DIR /
    "11B_annotation_evidence_policy_manifest.json"
)

source_hash = sha256(SOURCE)

verified = {}

for manifest in [
    candidate,
    readiness,
    correction,
    annotation
]:

    check(
        "Inherited source checksum matches",
        manifest["source_dataset_sha256"] == source_hash
    )

for inventory in [
    candidate["snapshot_artifacts"],
    readiness["exported_artifacts"],
    correction["exported_artifacts"],
    annotation["exported_artifacts"]
]:

    for artifact in inventory:

        relative = artifact["path"]
        expected = artifact["sha256"]

        path = ROOT / relative

        if relative in verified:

            assert verified[relative] == expected

        if not path.is_file():
            raise FileNotFoundError(path)

        if sha256(path) != expected:

            raise ValueError(
                f"Historical artifact changed: {path}"
            )

        verified[relative] = expected

check(
    "Final technical validation passed",
    readiness["technical_validation_passed"]
)

check(
    "Corrective integration tests passed",
    correction["all_validation_tests_passed"]
)

check(
    "Annotation review tests passed",
    annotation["all_validation_tests_passed"]
)

check(
    "FB01 and FB02 technically resolved",
    set(correction["technically_resolved_blockers"])
    == {"FB01", "FB02"}
)

log(f"Verified inherited artifacts: {len(verified)}")

# ============================================================
# 2. DOCUMENTARY ANNOTATION POLARITY APPROVAL
# ============================================================

log("\n2. DOCUMENTARY ANNOTATION POLARITY REVIEW")
log("-" * 80)

evidence = read_csv(
    TABLE_DIR /
    "11B_annotation_evidence_register.csv"
)

check(
    "Evidence identifiers are unique",
    evidence["evidence_id"].is_unique
)

evidence_index = evidence.set_index(
    "evidence_id"
)

POLARITY_DECISIONS = [
    {
        "variable": "isConforming",

        "defect_target": "non_conformance",

        "defect_value": "0",

        "nondefect_value": "1",

        "evidence_ids": [
            "AE00002",
            "AE00137"
        ],

        "required_excerpt": (
            "isConforming=0"
        ),

        "direct_evidence_id": "AE00137",

        "rationale": (
            "Original manuscript explicitly defines "
            "conforming requirements as 1 and "
            "non-conforming requirements as 0."
        ),

        "research_role": "PRIMARY"
    },

    {
        "variable": "isAtomic",

        "defect_target": "non_singularity",

        "defect_value": "0",

        "nondefect_value": "1",

        "evidence_ids": [
            "AE00005",
            "AE00164",
            "AE00124"
        ],

        "required_excerpt": "isAtomic=0",

        "direct_evidence_id": "AE00164",

        "rationale": (
            "Original manuscript and supplementary "
            "material define multiple distinct "
            "capabilities as non-atomic, encoded 0."
        ),

        "research_role": "SECONDARY_CONDITIONAL"
    },

    {
        "variable": "isAmbiguous",

        "defect_target": "ambiguity_cue_present",

        "defect_value": "1",

        "nondefect_value": "0",

        "evidence_ids": [
            "AE00007",
            "AE00130",
            "AE00189"
        ],

        "required_excerpt": (
            "1: Ambiguous"
        ),

        "direct_evidence_id": "AE00130",

        "rationale": (
            "Original supplementary material explicitly "
            "assigns 1 to ambiguous requirements "
            "and 0 to unambiguous requirements."
        ),

        "research_role": "EXPLORATORY"
    }
]

accepted_evidence = []

for decision in POLARITY_DECISIONS:

    variable = decision["variable"]

    for evidence_id in decision["evidence_ids"]:

        check(
            f"Evidence available: {evidence_id}",
            evidence_id in evidence_index.index
        )

        row = evidence_index.loc[evidence_id]

        check(
            f"Evidence variable aligned: {evidence_id}",
            row["variable"] == variable
        )

        accepted_evidence.append({
            "variable": variable,
            "evidence_id": evidence_id,
            "source": row["source"],
            "location": row["location"],
            "evidence": row["evidence"],
            "review_decision": "ACCEPTED"
        })

    direct = evidence_index.loc[
        decision["direct_evidence_id"],
        "evidence"
    ]

    check(
        f"Explicit numerical polarity: {variable}",
        decision["required_excerpt"] in direct
    )

    log(
        f"{variable} = {decision['defect_value']} "
        f"-> {decision['defect_target']}"
    )

polarity_verified = True

log("All three numerical mappings supported by documentation.")

# ============================================================
# 3. TARGET ENCODING RECONCILIATION
# ============================================================

log("\n3. TARGET ENCODING RECONCILIATION")
log("-" * 80)

population_files = {
    "primary": (
        "04_primary_population_retained.csv",
        "03_primary_provisional_defect_targets.csv",
        1726
    ),

    "alternative_defect": (
        "02_defect_population_candidate.csv",
        "03_alternative_defect_provisional_defect_targets.csv",
        3281
    ),

    "pilot_inclusive": (
        "02_pilot_inclusive_population_candidate.csv",
        "03_pilot_inclusive_provisional_defect_targets.csv",
        1861
    )
}

encoding_checks = []

for population, (
    raw_filename,
    encoded_filename,
    expected_records
) in population_files.items():

    raw = read_csv(
        VALIDATED_DIR / raw_filename
    )

    encoded = read_csv(
        VALIDATED_DIR / encoded_filename
    )

    check(
        f"{population}: expected population size",
        len(raw) == expected_records
    )

    check(
        f"{population}: unique identifiers",
        raw["requirementID"].is_unique
        and encoded["requirementID"].is_unique
    )

    check(
        f"{population}: complete target alignment",
        set(raw["requirementID"])
        == set(encoded["requirementID"])
    )

    aligned = encoded.set_index(
        "requirementID"
    ).loc[
        raw["requirementID"]
    ]

    check(
        f"{population}: project alignment",
        np.array_equal(
            aligned["projectID"].to_numpy(),
            raw["projectID"].to_numpy()
        )
    )

    for decision in POLARITY_DECISIONS:

        variable = decision["variable"]
        target = decision["defect_target"]

        check(
            f"{population}: {variable} binary source values",
            raw[variable].isin(["0", "1"]).all()
        )

        expected = raw[variable].eq(
            decision["defect_value"]
        ).astype(int).to_numpy()

        actual = aligned[target].to_numpy(dtype=int)

        check(
            f"{population}: {target} polarity reconciliation",
            np.array_equal(expected, actual)
        )

        encoding_checks.append({
            "population": population,
            "target": target,
            "records": len(actual),
            "positive_records": int(actual.sum()),
            "negative_records": int(
                (actual == 0).sum()
            ),
            "status": "PASS"
        })

log(
    pd.DataFrame(encoding_checks)
    .to_string(index=False)
)

log("Existing encoded targets require no modification.")

# ============================================================
# 4. ANNOTATION VERSION POLICY
# ============================================================

log("\n4. ANNOTATION VERSION POLICY")
log("-" * 80)

version_summary = read_csv(
    TABLE_DIR /
    "11B_annotation_version_summary.csv"
)

version_summary = version_summary.set_index(
    "variable"
)

EXPECTED_REVISIONS = {
    "isConforming": 28,
    "isAtomic": 525,
    "isAmbiguous": 25
}

EXPECTED_STABLE = {
    "isConforming": 1468,
    "isAtomic": 1043,
    "isAmbiguous": 979
}

for variable in EXPECTED_REVISIONS:

    check(
        f"{variable}: consensus revision count",
        int(
            version_summary.loc[
                variable,
                "consensus_revised"
            ]
        ) == EXPECTED_REVISIONS[variable]
    )

    check(
        f"{variable}: stable sensitivity count",
        int(
            version_summary.loc[
                variable,
                "unchanged_consensus_preserved"
            ]
        ) == EXPECTED_STABLE[variable]
    )

VERSION_POLICY = {
    "primary_annotation_reference": (
        "Audited UTF-8 candidate derived "
        "from the local current dataset release"
    ),

    "primary_dataset_sha256": source_hash,

    "released_annotations_preserved": True,

    "original_rater_annotations_used_as_primary": False,

    "original_rater_reliability_transferred_to_release": False,

    "codebook_release_identity_verified": False,

    "codebook_checksum_mismatch_accepted_as_limitation": True,

    "independent_annotation_correctness_established": False,

    "defect_roles": {
        "non_conformance": "PRIMARY",

        "non_singularity": "SECONDARY_CONDITIONAL",

        "ambiguity_cue_present": "EXPLORATORY"
    },

    "mandatory_sensitivity_populations": {
        "non_conformance": {
            "unchanged_consensus_preserved_records": 1468
        },

        "non_singularity": {
            "unchanged_consensus_preserved_records": 1043
        },

        "ambiguity_cue_present": {
            "unchanged_consensus_preserved_records": 979
        }
    },

    "ambiguity_reference_policy": (
        "Keep benchmark, expert artifact, sample key "
        "and current release reference versions separate."
    ),

    "sensitivity_interpretation": (
        "Consensus-preserved subsets are selected "
        "populations and may differ in classification difficulty."
    ),

    "annotation_revision_causes_established": False,

    "annotation_version_policy_approved": args.approve
}

log(
    "Primary reference: Audited current release annotations"
)

log("Non-conformance: PRIMARY")
log("Non-singularity: SECONDARY_CONDITIONAL")
log("Ambiguity cues: EXPLORATORY")
log("Codebook checksum mismatch: RETAINED LIMITATION")

# ============================================================
# 5. FINAL EXPERIMENTAL SPECIFICATION
# ============================================================

log("\n5. FINAL EXPERIMENTAL SPECIFICATION")
log("-" * 80)

baseline = read_json(
    VALIDATED_DIR /
    "07_base_model_configurations.json"
)

meta = read_json(
    VALIDATED_DIR /
    "07_error_estimator_configuration.json"
)

evaluation = read_json(
    VALIDATED_DIR /
    "08_hierarchical_loss_policy.json"
)

statistics = read_json(
    VALIDATED_DIR /
    "09_bootstrap_inference_policy.json"
)

hypotheses = read_json(
    VALIDATED_DIR /
    "10_experimental_hypotheses_decision_gates_manifest.json"
)

practical = read_json(
    VALIDATED_DIR /
    "10_practical_effect_criteria.json"
)

action = read_json(
    VALIDATED_DIR /
    "10_action_risk_estimator_configuration.json"
)

amendment = read_json(
    VALIDATED_DIR /
    "11A_integration_protocol_amendments.json"
)

taxonomy = read_json(
    VALIDATED_DIR /
    "03_hierarchical_taxonomy.json"
)

FINAL_SPECIFICATION = {
    "research_name": "DSHC",

    "research_scope": (
        "Conditional hierarchical classification "
        "of known product-quality software requirements"
    ),

    "population": {
        "primary_records": 1726,
        "primary_projects": 82,
        "primary_leakage_components": 75,
        "alternative_defect_records": 3281,
        "pilot_inclusive_records": 1861
    },

    "taxonomy": {
        "parent_dimensions": 9,
        "child_dimensions": 40,
        "observed_child_dimensions": 39,
        "unsupported_child": "SF.SIN"
    },

    "experimental_design": {
        "outer_folds": 3,
        "crossfit_folds": 3,
        "nested_tuning_folds": 3,
        "nested_designs": 45,
        "primary_oof_slots": 2573,
        "reserved_calibration": True,
        "project_disjoint": True,
        "detected_duplicate_leakage_controlled": True
    },

    "primary_classification_metric": "child_micro_f1",

    "primary_error_target": "child_exact_set_error",

    "primary_error_detection_metric": "average_precision",

    "primary_error_comparison": ["E03", "E04"],

    "primary_selective_comparison": ["S04", "S05"],

    "primary_coverage": 0.80,

    "primary_defect": "non_conformance",

    "primary_defect_training_population": "primary",

    "initial_classifier_baseline": "B02",

    "transformer_candidate": "B03",

    "transformer_execution_conditional": True,

    "primary_hypotheses": ["H1", "H2", "H3"],

    "exploratory_hypotheses": ["H4"],

    "annotation_policy": VERSION_POLICY,

    "base_model_configuration": baseline,

    "error_estimator_configuration": meta,

    "hierarchical_loss_policy": evaluation,

    "bootstrap_policy": statistics,

    "practical_effect_criteria": practical,

    "action_risk_configuration": action,

    "active_statistical_module": (
        correction["active_statistical_module"]
    ),

    "active_selective_module": (
        correction["active_selective_module"]
    ),

    "integration_amendments": amendment,

    "formal_risk_guarantee": False,

    "causal_claims_allowed": False,

    "external_generalization_established": False
}

check(
    "Primary hypothesis count",
    hypotheses["primary_hypothesis_count"] == 3
)

check(
    "Primary child dimensions",
    len(taxonomy["child_target_columns"]) == 40
)

check(
    "Primary parent dimensions",
    len(taxonomy["parent_target_columns"]) == 9
)

check(
    "Primary error-estimator comparison",
    meta["primary_comparison"] == ["E03", "E04"]
)

check(
    "Error-estimator tuning prohibited",
    meta["hyperparameter_search"] is False
)

check(
    "Action-risk tuning prohibited",
    action["hyperparameter_tuning"] is False
)

check(
    "Primary matched coverage",
    np.isclose(
        practical["H3_primary_coverage"],
        0.80
    )
)

check(
    "Bootstrap replicate count",
    statistics["replicates"] == 10000
)

log("Final specification reconciled.")

# ============================================================
# 6. SCIENTIFIC APPROVAL MATRIX
# ============================================================

log("\n6. SCIENTIFIC APPROVAL MATRIX")
log("-" * 80)

approval = read_csv(
    TABLE_DIR /
    "11_pretraining_approval_matrix.csv"
)

DECISIONS = {
    "AP01": (
        "Source and historical artifact checksums verified."
    ),

    "AP02": (
        "All three numerical annotation mappings "
        "supported by explicit documentary evidence."
    ),

    "AP03": (
        "Version-specific limitations and mandatory "
        "sensitivity analyses documented."
    ),

    "AP04": (
        "Primary conditional population of 1726 "
        "requirements retained."
    ),

    "AP05": (
        "Nine parents and forty child dimensions retained."
    ),

    "AP06": (
        "Retain duplicate records; preserve shared "
        "leakage groups and conflict sensitivity flags."
    ),

    "AP07": (
        "Reuse three outer folds and 45 validated "
        "nested partition designs."
    ),

    "AP08": (
        "Traditional baselines first; transformer budget "
        "remains conditional on development-only feasibility."
    ),

    "AP09": (
        "Use standard metrics and documented custom "
        "omission-aware hierarchical loss."
    ),

    "AP10": (
        "Use conditional paired component bootstrap "
        "inference; association fitting remains an "
        "implementation task."
    ),

    "AP11": (
        "Use proposed practical effect thresholds "
        "as planning criteria, not practitioner-validated costs."
    ),

    "AP12": (
        "Use action-specific loss models, corrected "
        "eligibility utilities and empirical calibration."
    ),

    "AP13": (
        "Create a versioned checksum-controlled "
        "snapshot following explicit approval."
    )
}

approval["review_decision"] = approval[
    "approval_id"
].map(DECISIONS)

check(
    "All approval requirements have documented decisions",
    approval["review_decision"].notna().all()
)

approval["review_status"] = np.where(
    approval["approval_id"].eq("AP01"),
    "APPROVED",
    "READY_FOR_RESEARCHER_APPROVAL"
)

if args.approve:

    approval["review_status"] = "APPROVED"

log(
    approval[
        [
            "approval_id",
            "requirement",
            "review_status"
        ]
    ].to_string(index=False)
)

# ============================================================
# 7. REMAINING IMPLEMENTATION REQUIREMENTS
# ============================================================

log("\n7. REMAINING IMPLEMENTATION REQUIREMENTS")
log("-" * 80)

IMPLEMENTATION_REQUIREMENTS = [
    {
        "id": "IR01",
        "component": "Environment and hardware validation",
        "required_before": "Transformer training",
        "status": "PENDING"
    },

    {
        "id": "IR02",
        "component": "Checkpoint revision verification",
        "required_before": "Transformer training",
        "status": "PENDING"
    },

    {
        "id": "IR03",
        "component": "Traditional classification baseline",
        "required_before": "Empirical classification evaluation",
        "status": "PENDING"
    },

    {
        "id": "IR04",
        "component": "Actual cross-fitted predictions",
        "required_before": "Error-estimator fitting",
        "status": "PENDING"
    },

    {
        "id": "IR05",
        "component": "Operational uncertainty feature computation",
        "required_before": "Error-estimator fitting",
        "status": "PENDING"
    },

    {
        "id": "IR06",
        "component": "Adjusted association regression",
        "required_before": "RQ1 statistical evaluation",
        "status": "PENDING"
    },

    {
        "id": "IR07",
        "component": "Error-estimator fitting",
        "required_before": "RQ2 evaluation",
        "status": "PENDING"
    },

    {
        "id": "IR08",
        "component": "Action-risk regression fitting",
        "required_before": "RQ3 evaluation",
        "status": "PENDING"
    },

    {
        "id": "IR09",
        "component": "Common-range selective AURC",
        "required_before": "Selective AURC reporting",
        "status": "PENDING"
    },

    {
        "id": "IR10",
        "component": "Nonlinear equal-component weighting",
        "required_before": "Component-weighted sensitivity",
        "status": "PENDING"
    },

    {
        "id": "IR11",
        "component": "Probability recalibration",
        "required_before": "Calibrated probability evaluation",
        "status": "PENDING"
    },

    {
        "id": "IR12",
        "component": "Complete transformer resource budget",
        "required_before": "Full transformer experiment",
        "status": "PENDING"
    },

    {
        "id": "IR13",
        "component": "Near-duplicate semantic review",
        "required_before": "Claims of semantic equivalence",
        "status": "PENDING"
    },

    {
        "id": "IR14",
        "component": "Cross-fitted versus refitted score shift",
        "required_before": "Error-estimation interpretation",
        "status": "PENDING"
    }
]

log(
    pd.DataFrame(IMPLEMENTATION_REQUIREMENTS)
    .to_string(index=False)
)

log(
    "\nDataset freeze does not imply that "
    "all experimental implementations are complete."
)

# ============================================================
# 8. FINAL BLOCKER REVIEW
# ============================================================

log("\n8. FINAL BLOCKER REVIEW")
log("-" * 80)

BLOCKERS = [
    {
        "blocker_id": "FB01",
        "issue": "Statistical missing-value contract",
        "status": "RESOLVED",
        "evidence": "11A corrective validation"
    },

    {
        "blocker_id": "FB02",
        "issue": "Fine-action eligibility",
        "status": "RESOLVED",
        "evidence": "11A corrective validation"
    },

    {
        "blocker_id": "FB03",
        "issue": "Binary annotation polarity",
        "status": "EVIDENCE_VERIFIED",
        "evidence": (
            "Explicit original manuscript and "
            "supplementary numerical definitions"
        )
    },

    {
        "blocker_id": "FB04",
        "issue": "Annotation-version suitability",
        "status": (
            "RESOLVED_BY_POLICY_ACCEPTANCE"
            if args.approve
            else "APPROVAL_PENDING"
        ),
        "evidence": (
            "Version-specific policy with documented "
            "unresolved provenance limitations"
        )
    },

    {
        "blocker_id": "FB05",
        "issue": "Scientific protocol approval",
        "status": (
            "APPROVED"
            if args.approve
            else "APPROVAL_PENDING"
        ),
        "evidence": (
            "Explicit researcher approval required"
        )
    }
]

log(
    pd.DataFrame(BLOCKERS)
    .to_string(index=False)
)

# ============================================================
# 9. FINAL DATASET AND PARTITION CHECKS
# ============================================================

log("\n9. FINAL DATASET AND PARTITION CHECKS")
log("-" * 80)

primary = read_csv(
    VALIDATED_DIR /
    "04_primary_population_retained.csv"
)

outer = read_csv(
    SPLIT_DIR /
    "05_outer_partition_assignments.csv"
)

oof = read_csv(
    SPLIT_DIR /
    "06_primary_oof_prediction_slots.csv"
)

check(
    "Final primary requirement count",
    len(primary) == 1726
)

check(
    "Final primary project count",
    primary["projectID"].nunique() == 82
)

check(
    "Primary requirement identifiers unique",
    primary["requirementID"].is_unique
)

check(
    "Primary population excludes pilot records",
    primary["pilotFlag"].eq("0").all()
)

check(
    "Full outer assignment count",
    len(outer) == 10950
)

check(
    "Outer fold assignment uniqueness",
    not outer.duplicated(
        ["fold", "requirementID"]
    ).any()
)

test = outer.loc[
    outer["partition"].eq("test")
    & outer["requirementID"].isin(
        primary["requirementID"]
    )
]

check(
    "Every primary requirement tested once",
    len(test) == 1726
    and test["requirementID"].is_unique
    and set(test["requirementID"])
    == set(primary["requirementID"])
)

check(
    "Final primary leakage components",
    test["leakage_group"].nunique() == 75
)

check(
    "Final OOF prediction slot count",
    len(oof) == 2573
)

check(
    "OOF slots remain unique",
    not oof.duplicated(
        ["outer_fold", "requirementID"]
    ).any()
)

for fold, data in outer.groupby("fold"):

    check(
        f"Fold {fold}: project boundary protection",
        data.groupby("projectID")[
            "partition"
        ].nunique().max() == 1
    )

    check(
        f"Fold {fold}: component boundary protection",
        data.groupby("leakage_group")[
            "partition"
        ].nunique().max() == 1
    )

# ============================================================
# 10. SAVE REVIEW ARTIFACTS
# ============================================================

log("\n10. SAVE FINAL REVIEW ARTIFACTS")
log("-" * 80)

tables = {
    "11C_accepted_annotation_evidence.csv":
        accepted_evidence,

    "11C_annotation_polarity_decisions.csv":
        POLARITY_DECISIONS,

    "11C_target_encoding_reconciliation.csv":
        encoding_checks,

    "11C_scientific_approval_matrix.csv":
        approval,

    "11C_final_blocker_register.csv":
        BLOCKERS,

    "11C_remaining_implementation_requirements.csv":
        IMPLEMENTATION_REQUIREMENTS,

    "11C_final_validation_checks.csv":
        CHECKS
}

for filename, records in tables.items():

    save_csv(
        TABLE_DIR / filename,
        records
    )

save_json(
    VALIDATED_DIR /
    "11C_annotation_version_policy.json",
    VERSION_POLICY
)

save_json(
    VALIDATED_DIR /
    "11C_final_experimental_specification.json",
    FINAL_SPECIFICATION
)

# ============================================================
# 11. FINAL SCIENTIFIC PROTOCOL DOCUMENT
# ============================================================

protocol_path = (
    PROTOCOL_DIR /
    "11C_final_scientific_protocol.md"
)

protocol_lines = [
    "# DSHC Research",
    "",
    "## Final Scientific Protocol",
    "",
    "Status: " + (
        "Researcher approved"
        if args.approve
        else "Pending researcher approval"
    ),
    "",
    "## Research scope",
    "",
    "Conditional classification of known product-quality "
    "software requirements across unseen projects.",
    "",
    "## Dataset",
    "",
    "- Primary requirements: 1726",
    "- Primary projects: 82",
    "- Leakage components: 75",
    "- Parent dimensions: 9",
    "- Child dimensions: 40",
    "- Observed child dimensions: 39",
    "",
    "## Verified annotation semantics",
    ""
]

for decision in POLARITY_DECISIONS:

    protocol_lines.append(
        f"- {decision['variable']} = "
        f"{decision['defect_value']}: "
        f"{decision['defect_target']}"
    )

    protocol_lines.append(
        "  Evidence: "
        + ", ".join(decision["evidence_ids"])
    )

protocol_lines.extend([
    "",
    "## Annotation-version restrictions",
    "",
    "- Preserve current released annotation values.",
    "- Keep historical rater annotations separate.",
    "- Do not transfer historical reliability to revised labels.",
    "- Report the unmatched codebook checksum.",
    "- Perform mandatory version-sensitivity analysis.",
    "",
    "## Experimental design",
    "",
    "- Three leakage-controlled outer folds.",
    "- Three cross-fitting folds.",
    "- Three nested tuning folds.",
    "- Reserved calibration groups.",
    "- 45 validated nested partition designs.",
    "",
    "## Primary research comparisons",
    "",
    "- H1: Adjusted non-conformance/error association.",
    "- H2: E04 minus E03 average precision.",
    "- H3: S04 minus S05 hierarchical risk at 80% coverage.",
    "- H4: Exploratory joint learning comparison.",
    "",
    "## Execution restrictions",
    "",
    "- Traditional machine learning baselines first.",
    "- No gold annotations as operational inputs.",
    "- No outer test outcomes for model selection.",
    "- No unsupported formal risk guarantee.",
    "- No causal claims.",
    "- No external generalization claims without evaluation.",
    "- Transformer execution requires separate resource approval.",
    "",
    "## Approval register",
    ""
])

for _, row in approval.iterrows():

    protocol_lines.append(
        f"- {row['approval_id']}: "
        f"{row['review_status']}."
    )

    protocol_lines.append(
        f"  {row['review_decision']}"
    )

protocol_lines.extend([
    "",
    "## Implementation requirements",
    ""
])

for item in IMPLEMENTATION_REQUIREMENTS:

    protocol_lines.append(
        f"- {item['id']}: {item['component']}"
    )

protocol_lines.extend([
    "",
    "## Scientific limitations",
    "",
    "The annotation definitions are verified, but their "
    "independent semantic correctness is not established.",
    "",
    "The experimental protocol follows prior complete-corpus "
    "exploration and is not independent preregistration.",
    "",
    "The proposed practical improvement thresholds are "
    "research planning assumptions.",
    "",
    "No empirical models or research hypotheses have "
    "been evaluated."
])

protocol_path.write_text(
    "\n".join(protocol_lines) + "\n",
    encoding="utf-8"
)

SAVED.append(protocol_path)

# ============================================================
# 12. CONTROLLED DATASET FREEZE
# ============================================================

log("\n13. HISTORICAL ARTIFACT PRESERVATION")
log("-" * 80)

for relative, expected in verified.items():

    assert sha256(
        ROOT / relative
    ) == expected

check(
    "Original inherited artifacts preserved",
    True
)

check(
    "Original source dataset preserved",
    sha256(SOURCE) == source_hash
)

# Refresh validation table with final checks.

save_csv(
    TABLE_DIR /
    "11C_final_validation_checks.csv",
    CHECKS
)


log("\n12. CONTROLLED DATASET FREEZE")
log("-" * 80)

dataset_frozen = False
freeze_inventory = []
freeze_digest = None

if args.approve:

    if FREEZE_DIR.exists():

        raise FileExistsError(
            f"Frozen release already exists: {FREEZE_DIR}. "
            "Do not overwrite an existing research release."
        )

    staging_dir = FREEZE_DIR.with_name(
        FREEZE_DIR.name + "_staging"
    )

    if staging_dir.exists():

        raise FileExistsError(
            f"Staging directory already exists: {staging_dir}"
        )

    staging_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    freeze_paths = set(
        ROOT / relative
        for relative in verified
    )

    freeze_paths.update(SAVED)

    freeze_paths.update([
        SOURCE,

        VALIDATED_DIR /
        "11_candidate_dataset_freeze_manifest.json",

        VALIDATED_DIR /
        "11_final_protocol_readiness_manifest.json",

        VALIDATED_DIR /
        "11A_corrective_integration_manifest.json",

        VALIDATED_DIR /
        "11B_annotation_evidence_policy_manifest.json",

        Path(__file__).resolve()
    ])

    for path in sorted(freeze_paths):

        relative = path.relative_to(ROOT)

        destination = staging_dir / relative

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        shutil.copy2(
            path,
            destination
        )

        original_hash = sha256(path)
        frozen_hash = sha256(destination)

        if original_hash != frozen_hash:

            raise RuntimeError(
                f"Frozen copy checksum mismatch: {relative}"
            )

        freeze_inventory.append({
            "path": str(relative),
            "size_bytes": destination.stat().st_size,
            "sha256": frozen_hash
        })

    freeze_digest = hashlib.sha256(
        json.dumps(
            freeze_inventory,
            sort_keys=True,
            ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()

    release_manifest = {
        "research_name": "DSHC",

        "release_id": "DSHC_v1",

        "created_at": datetime.now().isoformat(),

        "source_dataset_sha256": source_hash,

        "artifact_count": len(freeze_inventory),

        "inventory_sha256": freeze_digest,

        "artifacts": freeze_inventory,

        "researcher_approval": True,

        "binary_polarities_approved": True,

        "annotation_version_policy_approved": True,

        "dataset_frozen": True,

        "protocol_approved": True,

        "baseline_implementation_authorized": True,

        "development_only_baseline_validation_authorized": True,

        "outer_test_execution_authorized": False,

        "full_transformer_budget_authorized": False,

        "filesystem_immutability_guaranteed": False,

        "model_training_performed": False
    }

    release_path = (
        staging_dir / "DSHC_v1_release_manifest.json"
    )

    release_path.write_text(
        json.dumps(
            release_manifest,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # Verify historical artifacts again before
    # publishing the staged release.

    for relative, expected in verified.items():

        assert sha256(
            ROOT / relative
        ) == expected

    staging_dir.rename(FREEZE_DIR)

    dataset_frozen = True

    log(f"Frozen release: {FREEZE_DIR}")
    log(f"Frozen artifacts: {len(freeze_inventory)}")
    log(f"Inventory SHA-256: {freeze_digest}")

else:

    log("Review-only mode.")
    log("No frozen release created.")
    log("Explicit researcher approval remains required.")

# ============================================================
# 13. HISTORICAL ARTIFACT PRESERVATION
# ============================================================

# 14. FINAL PHASE 3 MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",

    "phase": 3,

    "script": "11C",

    "created_at": datetime.now().isoformat(),

    "source_dataset_sha256": source_hash,

    "verified_inherited_artifacts": len(verified),

    "validation_checks": len(CHECKS),

    "all_validation_checks_passed": all(
        item["status"] == "PASS"
        for item in CHECKS
    ),

    "primary_records": 1726,

    "primary_projects": 82,

    "primary_leakage_components": 75,

    "planned_scripts_completed": 12,

    "corrective_scripts_executed": 3,

    "annotation_polarity_evidence_verified": (
        polarity_verified
    ),

    "binary_polarities_approved": args.approve,

    "annotation_version_policy_finalized": args.approve,

    "codebook_release_identity_established": False,

    "scientific_protocol_approved": args.approve,

    "experimental_protocol_finalized": args.approve,

    "researcher_explicit_approval": args.approve,

    "dataset_frozen": dataset_frozen,

    "frozen_release": (
        str(FREEZE_DIR.relative_to(ROOT))
        if dataset_frozen
        else None
    ),

    "frozen_artifact_count": len(freeze_inventory),

    "frozen_inventory_sha256": freeze_digest,

    "baseline_implementation_authorized": (
        dataset_frozen
    ),

    "development_only_baseline_validation_authorized": (
        dataset_frozen
    ),

    "modeling_approved": False,

    "outer_test_execution_authorized": False,

    "full_transformer_budget_authorized": False,

    "empirical_model_evaluation_authorized": False,

    "model_training_performed": False,

    "actual_oof_predictions_generated": False,

    "empirical_hypotheses_tested": False,

    "formal_statistical_power_established": False,

    "formal_risk_guarantees_established": False,

    "source_records_removed": 0,

    "labels_modified": 0,

    "remaining_implementation_requirements": len(
        IMPLEMENTATION_REQUIREMENTS
    ),

    "exported_artifacts": [
        {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path)
        }
        for path in sorted(set(SAVED))
    ]
}

manifest_path = (
    VALIDATED_DIR /
    "11C_final_scientific_approval_manifest.json"
)

save_json(
    manifest_path,
    manifest
)

# ============================================================
# 15. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("11C | FINAL SCIENTIFIC REVIEW SUMMARY")
log("=" * 80)

log(f"Verified inherited artifacts : {len(verified)}")
log(f"Validation checks             : {len(CHECKS)}")
log("Failed validation checks      : 0")
log("Primary requirements          : 1726")
log("Primary projects              : 82")
log("Leakage components            : 75")
log("Primary OOF slots             : 2573")
log("Planned Phase 3 scripts       : 12/12")
log("Corrective scripts executed   : 3/3")

log("\nANNOTATION DECISIONS")

log("isConforming = 0 : Non-conformance")
log("isAtomic     = 0 : Non-singularity")
log("isAmbiguous  = 1 : Ambiguity cue presence")

log("\nFINAL RESEARCH STATUS")

log("Annotation evidence           : VERIFIED")

log(
    "Annotation approval           : "
    + ("APPROVED" if args.approve else "PENDING")
)

log(
    "Scientific protocol approval  : "
    + ("APPROVED" if args.approve else "PENDING")
)

log(
    "Dataset freeze                : "
    + ("COMPLETED" if dataset_frozen else "PENDING")
)

log(
    "Phase 4 baseline implementation: "
    + ("AUTHORIZED" if dataset_frozen else "PENDING")
)

log("Outer test execution          : NOT AUTHORIZED")
log("Full transformer budget       : NOT APPROVED")
log("Model training                : NO")
log("Empirical hypotheses tested    : NO")
log("Source records removed        : 0")
log("Labels modified               : 0")

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in sorted(set(SAVED)):

    log(str(path.relative_to(ROOT)))

report_path = (
    REPORT_DIR /
    "11C_final_scientific_approval_dataset_freeze_report.txt"
)

log(str(report_path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("11C | FINAL SCIENTIFIC REVIEW COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
