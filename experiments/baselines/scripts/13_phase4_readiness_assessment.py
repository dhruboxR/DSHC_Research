from pathlib import Path
from datetime import datetime
import hashlib
import json

import pandas as pd

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
WORK = ROOT / "experiments/baselines"
OUT = WORK / "outputs"

VALIDATED = OUT / "validated"
TABLES = OUT / "tables"
REPORTS = OUT / "reports"
CONFIGS = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

REPORT = []
SAVED = []
CHECKS = []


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
    return json.loads(path.read_text())


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False)
    )
    SAVED.append(path)


def save_csv(path, data):
    pd.DataFrame(data).to_csv(path, index=False)
    SAVED.append(path)


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL"
    })

    log(f"{name:65s}: {'PASS' if passed else 'FAIL'}")

    if not passed:
        raise RuntimeError(name)


log("=" * 78)
log("DSHC RESEARCH")
log("PHASE 4 | BASELINE IMPLEMENTATION")
log("13 | FINAL PHASE 4 READINESS ASSESSMENT")
log("=" * 78)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

log("\n1. INHERITED ARTIFACT VERIFICATION")

verified = {}
manifests = {}

for path in sorted(VALIDATED.glob("*manifest.json")):

    if path.name.startswith("13_"):
        continue

    manifest = read_json(path)

    if "exported_artifacts" not in manifest:
        continue

    script = str(manifest["script"])

    check(
        f"Script {script} validation",
        manifest["all_validation_checks_passed"]
    )

    assert script not in manifests
    manifests[script] = manifest

    for artifact in manifest["exported_artifacts"]:

        relative = artifact["path"]
        expected = artifact["sha256"]

        assert sha256(ROOT / relative) == expected, relative

        if relative in verified:
            assert verified[relative] == expected

        verified[relative] = expected

required = {
    "00", "01", "02", "03", "04",
    "05", "06", "07", "08",
    "08A", "08B", "08C", "08D",
    "09", "10", "11", "12"
}

check(
    "All seventeen prerequisite scripts verified",
    required <= set(manifests)
)

release_path = FREEZE / "DSHC_v1_release_manifest.json"
release = read_json(release_path)

release_hash = sha256(release_path)

check(
    "Frozen release manifest unchanged",
    release_hash ==
    manifests["00"]["frozen_release_manifest_sha256"]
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
# 2. APPROVED BASELINE CONFIGURATION
# ============================================================

log("\n2. APPROVED BASELINE CONFIGURATION")

approval = manifests["10"]

amendment_path = ROOT / approval["approved_amendment_path"]
amendment = read_json(amendment_path)

check(
    "Approved amendment checksum verified",
    sha256(amendment_path)
    == approval["approved_amendment_sha256"]
)

check(
    "Explicit researcher approval recorded",
    approval["researcher_explicit_approval"]
    and approval["baseline_protocol_amendment_approved"]
)

check(
    "Primary classifier B02",
    amendment["primary_classifier"] == "B02"
)

check(
    "Primary defect predictor D02",
    amendment["primary_defect_predictor"] == "D02"
)

check(
    "Primary defect non-conformance",
    amendment["primary_defect"] == "non_conformance"
)

check(
    "Primary error comparison preserved",
    amendment["primary_error_comparison"] == ["E03", "E04"]
)

check(
    "Primary selective comparison preserved",
    amendment["primary_selective_comparison"] == ["S04", "S05"]
)

check(
    "Classification threshold preserved",
    amendment["classification_threshold"] == 0.5
)

check(
    "Reserved partition execution prohibited",
    not amendment["outer_test_execution_authorized"]
    and not amendment["reserved_calibration_access_authorized"]
)

check(
    "Full transformer execution remains prohibited",
    not amendment["full_transformer_budget_authorized"]
)


# ============================================================
# 3. DEVELOPMENT IMPLEMENTATION READINESS
# ============================================================

log("\n3. DEVELOPMENT IMPLEMENTATION READINESS")

requirements = [
    (
        "G01",
        "Frozen dataset loader",
        manifests["01"]["dataset_loader_validated"]
    ),
    (
        "G02",
        "Traditional preprocessing",
        manifests["02"]["training_target_policy_implemented"]
    ),
    (
        "G03",
        "Traditional baseline integration",
        manifests["06"]["traditional_baseline_integration_completed"]
    ),
    (
        "G04",
        "Matched development predictions",
        manifests["06"]["matched_development_prediction_contract_validated"]
    ),
    (
        "G05",
        "Scientific baseline approval",
        approval["primary_baseline_decision_approved"]
    ),
    (
        "G06",
        "Operational uncertainty features",
        manifests["11"]["uncertainty_features_implemented"]
    ),
    (
        "G07",
        "Prediction structure features",
        manifests["11"]["predicted_structure_features_implemented"]
    ),
    (
        "G08",
        "Linguistic feature integration",
        manifests["11"]["linguistic_controls_integrated"]
    ),
    (
        "G09",
        "Matched E03/E04 feature contract",
        manifests["12"]["matched_E03_E04_contract_validated"]
    ),
    (
        "G10",
        "Primary error targets reconstructed",
        manifests["12"]["primary_error_targets_reconstructed"]
    ),
    (
        "G11",
        "Primary error target trainability",
        manifests["12"]["primary_error_target_trainable_all_outer_folds"]
    )
]

gates = []

for identifier, description, passed in requirements:

    check(f"{identifier}: {description}", passed)

    gates.append({
        "gate_id": identifier,
        "requirement": description,
        "status": "PASS"
    })

gates.append({
    "gate_id": "G12",
    "requirement": "Frozen feature specification semantic reconciliation",
    "status": "PENDING"
})

save_csv(
    TABLES / "13_phase4_readiness_gates.csv",
    gates
)


# ============================================================
# 4. PRIMARY ERROR SUPPORT REVIEW
# ============================================================

log("\n4. PRIMARY ERROR SUPPORT REVIEW")

support = pd.read_csv(
    TABLES / "12_primary_error_target_support.csv"
)

check(
    "All three outer development folds available",
    set(support["outer_fold"]) == {1, 2, 3}
)

check(
    "All 2573 development slots available",
    support["records"].sum() == 2573
)

check(
    "Both error classes represented in every fold",
    support["positive_records"].gt(0).all()
    and support["negative_records"].gt(0).all()
)

log(
    support[[
        "outer_fold",
        "records",
        "positive_records",
        "negative_records",
        "positive_components",
        "negative_components"
    ]].to_string(index=False)
)

total_errors = int(support["positive_records"].sum())
total_correct = int(support["negative_records"].sum())

log(f"Total erroneous OOF slots: {total_errors}")
log(f"Total correct OOF slots: {total_correct}")

log(
    "These are repeated development slots, "
    "not independent population observations."
)


# ============================================================
# 5. FROZEN SEMANTIC REVIEW EVIDENCE
# ============================================================

log("\n5. FROZEN SEMANTIC REVIEW EVIDENCE")

snapshot = read_json(
    VALIDATED /
    "12_frozen_feature_specification_snapshot.json"
)

schema = read_json(
    CONFIGS / "11_operational_feature_schema.json"
)

expected_dimensions = {
    "E00": 1,
    "E01": 116,
    "E02": 126,
    "E03": 155,
    "E04": 156
}

check(
    "Implemented dimensions match registered counts",
    schema["feature_dimensions"] == expected_dimensions
)

check(
    "Matched E03/E04 extension preserved",
    schema["feature_columns"]["E04"] ==
    schema["feature_columns"]["E03"] +
    ["predicted_non_conformance"]
)

# Print the actual frozen policies, not inferred schemas.
# These contents require semantic inspection before approval.

for filename in [
    "07_error_estimator_feature_sets.json",
    "07_error_estimator_configuration.json",
    "07_feature_numerical_policy.json",
    "08_model_selection_metric_policy.json"
]:

    log(f"\n--- {filename} ---")
    log(json.dumps(snapshot[filename], indent=2))

log("\n--- IMPLEMENTED NUMERICAL POLICY ---")

for key, value in schema.items():

    if key != "feature_columns":
        log(f"{key}: {value}")

review = {
    "frozen_feature_specifications": snapshot,
    "implemented_feature_schema": schema,
    "semantic_review_status": "PENDING",
    "automatic_semantic_equivalence_claimed": False,
    "downstream_estimator_training_approved": False
}

save_json(
    VALIDATED / "13_semantic_review_evidence.json",
    review
)


# ============================================================
# 6. REMAINING METHODOLOGICAL REQUIREMENTS
# ============================================================

log("\n6. REMAINING METHODOLOGICAL REQUIREMENTS")

pending = [
    ("R01", "Frozen feature policy semantic reconciliation"),
    ("R02", "Adjusted defect-error association implementation"),
    ("R03", "Error estimator fitting on fold-specific OOF data"),
    ("R04", "Secondary and exploratory error estimator variants"),
    ("R05", "Hierarchical action candidate validation"),
    ("R06", "Action-specific risk estimator training"),
    ("R07", "Selective coverage and hierarchical loss evaluation"),
    ("R08", "Common-range AURC integration"),
    ("R09", "OOF versus final-refit score shift assessment"),
    ("R10", "Authorized reserved calibration execution"),
    ("R11", "Coordinated outer test execution"),
    ("R12", "Cluster-aware statistical inference"),
    ("R13", "Sensitivity and robustness experiments"),
    ("R14", "Transformer and joint-model scope review")
]

save_csv(
    TABLES / "13_remaining_methodological_requirements.csv",
    [
        {
            "requirement_id": identifier,
            "requirement": description,
            "status": "PENDING"
        }
        for identifier, description in pending
    ]
)

log(f"Remaining methodological requirements: {len(pending)}")


# ============================================================
# 7. PHASE 4 IMPLEMENTATION SUMMARY
# ============================================================

log("\n7. PHASE 4 IMPLEMENTATION SUMMARY")

script_titles = {
    "00": "Workspace and dataset integrity",
    "01": "Frozen dataset loader",
    "02": "Training-only preprocessing",
    "03": "Prevalence classification baseline",
    "04": "Logistic classification baseline",
    "05": "Specification defect baselines",
    "06": "Traditional baseline integration",
    "07": "Transformer hardware feasibility",
    "08": "DistilBERT development pilot",
    "08A": "Prediction collapse diagnostics",
    "08B": "Imbalance weight feasibility",
    "08C": "Controlled imbalance experiments",
    "08D": "Matched baseline assessment",
    "09": "Baseline and budget review",
    "10": "Scientific baseline approval",
    "11": "Operational prediction features",
    "12": "Feature and error target validation",
    "13": "Final readiness assessment"
}

inventory = [
    {
        "script": script,
        "description": title,
        "type": (
            "Additional diagnostic"
            if script in {"08A", "08B", "08C", "08D"}
            else "Planned"
        ),
        "status": (
            "SEMANTIC_REVIEW_PENDING"
            if script == "13"
            else "COMPLETED"
        )
    }
    for script, title in script_titles.items()
]

save_csv(
    TABLES / "13_phase4_script_inventory.csv",
    inventory
)

summary = {
    "research_name": "DSHC",
    "phase": 4,
    "planned_scripts": 14,
    "additional_scripts": 4,
    "total_scripts_including_current": 18,
    "primary_classifier": "B02",
    "primary_defect_predictor": "D02",
    "primary_defect": "non_conformance",
    "development_oof_slots": 2573,
    "development_error_slots": total_errors,
    "development_correct_slots": total_correct,
    "feature_dimensions": expected_dimensions,
    "technical_readiness_gates_passed": 11,
    "semantic_review_gates_pending": 1,
    "technical_baseline_implementation_completed": True,
    "phase4_scientific_closure_approved": False,
    "phase5_execution_authorized": False,
    "error_estimator_training_authorized": False,
    "full_transformer_budget_authorized": False,
    "reserved_calibration_access_authorized": False,
    "outer_test_execution_authorized": False,
    "empirical_hypotheses_tested": False
}

save_json(
    VALIDATED / "13_phase4_readiness_summary.json",
    summary
)


# ============================================================
# 8. FINAL ARTIFACT PRESERVATION
# ============================================================

log("\n8. ARTIFACT PRESERVATION")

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

save_csv(
    TABLES / "13_phase4_readiness_validation_checks.csv",
    CHECKS
)


# ============================================================
# 9. FINAL MANIFEST
# ============================================================

save_json(
    VALIDATED / "13_phase4_readiness_manifest.json",
    {
        **summary,
        "script": "13",
        "created_at": datetime.now().isoformat(),
        "verified_inherited_artifacts": len(verified),
        "frozen_artifacts_verified": 422,
        "validation_checks": len(CHECKS),
        "all_validation_checks_passed": True,
        "model_training_performed": False,
        "frozen_artifacts_modified": False,
        "exported_artifacts": [
            {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256(path)
            }
            for path in SAVED
        ]
    }
)

log("\n" + "=" * 78)
log("13 | FINAL PHASE 4 READINESS SUMMARY")
log("=" * 78)

log(f"Inherited artifacts verified : {len(verified)}")
log("Frozen artifacts verified    : 422")
log("Planned scripts              : 14")
log("Additional scripts           : 4")
log("Technical readiness gates    : 11/11")
log("Semantic review              : PENDING")
log(f"Validation checks            : {len(CHECKS)}")
log("Failed validation checks     : 0")

log("\nRESEARCH STATUS")

log("Baseline implementation      : COMPLETED")
log("Primary classifier           : B02")
log("Primary defect predictor     : D02")
log("Scientific phase closure     : PENDING")
log("Phase 5 execution            : NOT AUTHORIZED")
log("Error estimator training     : NOT STARTED")
log("Reserved calibration access  : BLOCKED")
log("Outer test access            : BLOCKED")
log("Research hypotheses tested   : NO")

log("\n13 | PHASE 4 READINESS ASSESSMENT COMPLETED")

(
    REPORTS / "13_phase4_readiness_assessment_report.txt"
).write_text("\n".join(REPORT) + "\n")
