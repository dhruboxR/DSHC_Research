from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import argparse

import numpy as np
import pandas as pd

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
BASE = ROOT / "experiments/baselines"
WORK = ROOT / "experiments/defect_error_association"
OUT = WORK / "outputs"

V = OUT / "validated"
T = OUT / "tables"
C = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

CHECKS = []
SAVED = []
VERIFIED = {}

parser = argparse.ArgumentParser()
parser.add_argument("--approve-closure", action="store_true")
args = parser.parse_args()


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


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
        json.dumps(data, indent=2, allow_nan=False)
    )
    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 5 | DEFECT-ERROR ASSOCIATION")
print("09 | FINAL READINESS AND SCIENTIFIC CLOSURE")
print("=" * 72)

# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

baseline_manifests = {}
association_manifests = {}

for directory in [BASE / "outputs/validated", V]:

    for path in sorted(directory.glob("*manifest.json")):

        if directory == V and path.name.startswith("09_"):
            continue

        manifest = read_json(path)

        if "exported_artifacts" not in manifest:
            continue

        check(
            f"Inherited manifest: {path.name}",
            manifest["all_validation_checks_passed"]
        )

        script = str(manifest["script"])

        collection = (
            association_manifests
            if directory == V
            else baseline_manifests
        )

        check(
            f"Unique script: {directory}/{script}",
            script not in collection
        )

        collection[script] = manifest

        for artifact in manifest["exported_artifacts"]:

            relative = artifact["path"]
            expected = artifact["sha256"]

            assert sha256(ROOT / relative) == expected

            if relative in VERIFIED:
                assert VERIFIED[relative] == expected

            VERIFIED[relative] = expected

required_baselines = {
    f"{i:02d}" for i in range(14)
} | {"08A", "08B", "08C", "08D", "13A"}

check(
    "All nineteen Phase 4 scripts verified",
    required_baselines <= set(baseline_manifests)
)

check(
    "All nine preceding Phase 5 scripts verified",
    {f"{i:02d}" for i in range(9)}
    <= set(association_manifests)
)

check(
    "Phase 4 scientific closure approved",
    baseline_manifests["13A"][
        "phase4_scientific_closure_approved"
    ]
)

# ============================================================
# 2. FROZEN DATASET INTEGRITY
# ============================================================

release_path = FREEZE / "DSHC_v1_release_manifest.json"
release = read_json(release_path)
release_hash = sha256(release_path)

initial = association_manifests["00"]

check(
    "Frozen release unchanged",
    release_hash == initial["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check(
    "All 422 frozen artifacts verified",
    len(release["artifacts"]) == 422
)

auth = read_json(C / "00_phase5_authorization.json")

check(
    "Reserved partitions and formal testing blocked",
    not auth["formal_hypothesis_testing_allowed"]
    and not auth["outer_test_access_allowed"]
    and not auth["reserved_calibration_access_allowed"]
)

# ============================================================
# 3. RECONCILE PHASE 5 FINDINGS
# ============================================================

a01 = pd.read_csv(
    T / "04_A01_unadjusted_associations.csv"
)

adjusted = pd.read_csv(
    T / "05_adjusted_association_diagnostics.csv"
)

sensitivity = pd.read_csv(
    T / "07_separation_sensitivity_results.csv"
)

structural = pd.read_csv(
    T / "05_structural_separation_diagnostics.csv"
)

residual = pd.read_csv(
    T / "08_residual_separation_diagnostics.csv"
)

comparison = pd.read_csv(
    T / "08_matched_association_comparison.csv"
)

check(
    "All nine A01 models estimable",
    len(a01) == 9
    and a01["status"].eq("ESTIMABLE").all()
)

check(
    "All eighteen adjusted models separated",
    len(adjusted) == 18
    and adjusted["status"].eq(
        "QUASI_COMPLETE_SEPARATION"
    ).all()
)

check(
    "Structural separation reproduced",
    structural["training_absent_gold_records"].sum() == 48
    and structural["errors"].sum() == 48
    and structural["correct"].sum() == 0
)

a04 = sensitivity.loc[sensitivity["model"].eq("A04")]
a05 = sensitivity.loc[sensitivity["model"].eq("A05")]

check(
    "All twenty-seven A04 models estimable",
    len(a04) == 27
    and a04["status"].eq("ESTIMABLE").all()
)

check(
    "A05 feasibility reconciled",
    len(a05) == 9
    and a05["status"].eq("ESTIMABLE").sum() == 3
)

cardinality = residual.loc[
    residual["design"].eq("SINGLE_PREDICTOR")
    & residual["predictors"].eq("gold_child_cardinality")
    & residual["status"].eq("QUASI_COMPLETE_SEPARATION")
]

check(
    "Residual cardinality separation reproduced",
    set(cardinality["outer_fold"]) == {1, 3}
)

primary = comparison.loc[
    comparison["defect"].eq("non_conformance")
].sort_values("outer_fold")

check(
    "Primary association direction reversals",
    primary["direction_reversal"].sum() == 2
)

# ============================================================
# 4. INFERENCE POLICY RECONCILIATION
# ============================================================

inference = read_json(
    C / "06_cluster_inference_contract.json"
)

check(
    "Registered bootstrap replicate count",
    inference["bootstrap_replicates"] == 10000
)

check(
    "Registered random seed",
    inference["random_seed"] == 2026
)

check(
    "Whole-component resampling",
    inference["resampling_unit"] == "Whole leakage component"
)

check(
    "Fold-stratified resampling",
    inference["stratification"] == "Outer evaluation fold"
)

check(
    "Minimum valid replicate fraction",
    inference["minimum_valid_replicate_fraction"] == 0.95
)

check(
    "Multiplicity-adjusted confidence level",
    np.isclose(
        inference["bonferroni_confidence_level"],
        1 - 0.05 / 3
    )
)

check(
    "Practical risk difference threshold preserved",
    inference["primary_practical_rd_threshold"] == 0.03
)

check(
    "Synthetic inference validated",
    association_manifests["06"][
        "synthetic_bootstrap_validated"
    ]
)

# ============================================================
# 5. METHODOLOGICAL DECISION REGISTER
# ============================================================

approved = args.approve_closure

decisions = [
    ("MD01", "Preserve A02 as the primary association model"),
    ("MD02", "Report separated primary models as infeasible"),
    ("MD03", "Preserve A03 as original adjustment sensitivity"),
    ("MD04", "Retain A04 as exploratory penalized sensitivity"),
    ("MD05", "Retain A05 as restricted-population sensitivity"),
    ("MD06", "Preserve all negative development findings"),
    ("MD07", "Preserve original research hypotheses"),
    ("MD08", "Continue RQ2 independently of RQ1 feasibility"),
    ("MD09", "Keep reserved calibration and outer test blocked"),
    ("MD10", "Require final inference integration validation")
]

decision_register = [
    {
        "decision_id": identifier,
        "decision": description,
        "status": "APPROVED" if approved else "PROPOSED"
    }
    for identifier, description in decisions
]

save_csv(
    T / "09_methodological_decision_register.csv",
    decision_register
)

# ============================================================
# 6. RESEARCH LIMITATIONS REGISTER
# ============================================================

limitations = [
    {
        "id": "L01",
        "limitation": "Structural separation",
        "evidence": "48 of 48 training-absent slots erroneous",
        "handling": "Preserve A02 and report infeasibility"
    },
    {
        "id": "L02",
        "limitation": "Residual cardinality separation",
        "evidence": "Supported-label folds 1 and 3",
        "handling": "Report A05 infeasibility"
    },
    {
        "id": "L03",
        "limitation": "Adjusted direction instability",
        "evidence": "A04 reverses A01 direction in two folds",
        "handling": "Preserve negative development evidence"
    },
    {
        "id": "L04",
        "limitation": "Regularization dependence",
        "evidence": "A04 uses fixed C values 0.1, 1 and 10",
        "handling": "Exploratory sensitivity only"
    },
    {
        "id": "L05",
        "limitation": "Repeated development observations",
        "evidence": "2573 OOF slots across overlapping populations",
        "handling": "No independent-record inference"
    },
    {
        "id": "L06",
        "limitation": "Inference validation scope",
        "evidence": "Synthetic bootstrap tests only",
        "handling": "Reconcile final implementation before testing"
    },
    {
        "id": "L07",
        "limitation": "Full adjusted bootstrap runtime unknown",
        "evidence": "Only 100 adjusted replicates benchmarked",
        "handling": "Benchmark before final execution"
    }
]

save_csv(
    T / "09_research_limitations_register.csv",
    limitations
)

# ============================================================
# 7. PHASE 5 READINESS ASSESSMENT
# ============================================================

gates = [
    ("G01", "Association datasets",
     association_manifests["01"][
         "association_dataset_constructed"
     ]),

    ("G02", "Descriptive analysis",
     association_manifests["02"][
         "descriptive_association_completed"
     ]),

    ("G03", "Covariate validation",
     association_manifests["03"][
         "covariate_validation_completed"
     ]),

    ("G04", "Unadjusted association",
     association_manifests["04"][
         "unadjusted_model_implemented"
     ]),

    ("G05", "Adjusted model implementation",
     association_manifests["05"][
         "adjusted_model_implementation_completed"
     ]),

    ("G06", "Separation detection",
     association_manifests["05"][
         "separation_detection_validated"
     ]),

    ("G07", "Synthetic cluster inference",
     association_manifests["06"][
         "synthetic_bootstrap_validated"
     ]),

    ("G08", "Sensitivity implementation",
     association_manifests["07"][
         "sensitivity_analysis_implemented"
     ]),

    ("G09", "Development diagnostics",
     association_manifests["08"][
         "development_diagnostics_completed"
     ]),

    ("G10", "Negative findings preserved",
     association_manifests["08"][
         "negative_findings_preserved"
     ])
]

for identifier, description, passed in gates:
    check(f"{identifier}: {description}", passed)

save_csv(
    T / "09_phase5_readiness_gates.csv",
    [
        {
            "gate": identifier,
            "description": description,
            "status": "PASS"
        }
        for identifier, description, _ in gates
    ]
)

# ============================================================
# 8. SCIENTIFIC CLOSURE CONFIGURATION
# ============================================================

closure = {
    "research_name": "DSHC",
    "phase": 5,
    "primary_classifier": "B02",
    "primary_defect": "non_conformance",
    "primary_outcome": "child_exact_set_error",
    "primary_model": "A02",

    "primary_development_analysis_status":
        "INFEASIBLE_QUASI_COMPLETE_SEPARATION",

    "primary_hypothesis_status": "UNTESTED",

    "A01_role": "Unadjusted comparison",
    "A03_role": "Original adjustment sensitivity",
    "A04_role": "Exploratory penalized sensitivity",
    "A05_role": "Restricted-population sensitivity",

    "A04_reference_C": 1.0,
    "A04_sensitivity_C": [0.1, 1.0, 10.0],

    "primary_model_changed": False,
    "research_hypotheses_changed": False,
    "negative_findings_preserved": True,

    "confirmatory_sensitivity_use_approved": False,
    "exploratory_sensitivity_protocol_approved": approved,

    "final_frozen_inference_utility_reconciliation_pending": True,
    "full_adjusted_bootstrap_benchmark_pending": True,

    "phase5_technical_implementation_completed": True,
    "researcher_explicit_closure_approval": approved,
    "phase5_scientific_closure_approved": approved,
    "phase6_development_implementation_authorized": approved,

    "formal_hypothesis_testing_authorized": False,
    "outer_test_execution_authorized": False,
    "reserved_calibration_access_authorized": False,
    "full_transformer_budget_authorized": False,
    "empirical_hypotheses_tested": False
}

save_json(
    C / "09_phase5_scientific_closure.json",
    closure
)

# ============================================================
# 9. ARTIFACT PRESERVATION
# ============================================================

for relative, expected in VERIFIED.items():
    assert sha256(ROOT / relative) == expected

for artifact in release["artifacts"]:
    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check(
    "Frozen release preserved",
    sha256(release_path) == release_hash
)

check("Inherited artifacts preserved", True)

save_csv(
    T / "09_phase5_closure_validation_checks.csv",
    CHECKS
)

# ============================================================
# 10. FINAL MANIFEST
# ============================================================

manifest = {
    **closure,
    "script": "09",
    "created_at": datetime.now(timezone.utc).isoformat(),

    "phase4_scripts_verified": 19,
    "phase5_planned_scripts_completed": 10,
    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,
    "development_oof_slots": 2573,

    "unadjusted_model_attempts": 9,
    "adjusted_model_attempts": 18,
    "sensitivity_model_attempts": 36,
    "structural_error_slots": 48,
    "primary_direction_reversals": 2,

    "technical_readiness_gates": len(gates),
    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,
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
    V / "09_phase5_scientific_closure_manifest.json",
    manifest
)

# ============================================================
# 11. COMPACT FINAL SUMMARY
# ============================================================

report = f"""
========================================================================
09 | FINAL PHASE 5 SCIENTIFIC CLOSURE SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Phase 5 planned scripts      : 10/10
Technical readiness gates    : {len(gates)}/10
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

SCIENTIFIC FINDINGS
A01 estimable models         : 9/9
A02/A03 estimable models     : 0/18
A04 estimable models         : 27/27
A05 estimable models         : 3/9
Structural error slots       : 48/48
Primary direction reversals  : 2/3

RESEARCH STATUS
Phase 5 implementation       : COMPLETED
Primary association model    : A02 PRESERVED
Primary hypothesis H1        : UNTESTED
Negative findings            : PRESERVED
Sensitivity protocol         : {"APPROVED (EXPLORATORY)" if approved else "PENDING"}
Phase 5 scientific closure    : {"APPROVED" if approved else "PENDING"}
Phase 6 implementation        : {"AUTHORIZED" if approved else "BLOCKED"}
Final inference integration   : PENDING
Formal hypothesis testing     : BLOCKED
Reserved calibration access   : BLOCKED
Outer test access             : BLOCKED
Frozen artifacts modified     : NO
"""

print(report)

(
    OUT / "reports/09_phase5_scientific_closure_report.txt"
).write_text(report)
