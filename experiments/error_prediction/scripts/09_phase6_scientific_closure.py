from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

BASE = ROOT / "experiments/baselines"
ASSOC = ROOT / "experiments/defect_error_association"
WORK = ROOT / "experiments/error_prediction"

OUT = WORK / "outputs"
V = OUT / "validated"
T = OUT / "tables"
C = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

CHECKS, SAVED, VERIFIED = [], [], {}

parser = argparse.ArgumentParser()

parser.add_argument(
    "--approve-closure",
    action="store_true",
    help="Explicitly approve Phase 6 scientific closure"
)

args = parser.parse_args()
APPROVED = args.approve_closure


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
        json.dumps(data, indent=2, allow_nan=False)
    )

    SAVED.append(path)


def verify_source(path):

    relative = str(path.relative_to(ROOT))

    check(
        f"Verified source: {relative}",
        relative in VERIFIED
        and sha256(path) == VERIFIED[relative]
    )


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 6 | DEFECT-INFORMED ERROR PREDICTION")
print("09 | FINAL READINESS AND SCIENTIFIC CLOSURE")
print("=" * 72)


# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

collections = {}

for name, directory in [
    ("phase4", BASE / "outputs/validated"),
    ("phase5", ASSOC / "outputs/validated"),
    ("phase6", V)
]:

    manifests = {}

    for path in sorted(directory.glob("*manifest.json")):

        if name == "phase6" and path.name.startswith("09_"):
            continue

        manifest = read_json(path)

        if "exported_artifacts" not in manifest:
            continue

        script = str(manifest["script"])

        check(
            f"{name}/{script}: validation passed",
            manifest["all_validation_checks_passed"]
        )

        check(
            f"{name}/{script}: unique manifest",
            script not in manifests
        )

        manifests[script] = manifest

        for artifact in manifest["exported_artifacts"]:

            relative = artifact["path"]
            expected = artifact["sha256"]

            assert sha256(ROOT / relative) == expected, relative

            if relative in VERIFIED:
                assert VERIFIED[relative] == expected

            VERIFIED[relative] = expected

    collections[name] = manifests


p4 = collections["phase4"]
p5 = collections["phase5"]
p6 = collections["phase6"]

required_p4 = {
    f"{i:02d}" for i in range(14)
} | {
    "08A", "08B", "08C", "08D", "13A"
}

check(
    "Phase 4 implementation complete",
    required_p4 <= set(p4)
)

check(
    "Phase 5 implementation complete",
    {f"{i:02d}" for i in range(10)} <= set(p5)
)

check(
    "Phase 6 preceding scripts complete",
    {f"{i:02d}" for i in range(9)} <= set(p6)
)


# ============================================================
# 2. FROZEN RELEASE AND AUTHORIZATION
# ============================================================

release_path = FREEZE / "DSHC_v1_release_manifest.json"

release = read_json(release_path)
release_hash = sha256(release_path)

check(
    "Frozen release manifest preserved",
    release_hash == p6["00"]["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check(
    "Frozen artifact count",
    len(release["artifacts"]) == 422
)

check(
    "Previous scientific closures approved",
    p4["13A"]["phase4_scientific_closure_approved"]
    and p5["09"]["phase5_scientific_closure_approved"]
)

check(
    "Phase 6 development authorized",
    p5["09"]["phase6_development_implementation_authorized"]
)

auth_path = C / "00_phase6_authorization.json"

verify_source(auth_path)
auth = read_json(auth_path)

check(
    "Development implementation authorized",
    auth["development_implementation_allowed"]
    and auth["development_error_estimator_fitting_allowed"]
)

check(
    "Reserved access and formal inference prohibited",
    not auth["outer_test_access_allowed"]
    and not auth["reserved_calibration_access_allowed"]
    and not auth["formal_hypothesis_testing_allowed"]
)

check(
    "Invalid evaluation practices prohibited",
    not auth["in_sample_performance_claims_allowed"]
    and not auth["naive_meta_cross_validation_allowed"]
    and not auth["gold_defects_allowed_as_operational_inputs"]
)

check(
    "No empirical hypotheses tested in Phase 6",
    all(
        not manifest["empirical_hypotheses_tested"]
        for manifest in p6.values()
    )
)

check(
    "No frozen artifacts modified",
    all(
        not manifest["frozen_artifacts_modified"]
        for manifest in p6.values()
    )
)


# ============================================================
# 3. LOAD VERIFIED PHASE 6 EVIDENCE
# ============================================================

paths = {
    "registry":
        T / "08_integrated_estimator_registry.csv",

    "reproduction":
        T / "08_model_probability_reproduction.csv",

    "ranking":
        T / "07_primary_score_ranking_diagnostics.csv",

    "stability":
        T / "07_coefficient_stability_profiles.csv",

    "primary":
        T / "04_matched_primary_training_diagnostics.csv",

    "oracle":
        T / "06_oracle_predicted_defect_coefficients.csv",

    "secondary":
        T / "05_secondary_defect_coefficient_profiles.csv",

    "requirements":
        T / "08_remaining_methodological_requirements.csv"
}

for path in paths.values():
    verify_source(path)

registry = read_csv(paths["registry"])
reproduction = read_csv(paths["reproduction"])
ranking = read_csv(paths["ranking"])
stability = read_csv(paths["stability"])
primary = read_csv(paths["primary"])
oracle = read_csv(paths["oracle"])
secondary = read_csv(paths["secondary"])
requirements = read_csv(paths["requirements"])

check(
    "Thirty unique registered models",
    len(registry) == 30
    and not registry.duplicated([
        "outer_fold", "estimator"
    ]).any()
)

check(
    "All registered estimator configurations",
    set(registry["estimator"])
    == {f"E{i:02d}" for i in range(10)}
)

check(
    "Three models per estimator",
    registry.groupby("estimator").size().eq(3).all()
)

operational = registry.loc[
    registry["operational_configuration_eligible"].eq(True)
]

oracle_registry = registry.loc[
    registry["oracle_only"].eq(True)
]

check(
    "Operational estimator isolation",
    len(operational) == 27
    and not operational["estimator"].eq("E07").any()
)

check(
    "Oracle estimator isolation",
    len(oracle_registry) == 3
    and oracle_registry["estimator"].eq("E07").all()
    and oracle_registry[
        "operational_configuration_eligible"
    ].eq(False).all()
)

check(
    "All model reproductions passed",
    len(reproduction) == 30
    and reproduction["reproduction_passed"].eq(True).all()
    and reproduction["records"].sum() == 25730
)

check(
    "Model reproduction tolerance satisfied",
    reproduction["maximum_probability_difference"]
    .le(1e-10).all()
)

check(
    "Training diagnostic scores prohibited for policy selection",
    registry[
        "diagnostic_scores_policy_selection_eligible"
    ].eq(False).all()
)

check(
    "Reserved prediction remains unauthorized",
    registry["reserved_prediction_authorized"].eq(False).all()
)

check(
    "No independent evaluation completed",
    registry["independent_evaluation_completed"].eq(False).all()
)


# ============================================================
# 4. RECONCILE FROZEN ESTIMATOR SPECIFICATIONS
# ============================================================

contract_path = (
    BASE / "configs/13A_canonical_feature_contract.json"
)

verify_source(contract_path)

contract = read_json(contract_path)
FEATURES = contract["feature_columns"]

check(
    "Primary matched feature comparison preserved",
    FEATURES["E04"] == FEATURES["E03"] + [
        "predicted_non_conformance_probability"
    ]
    and contract["primary_comparison"] == ["E03", "E04"]
)

check(
    "Primary error target preserved",
    contract["primary_error_target"]
    == "child_exact_set_error"
)

check(
    "Oracle specification preserved",
    FEATURES["E07"] == FEATURES["E03"] + [
        "gold_non_conformance"
    ]
)

for row in registry.itertuples(index=False):

    check(
        f"Registered dimensions: {row.outer_fold}/{row.estimator}",
        row.features == len(FEATURES[row.estimator])
    )

    for relative, digest in [
        (row.model_path, row.model_sha256),
        (row.feature_path, row.feature_sha256)
    ]:

        check(
            f"Registry provenance: {relative}",
            relative in VERIFIED
            and VERIFIED[relative] == digest
        )


# ============================================================
# 5. CONSOLIDATE SCIENTIFIC FINDINGS
# ============================================================

primary_coefficients = (
    primary["defect_standardized_coefficient"]
    .to_numpy(dtype=float)
)

check(
    "Three primary fold diagnostics available",
    len(primary_coefficients) == 3
    and np.isfinite(primary_coefficients).all()
)

check(
    "Three primary ranking diagnostics available",
    len(ranking) == 3
    and set(ranking["outer_fold"]) == {1, 2, 3}
)

positive_primary = int(
    (primary_coefficients > 0).sum()
)

negative_primary = int(
    (primary_coefficients < 0).sum()
)

ranking_min = float(
    ranking["ranking_overlap_at_80"].min()
)

ranking_max = float(
    ranking["ranking_overlap_at_80"].max()
)

spearman_min = float(
    ranking["spearman_correlation"].min()
)

spearman_max = float(
    ranking["spearman_correlation"].max()
)

mean_score_change = float(
    primary["mean_absolute_score_difference"].mean()
)

oracle_gold = oracle.loc[
    oracle["estimator"].eq("E07"),
    "standardized_coefficient"
].to_numpy(dtype=float)

standalone_predicted = oracle.loc[
    oracle["estimator"].eq("E09"),
    "standardized_coefficient"
].to_numpy(dtype=float)

check(
    "Oracle and standalone coefficient coverage",
    len(oracle_gold) == 3
    and len(standalone_predicted) == 3
)

secondary_reversals = 0

for (_, _), part in secondary.groupby([
    "estimator", "defect_feature"
]):

    values = part["standardized_coefficient"].to_numpy()

    check(
        "Secondary coefficient fold coverage",
        len(values) == 3
    )

    secondary_reversals += int(
        (values > 0).any()
        and (values < 0).any()
    )

findings = [
    {
        "finding": "Primary defect coefficient",
        "evidence":
            f"{positive_primary} positive; "
            f"{negative_primary} negative folds",
        "interpretation":
            "Inconsistent conditional training coefficient",
        "evidence_scope": "DEVELOPMENT_FIT_DIAGNOSTIC"
    },
    {
        "finding": "Primary fitted score change",
        "evidence": f"{mean_score_change:.8f}",
        "interpretation":
            "Mean of fold-specific absolute score changes",
        "evidence_scope": "DEVELOPMENT_FIT_DIAGNOSTIC"
    },
    {
        "finding": "Primary Spearman correlation",
        "evidence":
            f"{spearman_min:.6f} to {spearman_max:.6f}",
        "interpretation":
            "High fitted ranking agreement",
        "evidence_scope": "DEVELOPMENT_FIT_DIAGNOSTIC"
    },
    {
        "finding": "Ranking overlap at 80 percent",
        "evidence":
            f"{ranking_min:.6f} to {ranking_max:.6f}",
        "interpretation":
            "Descriptive subset agreement only",
        "evidence_scope": "DEVELOPMENT_FIT_DIAGNOSTIC"
    },
    {
        "finding": "Secondary coefficient reversals",
        "evidence": str(secondary_reversals),
        "interpretation":
            "Fold-dependent learned defect relationships",
        "evidence_scope": "DEVELOPMENT_FIT_DIAGNOSTIC"
    },
    {
        "finding": "Oracle gold defect coefficient",
        "evidence":
            f"{int((oracle_gold < 0).sum())}/3 negative",
        "interpretation":
            "Conditional oracle training relationship",
        "evidence_scope": "ORACLE_DIAGNOSTIC_ONLY"
    },
    {
        "finding": "Standalone predicted defect coefficient",
        "evidence":
            f"{int((standalone_predicted > 0).sum())}/3 positive",
        "interpretation":
            "Unadjusted standalone training relationship",
        "evidence_scope": "DEVELOPMENT_FIT_DIAGNOSTIC"
    },
    {
        "finding": "Incremental predictive improvement",
        "evidence": "NOT EVALUATED",
        "interpretation": "H2 remains untested",
        "evidence_scope": "NO_CONFIRMATORY_EVIDENCE"
    }
]

save_csv(
    T / "09_phase6_scientific_findings.csv",
    findings
)


# ============================================================
# 6. SCIENTIFIC DECISIONS AND LIMITATIONS
# ============================================================

decisions = [
    {
        "id": "D01",
        "decision": "Preserve E03 versus E04",
        "status": "PRESERVED"
    },
    {
        "id": "D02",
        "decision": "Preserve average precision as primary metric",
        "status": "PRESERVED"
    },
    {
        "id": "D03",
        "decision": "Preserve practical AP improvement of 0.03",
        "status": "PRESERVED"
    },
    {
        "id": "D04",
        "decision": "Retain inconsistent development findings",
        "status": "PRESERVED"
    },
    {
        "id": "D05",
        "decision": "Prohibit in-sample performance claims",
        "status": "MANDATORY"
    },
    {
        "id": "D06",
        "decision": "Exclude oracle from operational selection",
        "status": "MANDATORY"
    },
    {
        "id": "D07",
        "decision": "Prohibit naive meta cross-validation",
        "status": "MANDATORY"
    },
    {
        "id": "D08",
        "decision": "Continue RQ3 development independently of H2",
        "status": "APPROVED" if APPROVED else "PENDING"
    },
    {
        "id": "D09",
        "decision":
            "Require separate action-specific risk estimators",
        "status": "MANDATORY"
    },
    {
        "id": "D10",
        "decision":
            "Keep reserved partitions blocked",
        "status": "MANDATORY"
    }
]

save_csv(
    T / "09_methodological_decision_register.csv",
    decisions
)

limitations = [
    {
        "id": "L01",
        "limitation":
            "Meta-estimator training scores are in-sample",
        "implication":
            "Cannot establish independent predictive performance"
    },
    {
        "id": "L02",
        "limitation":
            "Repeated outer development requirement slots",
        "implication":
            "Cannot pool slots as independent observations"
    },
    {
        "id": "L03",
        "limitation":
            "Potential dependence in naive meta cross-validation",
        "implication":
            "Independent development evaluation requires "
            "nested cross-fitting of the entire pipeline"
    },
    {
        "id": "L04",
        "limitation":
            "Inconsistent defect coefficient directions",
        "implication":
            "No stable causal or inferential interpretation"
    },
    {
        "id": "L05",
        "limitation":
            "High E03/E04 fitted score agreement",
        "implication":
            "Does not establish predictive equivalence"
    },
    {
        "id": "L06",
        "limitation":
            "OOF versus final-refit feature distribution shift",
        "implication":
            "Independent distribution assessment remains pending"
    },
    {
        "id": "L07",
        "limitation":
            "Oracle uses unavailable deployment information",
        "implication":
            "Cannot participate in operational model selection"
    },
    {
        "id": "L08",
        "limitation":
            "Independent probability calibration not evaluated",
        "implication":
            "Fitted scores cannot establish reliable calibration"
    },
    {
        "id": "L09",
        "limitation":
            "Application-level access guards",
        "implication":
            "Do not constitute filesystem-level isolation"
    },
    {
        "id": "L10",
        "limitation":
            "Final frozen numerical and inference reconciliation pending",
        "implication":
            "Required before confirmatory evaluation"
    }
]

save_csv(
    T / "09_research_limitations_register.csv",
    limitations
)


# ============================================================
# 7. FINAL TECHNICAL READINESS GATES
# ============================================================

gates = [
    (
        "G01",
        "Inherited artifact integrity",
        len(VERIFIED) > 0
    ),
    (
        "G02",
        "Frozen release integrity",
        len(release["artifacts"]) == 422
    ),
    (
        "G03",
        "Training dataset validation",
        p6["01"]["training_datasets_validated"]
    ),
    (
        "G04",
        "Synthetic estimator validation",
        p6["02"]["synthetic_validation_completed"]
    ),
    (
        "G05",
        "Traditional estimator training",
        p6["03"]["traditional_estimators_trained"]
    ),
    (
        "G06",
        "Primary matched estimator training",
        p6["04"]["primary_estimators_trained"]
        and p6["04"]["matched_scaling_validated"]
    ),
    (
        "G07",
        "Secondary estimator training",
        p6["05"]["secondary_estimators_trained"]
    ),
    (
        "G08",
        "Oracle and standalone estimator training",
        p6["06"]["oracle_standalone_estimators_trained"]
        and p6["06"]["oracle_isolation_validated"]
    ),
    (
        "G09",
        "Score diagnostics and reconciliation",
        p6["07"]["score_diagnostics_completed"]
        and p6["07"]["primary_score_reconciliation_passed"]
    ),
    (
        "G10",
        "Estimator integration and reproduction",
        p6["08"]["estimator_integration_completed"]
        and p6["08"]["model_reproduction_validated"]
        and p6["08"]["reserved_prediction_guards_validated"]
    )
]

gate_rows = []

for gate_id, description, passed in gates:

    check(f"{gate_id}: {description}", passed)

    gate_rows.append({
        "gate": gate_id,
        "description": description,
        "status": "PASS" if passed else "FAIL"
    })

save_csv(
    T / "09_phase6_readiness_gates.csv",
    gate_rows
)

check(
    "Outstanding methodological requirements preserved",
    len(requirements) == 8
    and requirements["status"].eq("PENDING").all()
)


# ============================================================
# 8. SCIENTIFIC CLOSURE CONTRACT
# ============================================================

closure = {
    "research_name": "DSHC",
    "phase": 6,
    "research_question": "RQ2",

    "primary_classifier": "B02",
    "primary_defect_predictor": "D02",
    "primary_error_target": "child_exact_set_error",
    "primary_comparison": ["E03", "E04"],
    "primary_metric": "average_precision",
    "practical_ap_improvement": 0.03,

    "primary_hypothesis": "H2",
    "primary_hypothesis_status": "UNTESTED",

    "primary_comparison_changed": False,
    "research_hypotheses_changed": False,
    "negative_findings_preserved": True,

    "registered_models": 30,
    "operational_models": 27,
    "oracle_models": 3,

    "oracle_operationally_eligible": False,
    "training_scores_evaluation_eligible": False,
    "training_scores_policy_selection_eligible": False,
    "naive_meta_cross_validation_allowed": False,

    "phase6_technical_implementation_completed": True,
    "researcher_explicit_closure_approval": APPROVED,
    "phase6_scientific_closure_approved": APPROVED,
    "phase7_development_implementation_authorized": APPROVED,

    "phase7_action_risk_models_required": True,
    "phase7_action_risk_training_automatically_authorized": False,

    "heldout_prediction_interface_pending": True,
    "oof_refit_distribution_assessment_pending": True,
    "independent_calibration_assessment_pending": True,
    "final_frozen_numerical_reconciliation_pending": True,
    "final_inference_integration_pending": True,
    "full_adjusted_bootstrap_benchmark_pending": True,

    "formal_hypothesis_testing_authorized": False,
    "reserved_calibration_access_authorized": False,
    "outer_test_execution_authorized": False,
    "full_transformer_budget_authorized": False,

    "independent_evaluation_performed": False,
    "empirical_hypotheses_tested": False,
    "frozen_artifacts_modified": False
}

save_json(
    C / "09_phase6_scientific_closure.json",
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
    T / "09_phase6_closure_validation_checks.csv",
    CHECKS
)


# ============================================================
# 10. FINAL REPORT AND MANIFEST
# ============================================================

approval_status = (
    "APPROVED" if APPROVED else "PENDING"
)

phase7_status = (
    "AUTHORIZED" if APPROVED else "BLOCKED"
)

report = f"""
========================================================================
09 | FINAL PHASE 6 SCIENTIFIC CLOSURE SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Phase 6 planned scripts      : 10/10
Technical readiness gates    : 10/10
Registered models            : 30
Operational models           : 27
Oracle models                : 3
Reproduced diagnostic scores : 25730
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

SCIENTIFIC FINDINGS
Primary positive coefficients: {positive_primary}/3
Primary negative coefficients: {negative_primary}/3
Secondary sign reversals     : {secondary_reversals}
80% ranking overlap          : {ranking_min * 100:.2f}% - {ranking_max * 100:.2f}%
Independent improvement      : NOT ESTABLISHED

RESEARCH STATUS
Phase 6 implementation       : COMPLETED
Primary comparison            : E03 VS E04 PRESERVED
Primary hypothesis H2         : UNTESTED
Negative findings             : PRESERVED
Oracle isolation              : PRESERVED
Phase 6 scientific closure    : {approval_status}
Phase 7 implementation        : {phase7_status}
Final inference integration   : PENDING
Formal hypothesis testing     : BLOCKED
Reserved calibration access   : BLOCKED
Outer test access              : BLOCKED
Frozen artifacts modified     : NO
"""

report_path = (
    OUT / "reports/09_phase6_scientific_closure_report.txt"
)

report_path.write_text(report)
SAVED.append(report_path)

manifest = {
    **closure,

    "script": "09",
    "created_at": datetime.now(timezone.utc).isoformat(),

    "phase4_scripts_verified": len(p4),
    "phase5_scripts_verified": len(p5),
    "phase6_planned_scripts_completed": 10,

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,

    "development_oof_slots": 2573,
    "reproduced_diagnostic_scores": 25730,

    "primary_positive_coefficient_folds": positive_primary,
    "primary_negative_coefficient_folds": negative_primary,
    "secondary_coefficient_sign_reversals": secondary_reversals,

    "minimum_primary_ranking_overlap_at_80": ranking_min,
    "maximum_primary_ranking_overlap_at_80": ranking_max,

    "technical_readiness_gates": 10,
    "remaining_methodological_requirements": len(requirements),

    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,

    "exported_artifacts": [
        {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]
}

save_json(
    V / "09_phase6_scientific_closure_manifest.json",
    manifest
)

print(report)
