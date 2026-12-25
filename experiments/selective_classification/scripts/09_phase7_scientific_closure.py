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
ERROR = ROOT / "experiments/error_prediction"
WORK = ROOT / "experiments/selective_classification"

OUT = WORK / "outputs"
V = OUT / "validated"
T = OUT / "tables"
F = OUT / "figures"
C = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

CHECKS, SAVED, VERIFIED = [], [], {}

parser = argparse.ArgumentParser()

parser.add_argument(
    "--approve-closure",
    action="store_true"
)

args = parser.parse_args()
APPROVED = args.approve_closure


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

    pd.DataFrame(data).to_csv(
        path, index=False
    )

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

    values = (
        series.astype(str)
        .str.strip()
        .str.lower()
    )

    if not values.isin(["true", "false"]).all():

        raise ValueError("Invalid Boolean field")

    return values.eq("true")


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 7 | SELECTIVE HIERARCHICAL CLASSIFICATION")
print("09 | FINAL READINESS AND SCIENTIFIC CLOSURE")
print("=" * 72)


# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

collections = {}

for phase, directory in [
    ("phase4", BASE / "outputs/validated"),
    ("phase5", ASSOC / "outputs/validated"),
    ("phase6", ERROR / "outputs/validated"),
    ("phase7", V)
]:

    manifests = {}

    for path in sorted(
        directory.glob("*manifest.json")
    ):

        if phase == "phase7" and path.name.startswith("09_"):
            continue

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

            check(
                f"Artifact integrity: {relative}",
                sha256(ROOT / relative) == expected
            )

            if relative in VERIFIED:

                check(
                    f"Consistent checksum: {relative}",
                    VERIFIED[relative] == expected
                )

            VERIFIED[relative] = expected

    collections[phase] = manifests


p4 = collections["phase4"]
p5 = collections["phase5"]
p6 = collections["phase6"]
p7 = collections["phase7"]

required_p4 = {
    f"{i:02d}" for i in range(14)
} | {
    "08A", "08B", "08C", "08D", "13A"
}

required_p7 = {
    f"{i:02d}" for i in range(9)
} | {"04A"}

check(
    "Phase 4 implementation complete",
    required_p4 <= set(p4)
)

check(
    "Phase 5 implementation complete",
    {f"{i:02d}" for i in range(10)} <= set(p5)
)

check(
    "Phase 6 implementation complete",
    {f"{i:02d}" for i in range(10)} <= set(p6)
)

check(
    "Phase 7 preceding scripts complete",
    required_p7 <= set(p7)
)


# ============================================================
# 2. FROZEN RELEASE VERIFICATION
# ============================================================

release_path = FREEZE / "DSHC_v1_release_manifest.json"

release = read_json(release_path)

release_hash = sha256(release_path)

check(
    "Frozen release unchanged",
    release_hash == p7["00"][
        "frozen_release_manifest_sha256"
    ]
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

    check(
        f"Frozen artifact integrity: {relative}",
        sha256(FREEZE / relative) == expected
    )


def frozen_file(filename):

    matches = [
        relative
        for relative in inventory
        if Path(relative).name == filename
    ]

    check(
        f"Unique frozen protocol: {filename}",
        len(matches) == 1
    )

    return FREEZE / matches[0]


# ============================================================
# 3. SCIENTIFIC AUTHORIZATION
# ============================================================

check(
    "Previous scientific closures approved",
    p4["13A"]["phase4_scientific_closure_approved"]
    and p5["09"]["phase5_scientific_closure_approved"]
    and p6["09"]["phase6_scientific_closure_approved"]
)

check(
    "Phase 7 development authorized",
    p6["09"]["phase7_development_implementation_authorized"]
)

auth = read_json(
    verified_file(
        C / "04A_development_action_risk_authorization.json"
    )
)

check(
    "Action-risk training explicitly approved",
    auth["researcher_explicit_training_approval"]
    and auth["development_action_risk_training_authorized"]
)

check(
    "Primary configuration preserved",
    auth["primary_classifier"] == "B02"
    and auth["primary_defect_predictor"] == "D02"
    and auth["primary_comparison"] == ["S04", "S05"]
    and auth["primary_coverage_target"] == 0.8
)

check(
    "Reserved partitions remain blocked",
    not auth["outer_test_execution_authorized"]
    and not auth["reserved_calibration_access_authorized"]
)

check(
    "Formal inference remains blocked",
    not auth["formal_hypothesis_testing_authorized"]
)

check(
    "Invalid evaluation practices prohibited",
    not auth["in_sample_performance_claims_allowed"]
    and not auth["in_sample_policy_selection_allowed"]
    and not auth["naive_meta_cross_validation_allowed"]
)

check(
    "No empirical hypotheses tested",
    all(
        not manifest["empirical_hypotheses_tested"]
        for manifest in p7.values()
    )
)

check(
    "No frozen artifacts modified",
    all(
        not manifest["frozen_artifacts_modified"]
        for manifest in p7.values()
    )
)

check(
    "H1 remains untested",
    p5["09"]["primary_hypothesis_status"] == "UNTESTED"
)

check(
    "H2 remains untested",
    p6["09"]["primary_hypothesis_status"] == "UNTESTED"
)


# ============================================================
# 4. EXACT FROZEN PROTOCOL RECONCILIATION
# ============================================================

spec = read_json(
    frozen_file(
        "11C_final_experimental_specification.json"
    )
)

amendment = read_json(
    frozen_file(
        "11A_integration_protocol_amendments.json"
    )
)

risk_config = spec["action_risk_configuration"]

check(
    "Frozen Ridge configuration preserved",
    risk_config == auth["frozen_action_risk_configuration"]
)

check(
    "Frozen action-risk algorithm",
    risk_config["estimator"] == "Ridge regression"
    and risk_config["regularization_alpha"] == 1.0
    and risk_config["fit_intercept"]
    and risk_config["feature_scaling"] == "StandardScaler"
    and risk_config["prediction_clipping"]
    and risk_config["prediction_range"] == [0.0, 1.0]
)

check(
    "Frozen support thresholds preserved",
    risk_config["minimum_eligible_training_records"] == 50
    and risk_config["minimum_eligible_training_components"] == 10
)

check(
    "No tuning or primary recalibration",
    not risk_config["hyperparameter_tuning"]
    and not risk_config["primary_action_score_recalibration"]
)

check(
    "Frozen amended primary comparison preserved",
    amendment["primary_comparison"] == ["S04", "S05"]
    and amendment["primary_coverage_unchanged"] == 0.8
)

check(
    "Frozen infeasible coverage rule preserved",
    amendment["infeasible_coverage_policy"]
    == "Return undefined risk and report infeasibility"
)

check(
    "Candidate and loss reconciliation completed",
    p7["04A"]["frozen_candidate_utility_reconciled"]
    and p7["04A"]["frozen_loss_utility_reconciled"]
    and p7["04A"]["protocol_reconciliation_completed"]
)

policy = read_json(
    verified_file(
        C / "07_selective_policy_contract.json"
    )
)

check(
    "Primary policy model mapping",
    policy["policy_models"] == {
        "S04": {
            "FINE": "AR01",
            "PARENT": "AR02"
        },
        "S05": {
            "FINE": "AR03",
            "PARENT": "AR04"
        }
    }
)

check(
    "Primary coverage rule preserved",
    policy["primary_coverage_target"] == 0.8
    and policy["registered_coverage_budgets"]
        == [0.6, 0.7, 0.8, 0.9, 1.0]
)

check(
    "Deterministic decision rules preserved",
    policy["equal_risk_tie_break"] == "FINE"
    and policy["ranking_tie_break"]
        == "Ascending requirement ID"
)


# ============================================================
# 5. LOAD VERIFIED SCIENTIFIC EVIDENCE
# ============================================================

paths = {
    "coverage":
        T / "02_fold_coverage_feasibility.csv",

    "budgets":
        T / "02_coverage_budget_feasibility.csv",

    "support":
        T / "04A_action_training_support.csv",

    "loss":
        T / "03_action_loss_profiles.csv",

    "matched_loss":
        T / "03_matched_action_loss_diagnostics.csv",

    "matched_risk":
        T / "06_matched_action_risk_diagnostics.csv",

    "registry":
        T / "08_integrated_action_risk_registry.csv",

    "reproduction":
        T / "08_action_risk_reproduction.csv",

    "ranking":
        T / "08_matched_action_risk_rankings.csv",

    "concentration":
        T / "08_action_risk_score_concentration.csv",

    "defect_stability":
        T / "08_predicted_defect_coefficient_stability.csv",

    "requirements":
        T / "08_remaining_methodological_requirements.csv"
}

tables = {}

for name, path in paths.items():

    tables[name] = read_csv(
        verified_file(path)
    )

coverage = tables["coverage"]
budgets = tables["budgets"]
support = tables["support"]
loss = tables["loss"]
matched_loss = tables["matched_loss"]
matched_risk = tables["matched_risk"]
registry = tables["registry"]
reproduction = tables["reproduction"]
ranking = tables["ranking"]
concentration = tables["concentration"]
defect_stability = tables["defect_stability"]
requirements = tables["requirements"]


# ============================================================
# 6. COVERAGE FEASIBILITY FINDINGS
# ============================================================

check(
    "Three development fold profiles",
    len(coverage) == 3
    and set(coverage["outer_fold"]) == {1, 2, 3}
    and coverage["records"].sum() == 2573
)

total = int(coverage["records"].sum())

fine_count = int(
    coverage["fine_eligible_records"].sum()
)

parent_count = int(
    coverage["parent_eligible_records"].sum()
)

parent_only_count = int(
    coverage["parent_only_records"].sum()
)

review_count = int(
    coverage["review_only_records"].sum()
)

check(
    "Development action partition preserved",
    fine_count == 552
    and parent_count == 976
    and parent_only_count == 424
    and review_count == 1597
    and fine_count + parent_only_count + review_count == total
)

maximum_fine = fine_count / total

maximum_automated = parent_count / total

common_fine = float(
    coverage["maximum_fine_coverage"].min()
)

common_automated = float(
    coverage["maximum_automated_coverage"].min()
)

primary_feasible_folds = int(
    boolean_column(
        coverage["primary_coverage_feasible"]
    ).sum()
)

shortfall = int(
    coverage["primary_coverage_shortfall_records"].sum()
)

check(
    "Primary development coverage infeasible",
    primary_feasible_folds == 0
    and shortfall == 1084
)

check(
    "All thirty registered budget assessments retained",
    len(budgets) == 30
)

check(
    "All registered development budget assessments infeasible",
    not boolean_column(budgets["feasible"]).any()
)

check(
    "Six action-specific support checks passed",
    len(support) == 6
    and boolean_column(support["support_pass"]).all()
)


# ============================================================
# 7. ACTION-LOSS FINDINGS
# ============================================================

check(
    "Six action-loss population profiles",
    len(loss) == 6
    and loss["eligible_records"].sum() == 1528
)

check(
    "Three matched action-loss profiles",
    len(matched_loss) == 3
    and matched_loss["both_eligible_records"].sum() == 552
)

fine_better = int(
    matched_loss["fine_better_records"].sum()
)

parent_better = int(
    matched_loss["parent_better_records"].sum()
)

equal_loss = int(
    matched_loss["equal_loss_records"].sum()
)

check(
    "Matched hindsight preferences reconciled",
    fine_better == 400
    and parent_better == 48
    and equal_loss == 104
    and fine_better + parent_better + equal_loss == 552
)

check(
    "Candidate corrections preserved",
    p7["04A"]["fine_representation_corrections"] == 424
    and p7["04A"]["eligible_candidate_changes"] == 0
    and p7["04A"]["eligibility_changes"] == 0
    and p7["04A"]["loss_supervision_changes"] == 0
)


# ============================================================
# 8. MODEL REPRODUCTION AND RANKING FINDINGS
# ============================================================

check(
    "Twelve unique registered models",
    len(registry) == 12
    and not registry.duplicated(
        ["outer_fold", "model"]
    ).any()
    and set(registry["model"])
        == {"AR01", "AR02", "AR03", "AR04"}
    and registry.groupby("model").size().eq(3).all()
)

check(
    "All models reproduced",
    len(reproduction) == 12
    and boolean_column(
        reproduction["reproduction_passed"]
    ).all()
    and reproduction["eligible_records"].sum() == 3056
)

maximum_raw_difference = float(
    reproduction["maximum_raw_difference"].max()
)

maximum_clipped_difference = float(
    reproduction["maximum_clipped_difference"].max()
)

check(
    "Reproduction tolerance satisfied",
    maximum_raw_difference <= 1e-10
    and maximum_clipped_difference <= 1e-10
)

check(
    "Diagnostic policy selection prohibited",
    not boolean_column(
        registry["policy_selection_eligible"]
    ).any()
)

check(
    "Independent prediction remains blocked",
    not boolean_column(
        registry["independent_prediction_authorized"]
    ).any()
)

check(
    "Refitting remains blocked",
    not boolean_column(
        registry["refitting_authorized"]
    ).any()
)

check(
    "Matched ranking population",
    len(ranking) == 18
)

rank80 = ranking.loc[
    ranking["eligible_population_fraction"].eq(0.8)
]

check(
    "Six eligible-subset ranking comparisons",
    len(rank80) == 6
    and rank80["ranking_overlap"].between(0, 1).all()
)

ranking_min = float(
    rank80["ranking_overlap"].min()
)

ranking_max = float(
    rank80["ranking_overlap"].max()
)

spearman_min = float(
    rank80["spearman_correlation"].min()
)

spearman_max = float(
    rank80["spearman_correlation"].max()
)

check(
    "Ranking diagnostics are not coverage evaluation",
    not boolean_column(
        ranking["coverage_evaluation_performed"]
    ).any()
)

check(
    "Six matched action-risk comparisons",
    len(matched_risk) == 6
)

small_changes = int(
    matched_risk[
        "mean_absolute_risk_difference"
    ].lt(0.015).sum()
)

max_mean_change = float(
    matched_risk[
        "mean_absolute_risk_difference"
    ].max()
)

check(
    "Predicted defect stability profiles",
    len(defect_stability) == 2
    and set(defect_stability["model"])
        == {"AR03", "AR04"}
)

fine_stability = defect_stability.loc[
    defect_stability["model"].eq("AR03")
].iloc[0]

parent_stability = defect_stability.loc[
    defect_stability["model"].eq("AR04")
].iloc[0]

check(
    "FINE defect coefficient directions",
    fine_stability["positive_folds"] == 2
    and fine_stability["negative_folds"] == 1
)

check(
    "PARENT defect coefficient directions",
    parent_stability["positive_folds"] == 0
    and parent_stability["negative_folds"] == 3
)


# ============================================================
# 9. NUMERICAL CLIPPING FINDINGS
# ============================================================

clipping = concentration.groupby(
    "model", as_index=False
).agg({
    "eligible_records": "sum",
    "clipped_low_records": "sum",
    "clipped_high_records": "sum"
})

clipping["clipped_records"] = (
    clipping["clipped_low_records"]
    + clipping["clipped_high_records"]
)

clipping["clipping_fraction"] = (
    clipping["clipped_records"]
    / clipping["eligible_records"]
)

check(
    "Four model-level clipping profiles",
    len(clipping) == 4
    and clipping["eligible_records"].sum() == 3056
)

clip_map = dict(zip(
    clipping["model"],
    clipping["clipping_fraction"]
))

save_csv(
    T / "09_final_action_risk_clipping_profiles.csv",
    clipping
)


# ============================================================
# 10. CONSOLIDATED SCIENTIFIC FINDINGS
# ============================================================

findings = [
    {
        "id": "F01",
        "finding": "Maximum automated development coverage",
        "result": f"{maximum_automated:.8f}",
        "scope": "DEVELOPMENT_OOF",
        "interpretation":
            "Candidate availability limits automated coverage"
    },
    {
        "id": "F02",
        "finding": "Primary 80 percent coverage",
        "result": f"{primary_feasible_folds}/3 feasible folds",
        "scope": "DEVELOPMENT_OOF",
        "interpretation":
            "Primary development coverage is infeasible"
    },
    {
        "id": "F03",
        "finding": "Common automated coverage ceiling",
        "result": f"{common_automated:.8f}",
        "scope": "DEVELOPMENT_OOF",
        "interpretation":
            "Diagnostic ceiling, not a replacement primary target"
    },
    {
        "id": "F04",
        "finding": "FINE lower realized loss",
        "result": f"{fine_better}/552",
        "scope": "MATCHED_DEVELOPMENT_HINDSIGHT",
        "interpretation":
            "FINE is preferable for most matched slots"
    },
    {
        "id": "F05",
        "finding": "PARENT lower realized loss",
        "result": f"{parent_better}/552",
        "scope": "MATCHED_DEVELOPMENT_HINDSIGHT",
        "interpretation":
            "Parent backoff can reduce loss for some slots"
    },
    {
        "id": "F06",
        "finding": "FINE defect coefficient stability",
        "result": "2 positive folds; 1 negative fold",
        "scope": "IN_SAMPLE_FIT_DIAGNOSTIC",
        "interpretation":
            "Fold-dependent fitted coefficient directions"
    },
    {
        "id": "F07",
        "finding": "PARENT defect coefficient stability",
        "result": "3 negative folds",
        "scope": "IN_SAMPLE_FIT_DIAGNOSTIC",
        "interpretation":
            "Consistent fitted coefficient direction"
    },
    {
        "id": "F08",
        "finding": "Matched ranking overlap",
        "result":
            f"{ranking_min:.8f} to {ranking_max:.8f}",
        "scope": "IN_SAMPLE_ELIGIBLE_SUBSET_DIAGNOSTIC",
        "interpretation":
            "High agreement at 80 percent of eligible action rows"
    },
    {
        "id": "F09",
        "finding": "Small matched fitted risk changes",
        "result": f"{small_changes}/6 below 0.015",
        "scope": "IN_SAMPLE_FIT_DIAGNOSTIC",
        "interpretation":
            "Descriptive fitted-score similarity"
    },
    {
        "id": "F10",
        "finding": "Independent selective improvement",
        "result": "NOT ESTABLISHED",
        "scope": "NO_CONFIRMATORY_EVIDENCE",
        "interpretation":
            "H3 remains untested"
    }
]

save_csv(
    T / "09_phase7_scientific_findings.csv",
    findings
)


# ============================================================
# 11. METHODOLOGICAL DECISION REGISTER
# ============================================================

decisions = [
    (
        "D01",
        "Preserve B02 and D02 as primary configurations",
        "PRESERVED"
    ),
    (
        "D02",
        "Preserve S04 versus S05",
        "PRESERVED"
    ),
    (
        "D03",
        "Preserve 80 percent primary coverage",
        "PRESERVED"
    ),
    (
        "D04",
        "Report infeasible coverage instead of forcing predictions",
        "MANDATORY"
    ),
    (
        "D05",
        "Preserve negative and inconsistent development findings",
        "MANDATORY"
    ),
    (
        "D06",
        "Prohibit evaluation with fitted meta-estimator scores",
        "MANDATORY"
    ),
    (
        "D07",
        "Use identical action availability for matched policies",
        "MANDATORY"
    ),
    (
        "D08",
        "Retain frozen hierarchical loss and sensitivity costs",
        "PRESERVED"
    ),
    (
        "D09",
        "Do not replace the primary baseline using pilot results",
        "MANDATORY"
    ),
    (
        "D10",
        "Plan controlled stronger-classifier robustness experiments",
        "APPROVED_FOR_PLANNING" if APPROVED else "PENDING"
    ),
    (
        "D11",
        "Keep calibration and outer test access blocked",
        "MANDATORY"
    ),
    (
        "D12",
        "Require independent evaluation before hypothesis conclusions",
        "MANDATORY"
    )
]

save_csv(
    T / "09_methodological_decision_register.csv",
    [
        {
            "id": identifier,
            "decision": decision,
            "status": status
        }
        for identifier, decision, status in decisions
    ]
)


# ============================================================
# 12. RESEARCH LIMITATIONS
# ============================================================

limitations = [
    (
        "L01",
        "Low primary candidate availability",
        "80 percent development coverage is infeasible"
    ),
    (
        "L02",
        "Repeated outer development slots",
        "Cannot treat slots as independent observations"
    ),
    (
        "L03",
        "Fitted meta-estimator scores are in-sample",
        "Independent effectiveness remains unknown"
    ),
    (
        "L04",
        "High matched fitted ranking agreement",
        "Does not establish equivalent independent performance"
    ),
    (
        "L05",
        "Inconsistent FINE defect coefficients",
        "No stable inferential or causal conclusion"
    ),
    (
        "L06",
        "Frequent FINE score clipping",
        "Independent risk calibration requires assessment"
    ),
    (
        "L07",
        "Custom hierarchical decision loss",
        "Formal metric properties have not been established"
    ),
    (
        "L08",
        "Protocol-defined minimum support thresholds",
        "Thresholds have not been empirically validated"
    ),
    (
        "L09",
        "OOF versus final-refit feature distributions",
        "Potential distribution differences remain unassessed"
    ),
    (
        "L10",
        "Secondary policy implementation incomplete",
        "S00-S03 and fine-only ablation remain pending"
    ),
    (
        "L11",
        "Frozen inference reconciliation incomplete",
        "Confirmatory evaluation cannot begin"
    ),
    (
        "L12",
        "Application-level prediction safeguards",
        "Not equivalent to filesystem isolation"
    ),
    (
        "L13",
        "Single primary dataset and conditional population",
        "External generalization remains limited"
    )
]

save_csv(
    T / "09_research_limitations_register.csv",
    [
        {
            "id": identifier,
            "limitation": limitation,
            "implication": implication
        }
        for identifier, limitation, implication in limitations
    ]
)


# ============================================================
# 13. TECHNICAL READINESS GATES
# ============================================================

gates = [
    (
        "G01",
        "Workspace initialization",
        p7["00"]["phase7_workspace_initialized"]
    ),
    (
        "G02",
        "Hierarchical candidate construction",
        p7["01"]["candidate_construction_completed"]
    ),
    (
        "G03",
        "Coverage feasibility assessment",
        p7["02"]["coverage_feasibility_assessed"]
    ),
    (
        "G04",
        "Frozen hierarchical loss supervision",
        p7["03"]["action_loss_supervision_constructed"]
        and p7["03"][
            "frozen_loss_utility_reconciliation_completed"
        ]
    ),
    (
        "G05",
        "Synthetic action-risk implementation",
        p7["04"]["synthetic_validation_completed"]
    ),
    (
        "G06",
        "Frozen action-risk and candidate reconciliation",
        p7["04A"]["protocol_reconciliation_completed"]
        and p7["04A"][
            "development_action_risk_training_authorized"
        ]
    ),
    (
        "G07",
        "Conventional action-risk training",
        p7["05"][
            "conventional_action_risk_training_completed"
        ]
    ),
    (
        "G08",
        "Defect-informed action-risk training",
        p7["06"][
            "defect_informed_action_risk_training_completed"
        ]
        and p7["06"][
            "matched_action_availability_validated"
        ]
    ),
    (
        "G09",
        "Primary selective policy synthetic validation",
        p7["07"]["synthetic_policy_validation_completed"]
        and p7["07"][
            "infeasible_coverage_handling_validated"
        ]
    ),
    (
        "G10",
        "Action-risk integration and reproduction",
        p7["08"]["action_risk_integration_completed"]
        and p7["08"]["model_reproduction_validated"]
    )
]

gate_rows = []

for identifier, description, passed in gates:

    check(
        f"{identifier}: {description}",
        passed
    )

    gate_rows.append({
        "gate": identifier,
        "description": description,
        "status": "PASS" if passed else "FAIL"
    })

save_csv(
    T / "09_phase7_readiness_gates.csv",
    gate_rows
)

check(
    "Outstanding methodological requirements retained",
    len(requirements) == 14
    and requirements["status"].eq("PENDING").all()
)


# ============================================================
# 14. FIGURE INVENTORY
# ============================================================

figure_rows = []

for relative, digest in sorted(VERIFIED.items()):

    path = ROOT / relative

    if path.parent != F or path.suffix != ".png":
        continue

    figure_rows.append({
        "figure": path.name,
        "relative_path": str(
            path.relative_to(WORK)
        ),
        "sha256": digest
    })

check(
    "Eighteen registered Phase 7 figures",
    len(figure_rows) == 18
)

save_csv(
    T / "09_phase7_figure_inventory.csv",
    figure_rows
)


# ============================================================
# 15. SCIENTIFIC CLOSURE CONTRACT
# ============================================================

closure = {
    "research_name": "DSHC",
    "phase": 7,
    "research_question": "RQ3",

    "primary_classifier": "B02",
    "primary_defect_predictor": "D02",
    "primary_comparison": ["S04", "S05"],

    "primary_coverage_target": 0.8,
    "primary_practical_risk_reduction": 0.02,

    "primary_hypothesis": "H3",
    "primary_hypothesis_status": "UNTESTED",

    "H1_status": "UNTESTED",
    "H2_status": "UNTESTED",
    "H3_status": "UNTESTED",

    "primary_comparison_changed": False,
    "primary_coverage_target_changed": False,
    "research_hypotheses_changed": False,

    "development_slots": 2573,
    "fine_eligible_slots": fine_count,
    "automated_eligible_slots": parent_count,
    "review_only_slots": review_count,

    "maximum_development_fine_coverage": maximum_fine,

    "maximum_development_automated_coverage":
        maximum_automated,

    "common_development_fine_coverage_ceiling":
        common_fine,

    "common_development_automated_coverage_ceiling":
        common_automated,

    "primary_coverage_feasible_development_folds":
        primary_feasible_folds,

    "primary_coverage_shortfall_slots": shortfall,

    "independent_coverage_feasibility_unknown": True,

    "negative_findings_preserved": True,

    "registered_action_risk_models": 12,
    "reproduced_action_risk_models": 12,

    "primary_selective_policy_implementation_completed":
        True,

    "synthetic_policy_validation_completed": True,

    "phase7_technical_implementation_completed": True,

    "researcher_explicit_closure_approval": APPROVED,
    "phase7_scientific_closure_approved": APPROVED,

    "phase8_development_planning_authorized": APPROVED,
    "phase8_protocol_verification_authorized": APPROVED,

    "phase8_empirical_robustness_training_authorized":
        False,

    "phase8_joint_model_training_authorized": False,

    "stronger_classifier_protocol_approval_required":
        True,

    "primary_baseline_replacement_authorized": False,

    "secondary_policy_integration_pending": True,
    "common_range_aurc_implementation_pending": True,
    "fine_only_ablation_pending": True,
    "calibration_threshold_implementation_pending": True,
    "bootstrap_occurrence_handling_pending": True,

    "independent_prediction_interface_pending": True,
    "oof_refit_distribution_assessment_pending": True,
    "final_frozen_inference_reconciliation_pending": True,
    "full_adjusted_bootstrap_benchmark_pending": True,

    "minimum_support_thresholds_empirically_validated":
        False,

    "diagnostic_scores_policy_selection_eligible": False,

    "diagnostic_scores_independent_evaluation_eligible":
        False,

    "additional_model_training_performed": False,
    "empirical_policy_selection_performed": False,
    "independent_evaluation_performed": False,

    "formal_hypothesis_testing_authorized": False,
    "reserved_calibration_access_authorized": False,
    "outer_test_execution_authorized": False,
    "full_transformer_budget_authorized": False,

    "empirical_hypotheses_tested": False,
    "frozen_artifacts_modified": False
}

save_json(
    C / "09_phase7_scientific_closure.json",
    closure
)


# ============================================================
# 16. ARTIFACT PRESERVATION
# ============================================================

for relative, expected in VERIFIED.items():

    if sha256(ROOT / relative) != expected:

        raise RuntimeError(
            f"Inherited artifact modified: {relative}"
        )

for relative, expected in inventory.items():

    if sha256(FREEZE / relative) != expected:

        raise RuntimeError(
            f"Frozen artifact modified: {relative}"
        )

check(
    "Frozen release manifest preserved",
    sha256(release_path) == release_hash
)

check(
    "Inherited artifacts preserved",
    True
)

save_csv(
    T / "09_phase7_closure_validation_checks.csv",
    CHECKS
)


# ============================================================
# 17. FINAL REPORT AND MANIFEST
# ============================================================

approval_status = (
    "APPROVED" if APPROVED else "PENDING"
)

phase8_status = (
    "AUTHORIZED FOR PLANNING"
    if APPROVED else "BLOCKED"
)

report = f"""
========================================================================
09 | FINAL PHASE 7 SCIENTIFIC CLOSURE SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Planned scripts completed    : 10/10
Corrective scripts completed : 1/1
Technical readiness gates    : {len(gates)}/10
Registered action-risk models: 12
Reproduced action-risk models: 12
Eligible reproduced scores   : 3056
Registered figures           : {len(figure_rows)}
Methodological requirements  : {len(requirements)}
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

SCIENTIFIC FINDINGS
Maximum FINE coverage        : {maximum_fine * 100:.2f}%
Maximum automated coverage   : {maximum_automated * 100:.2f}%
Common automated ceiling     : {common_automated * 100:.2f}%
80% feasible development folds: {primary_feasible_folds}/3
Primary coverage shortfall   : {shortfall}
FINE lower loss              : {fine_better}/552
PARENT lower loss            : {parent_better}/552
Equal action loss            : {equal_loss}/552
Matched ranking overlap      : {ranking_min * 100:.2f}% - {ranking_max * 100:.2f}%
AR01 clipping                : {clip_map["AR01"] * 100:.2f}%
AR02 clipping                : {clip_map["AR02"] * 100:.2f}%
AR03 clipping                : {clip_map["AR03"] * 100:.2f}%
AR04 clipping                : {clip_map["AR04"] * 100:.2f}%
Independent improvement      : NOT ESTABLISHED

RESEARCH STATUS
Phase 7 primary implementation: COMPLETED
Primary comparison            : S04 VS S05 PRESERVED
Primary coverage target       : 80% PRESERVED
Primary hypotheses H1/H2/H3    : UNTESTED
Negative findings             : PRESERVED
Phase 7 scientific closure    : {approval_status}
Phase 8 development planning  : {phase8_status}
Phase 8 empirical training     : BLOCKED
Secondary policy integration  : PENDING
Final inference reconciliation: PENDING
Formal hypothesis testing      : BLOCKED
Reserved calibration access   : BLOCKED
Outer test access              : BLOCKED
Frozen artifacts modified      : NO
"""

report_path = (
    OUT / "reports/09_phase7_scientific_closure_report.txt"
)

report_path.write_text(report)
SAVED.append(report_path)

manifest = {
    **closure,

    "script": "09",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "phase4_scripts_verified": len(p4),
    "phase5_scripts_verified": len(p5),
    "phase6_scripts_verified": len(p6),

    "phase7_planned_scripts_completed": 10,
    "phase7_corrective_scripts_completed": 1,

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,

    "frozen_release_manifest_sha256": release_hash,

    "technical_readiness_gates": len(gates),

    "eligible_reproduced_scores": 3056,

    "maximum_raw_reproduction_difference":
        maximum_raw_difference,

    "maximum_clipped_reproduction_difference":
        maximum_clipped_difference,

    "fine_better_matched_slots": fine_better,
    "parent_better_matched_slots": parent_better,
    "equal_loss_matched_slots": equal_loss,

    "minimum_matched_ranking_overlap_at_80_eligible":
        ranking_min,

    "maximum_matched_ranking_overlap_at_80_eligible":
        ranking_max,

    "minimum_matched_spearman": spearman_min,
    "maximum_matched_spearman": spearman_max,

    "maximum_mean_absolute_fitted_risk_change":
        max_mean_change,

    "registered_figures": len(figure_rows),

    "remaining_methodological_requirements":
        len(requirements),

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
    V / "09_phase7_scientific_closure_manifest.json",
    manifest
)

print(report)
