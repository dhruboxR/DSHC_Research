from pathlib import Path
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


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

FOLDS = {1: 860, 2: 934, 3: 779}

META = [
    "outer_fold",
    "crossfit_fold",
    "requirementID",
    "projectID",
    "leakage_group"
]

COVERAGE_BUDGETS = [
    Fraction("0.6"),
    Fraction("0.7"),
    Fraction("0.8"),
    Fraction("0.9"),
    Fraction("1.0")
]

PRIMARY_COVERAGE = Fraction("0.8")

CHECKS, SAVED, VERIFIED = [], [], {}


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
        json.dumps(data, indent=2, allow_nan=False)
    )

    SAVED.append(path)


def save_figure(filename):
    path = F / filename

    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    SAVED.append(path)


def verify_source(path):
    relative = str(path.relative_to(ROOT))

    check(
        f"Source: {relative}",
        relative in VERIFIED
        and sha256(path) == VERIFIED[relative]
    )


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 7 | SELECTIVE HIERARCHICAL CLASSIFICATION")
print("02 | ACTION ELIGIBILITY AND COVERAGE FEASIBILITY")
print("=" * 72)


# ============================================================
# 1. INHERITED ARTIFACT INTEGRITY
# ============================================================

for directory in [
    BASE / "outputs/validated",
    ASSOC / "outputs/validated",
    ERROR / "outputs/validated",
    V
]:

    for path in sorted(directory.glob("*manifest.json")):

        if directory == V and path.name.startswith("02_"):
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

            assert sha256(ROOT / relative) == expected, relative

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

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check(
    "Frozen artifact count",
    len(release["artifacts"]) == 422
)


# ============================================================
# 2. AUTHORIZATION AND PROTOCOL
# ============================================================

auth_path = C / "00_phase7_authorization.json"

verify_source(auth_path)

auth = read_json(auth_path)

check(
    "Development feasibility analysis authorized",
    auth["development_implementation_allowed"]
    and auth["coverage_feasibility_assessment_required"]
)

check(
    "Reserved evaluation blocked",
    not auth["outer_test_access_allowed"]
    and not auth["reserved_calibration_access_allowed"]
    and not auth["formal_hypothesis_testing_allowed"]
)

check(
    "Action-risk fitting remains blocked",
    not auth["action_risk_model_fitting_allowed"]
)

check(
    "Primary coverage target preserved",
    auth["primary_coverage_target"] == float(PRIMARY_COVERAGE)
    and auth["primary_comparison"] == ["S04", "S05"]
)

previous = read_json(
    V / "01_candidate_construction_manifest.json"
)

check(
    "Candidate construction completed",
    previous["candidate_construction_completed"]
    and previous["shared_candidate_population_validated"]
)

check(
    "Gold annotations excluded from candidates",
    not previous["gold_operational_inputs_used"]
)

snapshot_path = (
    V / "00_frozen_selective_protocol_snapshot.json"
)

verify_source(snapshot_path)

protocols = read_json(snapshot_path)

for name in [
    "08_selective_prediction_policy.json",
    "08_selective_comparison_policy.json",
    "11A_integration_protocol_amendments.json",
    "11C_final_experimental_specification.json"
]:

    check(
        f"Frozen protocol available: {name}",
        name in protocols
    )


# ============================================================
# 3. ACTION ELIGIBILITY PROFILES
# ============================================================

profiles = []
budgets = []
support = []
component_profiles = []
crossfit_profiles = []


def boolean_column(series):

    normalized = (
        series.astype(str)
        .str.strip()
        .str.lower()
    )

    if not normalized.isin(["true", "false"]).all():
        raise ValueError("Invalid Boolean eligibility field")

    return normalized.eq("true")


for fold, expected in FOLDS.items():

    path = (
        V / f"fold_{fold}"
        / "01_hierarchical_candidates.csv"
    )

    verify_source(path)

    frame = read_csv(path)

    check(
        f"Fold {fold}: candidate population integrity",
        len(frame) == expected
        and frame["requirementID"].is_unique
        and frame["outer_fold"].eq(fold).all()
    )

    fine = boolean_column(frame["fine_eligible"])
    parent = boolean_column(frame["parent_eligible"])
    review = boolean_column(frame["review_only"])

    check(
        f"Fold {fold}: FINE implies PARENT eligibility",
        (~fine | parent).all()
    )

    check(
        f"Fold {fold}: review eligibility reproduced",
        review.equals(~(fine | parent))
    )

    check(
        f"Fold {fold}: FINE eligibility reproduced",
        fine.equals(frame["raw_child_count"].gt(0))
    )

    check(
        f"Fold {fold}: PARENT eligibility reproduced",
        parent.equals(frame["parent_candidate_count"].gt(0))
    )

    frame = frame.assign(
        fine_eligible=fine,
        parent_eligible=parent,
        review_only=review,
        parent_only=parent & ~fine,
        automated_eligible=fine | parent
    )

    fine_count = int(fine.sum())
    parent_count = int(parent.sum())
    parent_only_count = int((parent & ~fine).sum())
    review_count = int(review.sum())
    automated_count = int((fine | parent).sum())

    check(
        f"Fold {fold}: eligibility counts reconciled",
        fine_count + parent_only_count + review_count == expected
        and automated_count == parent_count
    )

    primary_required = math.ceil(
        PRIMARY_COVERAGE * expected
    )

    profiles.append({
        "outer_fold": fold,
        "records": expected,

        "fine_eligible_records": fine_count,
        "parent_eligible_records": parent_count,
        "parent_only_records": parent_only_count,
        "review_only_records": review_count,

        "maximum_fine_coverage": fine_count / expected,

        "maximum_automated_coverage":
            automated_count / expected,

        "parent_backoff_coverage_gain":
            parent_only_count / expected,

        "minimum_review_fraction":
            review_count / expected,

        "primary_coverage_target": 0.8,
        "primary_required_records": primary_required,

        "primary_coverage_shortfall_records":
            max(0, primary_required - automated_count),

        "primary_coverage_feasible":
            automated_count >= primary_required
    })

    # Frozen coverage-budget feasibility.
    # These checks involve candidate availability only.

    for coverage in COVERAGE_BUDGETS:

        required = math.ceil(coverage * expected)

        for scope, eligible in [
            ("FINE_ONLY", fine_count),
            ("FINE_OR_PARENT", automated_count)
        ]:

            budgets.append({
                "outer_fold": fold,
                "candidate_scope": scope,
                "coverage_budget": float(coverage),
                "population_records": expected,
                "required_records": required,
                "eligible_records": eligible,
                "maximum_coverage": eligible / expected,
                "shortfall_records": max(
                    0, required - eligible
                ),
                "feasible": eligible >= required,
                "evaluation_performed": False
            })

    # Provisional action-risk training support.
    # Final support rules require frozen protocol reconciliation.

    for action, mask in [
        ("FINE", fine),
        ("PARENT", parent)
    ]:

        eligible = frame.loc[mask]

        records = len(eligible)
        projects = eligible["projectID"].nunique()
        components = eligible["leakage_group"].nunique()

        support.append({
            "outer_fold": fold,
            "action": action,
            "eligible_records": records,
            "eligible_projects": projects,
            "eligible_leakage_components": components,
            "provisional_minimum_records": 50,
            "provisional_minimum_components": 10,
            "record_support_pass": records >= 50,
            "component_support_pass": components >= 10,
            "provisional_support_pass":
                records >= 50 and components >= 10,
            "loss_supervision_validated": False,
            "training_authorized": False
        })

    # Component-level coverage variation.

    for group, part in frame.groupby("leakage_group"):

        component_profiles.append({
            "outer_fold": fold,
            "leakage_group": group,
            "records": len(part),
            "fine_eligible_records":
                int(part["fine_eligible"].sum()),
            "automated_eligible_records":
                int(part["automated_eligible"].sum()),
            "review_only_records":
                int(part["review_only"].sum()),
            "maximum_automated_coverage":
                float(part["automated_eligible"].mean())
        })

    # Crossfit-level coverage variation.

    for crossfit, part in frame.groupby("crossfit_fold"):

        crossfit_profiles.append({
            "outer_fold": fold,
            "crossfit_fold": int(crossfit),
            "records": len(part),
            "fine_eligible_records":
                int(part["fine_eligible"].sum()),
            "automated_eligible_records":
                int(part["automated_eligible"].sum()),
            "maximum_fine_coverage":
                float(part["fine_eligible"].mean()),
            "maximum_automated_coverage":
                float(part["automated_eligible"].mean())
        })


# ============================================================
# 4. CROSS-FOLD FEASIBILITY RECONCILIATION
# ============================================================

profiles = pd.DataFrame(profiles)
budgets = pd.DataFrame(budgets)
support = pd.DataFrame(support)
components = pd.DataFrame(component_profiles)
crossfit = pd.DataFrame(crossfit_profiles)

check(
    "Development population reconciled",
    profiles["records"].sum() == 2573
)

for column, key in [
    ("fine_eligible_records", "fine_eligible_slots"),
    ("parent_eligible_records", "parent_eligible_slots"),
    ("parent_only_records", "parent_only_slots"),
    ("review_only_records", "review_only_slots")
]:

    check(
        f"Previous candidate count reconciled: {column}",
        int(profiles[column].sum()) == previous[key]
    )

check(
    "Thirty coverage-budget feasibility comparisons",
    len(budgets) == 30
)

check(
    "Six action-specific support profiles",
    len(support) == 6
)

check(
    "Component populations reconciled",
    components["records"].sum() == 2573
)

check(
    "Nine crossfit populations reconciled",
    len(crossfit) == 9
    and crossfit["records"].sum() == 2573
)

check(
    "Component automated eligibility reconciled",
    components["automated_eligible_records"].sum()
    == profiles["parent_eligible_records"].sum()
)

total = int(profiles["records"].sum())

total_fine = int(
    profiles["fine_eligible_records"].sum()
)

total_automated = int(
    profiles["parent_eligible_records"].sum()
)

total_review = int(
    profiles["review_only_records"].sum()
)

total_required = int(
    profiles["primary_required_records"].sum()
)

total_shortfall = int(
    profiles["primary_coverage_shortfall_records"].sum()
)

# Exact common coverage limits across all development folds.

common_fine = min(
    Fraction(
        int(row.fine_eligible_records),
        int(row.records)
    )
    for row in profiles.itertuples(index=False)
)

common_automated = min(
    Fraction(
        int(row.parent_eligible_records),
        int(row.records)
    )
    for row in profiles.itertuples(index=False)
)

for row in profiles.itertuples(index=False):

    check(
        f"Fold {row.outer_fold}: common FINE ceiling feasible",
        math.ceil(
            common_fine * int(row.records)
        ) <= row.fine_eligible_records
    )

    check(
        f"Fold {row.outer_fold}: common automated ceiling feasible",
        math.ceil(
            common_automated * int(row.records)
        ) <= row.parent_eligible_records
    )

primary_feasible_folds = int(
    profiles["primary_coverage_feasible"].sum()
)

feasibility_summary = {
    "development_slots": total,

    "fine_eligible_slots": total_fine,
    "automated_eligible_slots": total_automated,
    "review_only_slots": total_review,

    "slot_weighted_maximum_fine_coverage":
        total_fine / total,

    "slot_weighted_maximum_automated_coverage":
        total_automated / total,

    "slot_weighted_minimum_review_fraction":
        total_review / total,

    "common_fine_coverage_ceiling":
        float(common_fine),

    "common_fine_coverage_exact":
        str(common_fine),

    "common_automated_coverage_ceiling":
        float(common_automated),

    "common_automated_coverage_exact":
        str(common_automated),

    "primary_coverage_target": 0.8,
    "primary_required_slots": total_required,
    "primary_shortfall_slots": total_shortfall,

    "primary_feasible_development_folds":
        primary_feasible_folds,

    "primary_feasible_all_development_folds":
        primary_feasible_folds == 3,

    "provisional_action_support_passes":
        int(support["provisional_support_pass"].sum()),

    "diagnostic_only": True,
    "independent_coverage_feasibility_unknown": True
}

save_json(
    V / "02_coverage_feasibility_summary.json",
    feasibility_summary
)

save_csv(
    T / "02_fold_coverage_feasibility.csv",
    profiles
)

save_csv(
    T / "02_coverage_budget_feasibility.csv",
    budgets
)

save_csv(
    T / "02_action_training_support.csv",
    support
)

save_csv(
    T / "02_component_coverage_profiles.csv",
    components
)

save_csv(
    T / "02_crossfit_coverage_profiles.csv",
    crossfit
)


# ============================================================
# 5. METHODOLOGICAL DECISIONS
# ============================================================

decisions = [
    {
        "id": "CF01",
        "finding":
            "Development primary coverage feasibility",
        "status": (
            "FEASIBLE_ALL_FOLDS"
            if primary_feasible_folds == 3
            else "INFEASIBLE_IN_ONE_OR_MORE_FOLDS"
        ),
        "decision":
            "Preserve original 80 percent primary target"
    },
    {
        "id": "CF02",
        "finding":
            "Common feasible development coverage range",
        "status": "QUANTIFIED",
        "decision":
            "Use only according to frozen secondary analysis rules"
    },
    {
        "id": "CF03",
        "finding":
            "Shared S04 and S05 candidate eligibility",
        "status": "PRESERVED",
        "decision":
            "Do not modify candidates using defect scores"
    },
    {
        "id": "CF04",
        "finding":
            "Action-risk training support",
        "status": "PROVISIONALLY_ASSESSED",
        "decision":
            "Reconcile frozen rules and loss supervision before fitting"
    },
    {
        "id": "CF05",
        "finding":
            "Independent primary hypothesis H3",
        "status": "UNTESTED",
        "decision":
            "Do not infer final test feasibility from development"
    }
]

save_csv(
    T / "02_coverage_methodological_decisions.csv",
    decisions
)


# ============================================================
# 6. COVERAGE DIAGNOSTIC FIGURES
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

labels = [
    f"Fold {fold}"
    for fold in profiles["outer_fold"]
]

# Figure 1: Maximum coverage versus primary target.

positions = np.arange(len(profiles))

plt.figure(figsize=(9, 5))

plt.bar(
    positions - 0.18,
    profiles["maximum_fine_coverage"] * 100,
    width=0.36,
    label="FINE only",
    color="#29966B"
)

plt.bar(
    positions + 0.18,
    profiles["maximum_automated_coverage"] * 100,
    width=0.36,
    label="FINE or PARENT",
    color="#6489B5"
)

plt.axhline(
    80,
    color="#B44747",
    linestyle="--",
    label="Primary target (80%)"
)

plt.xticks(positions, labels)
plt.ylim(0, 100)
plt.ylabel("Maximum feasible coverage (%)")
plt.title("Development Coverage Feasibility")
plt.legend()

save_figure("02_maximum_coverage_feasibility.png")


# Figure 2: Mutually exclusive action eligibility.

fine_pct = (
    profiles["fine_eligible_records"]
    / profiles["records"] * 100
)

parent_only_pct = (
    profiles["parent_only_records"]
    / profiles["records"] * 100
)

review_pct = (
    profiles["review_only_records"]
    / profiles["records"] * 100
)

plt.figure(figsize=(8, 5))

plt.bar(
    labels, fine_pct,
    label="FINE eligible",
    color="#29966B"
)

plt.bar(
    labels, parent_only_pct,
    bottom=fine_pct,
    label="PARENT only",
    color="#6489B5"
)

plt.bar(
    labels, review_pct,
    bottom=fine_pct + parent_only_pct,
    label="REVIEW only",
    color="#B0B0B0"
)

plt.ylim(0, 100)
plt.ylabel("Development requirements (%)")
plt.title("Hierarchical Action Eligibility")
plt.legend()

save_figure("02_action_eligibility_distribution.png")


# Figure 3: Frozen budget feasibility matrix.

matrix = []

for fold in FOLDS:

    part = budgets.loc[
        budgets["outer_fold"].eq(fold)
        & budgets["candidate_scope"].eq("FINE_OR_PARENT")
    ].sort_values("coverage_budget")

    matrix.append(
        part["feasible"].astype(int).to_numpy()
    )

matrix = np.asarray(matrix)

fig, ax = plt.subplots(figsize=(9, 4))

from matplotlib.colors import ListedColormap

ax.imshow(
    matrix,
    cmap=ListedColormap(["#E6A3A3", "#9BD2AD"]),
    vmin=0,
    vmax=1,
    aspect="auto"
)

ax.set_xticks(
    range(len(COVERAGE_BUDGETS)),
    [
        f"{float(b) * 100:.0f}%"
        for b in COVERAGE_BUDGETS
    ]
)

ax.set_yticks(range(3), labels)

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):

        ax.text(
            j, i,
            "Feasible" if matrix[i, j] else "Infeasible",
            ha="center",
            va="center",
            fontsize=9
        )

ax.set_xlabel("Registered coverage budget")
ax.set_title("Development Coverage-Budget Feasibility")

save_figure("02_coverage_budget_feasibility_matrix.png")


# Figure 4: Action-specific training support.

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

for ax, metric, ylabel, minimum in [
    (
        axes[0],
        "eligible_records",
        "Eligible records",
        50
    ),
    (
        axes[1],
        "eligible_leakage_components",
        "Eligible leakage components",
        10
    )
]:

    for index, action in enumerate(["FINE", "PARENT"]):

        part = support.loc[
            support["action"].eq(action)
        ].sort_values("outer_fold")

        ax.bar(
            positions + (index - 0.5) * 0.35,
            part[metric],
            width=0.35,
            label=action
        )

    ax.axhline(
        minimum,
        color="#B44747",
        linestyle="--",
        label="Provisional minimum"
    )

    ax.set_xticks(positions, labels)
    ax.set_ylabel(ylabel)
    ax.legend()

fig.suptitle("Provisional Action-Risk Training Support")

save_figure("02_action_training_support.png")


# ============================================================
# 7. FEASIBILITY CONTRACT
# ============================================================

save_json(
    C / "02_coverage_feasibility_contract.json",
    {
        "research_name": "DSHC",
        "research_question": "RQ3",
        "primary_comparison": ["S04", "S05"],

        "primary_coverage_target": 0.8,
        "primary_coverage_target_changed": False,

        "registered_coverage_budgets": [
            float(value) for value in COVERAGE_BUDGETS
        ],

        "required_retained_count_rule":
            "ceil(coverage * fold_population)",

        "common_automated_coverage_ceiling":
            float(common_automated),

        "common_fine_coverage_ceiling":
            float(common_fine),

        "common_coverage_limits_are_diagnostic": True,
        "new_primary_coverage_selected": False,

        "primary_feasible_development_folds":
            primary_feasible_folds,

        "primary_hypothesis_status": "UNTESTED",

        "candidate_eligibility_shared_by_S04_S05": True,
        "candidate_construction_changed": False,

        "gold_annotations_used": False,
        "error_estimator_scores_used": False,
        "action_risk_scores_used": False,

        "provisional_support_minimum_records": 50,
        "provisional_support_minimum_components": 10,
        "exact_frozen_support_reconciliation_pending": True,
        "loss_supervision_validation_pending": True,

        "action_risk_training_authorized": False,
        "action_risk_training_performed": False,

        "independent_evaluation_performed": False,
        "formal_hypothesis_testing_performed": False,
        "outer_test_access": False,
        "reserved_calibration_access": False
    }
)


# ============================================================
# 8. ARTIFACT PRESERVATION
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

check(
    "Four diagnostic figures generated",
    sum(path.suffix == ".png" for path in SAVED) == 4
)

save_csv(
    T / "02_coverage_validation_checks.csv",
    CHECKS
)


# ============================================================
# 9. COMPACT REPORT AND MANIFEST
# ============================================================

display = profiles[[
    "outer_fold",
    "records",
    "maximum_fine_coverage",
    "maximum_automated_coverage",
    "primary_coverage_shortfall_records"
]].copy()

display["maximum_fine_coverage"] *= 100
display["maximum_automated_coverage"] *= 100

display = display.rename(columns={
    "maximum_fine_coverage": "fine_pct",
    "maximum_automated_coverage": "automated_pct",
    "primary_coverage_shortfall_records": "shortfall"
})

support_display = support[[
    "outer_fold",
    "action",
    "eligible_records",
    "eligible_leakage_components",
    "provisional_support_pass"
]]

report = f"""
========================================================================
02 | FINAL COVERAGE FEASIBILITY SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Development candidate slots  : {total}
FINE eligible slots          : {total_fine}
Automated eligible slots     : {total_automated}
REVIEW-only slots            : {total_review}
Maximum automated coverage   : {total_automated / total * 100:.2f}%
Common FINE ceiling          : {float(common_fine) * 100:.2f}%
Common automated ceiling     : {float(common_automated) * 100:.2f}%
Primary required slots       : {total_required}
Primary shortfall slots      : {total_shortfall}
80% feasible folds           : {primary_feasible_folds}/3
Coverage budget comparisons  : {len(budgets)}
Provisional support passes   : {support["provisional_support_pass"].sum()}/6
Figures generated            : 4
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

FOLD COVERAGE PROFILES
{display.round(2).to_string(index=False)}

ACTION TRAINING SUPPORT
{support_display.to_string(index=False)}

RESEARCH STATUS
Coverage feasibility         : ASSESSED
Primary coverage target      : 80% PRESERVED
Common feasible range        : QUANTIFIED
Primary hypothesis H3        : UNTESTED
Frozen utility reconciliation: PENDING
Action-loss supervision      : NOT STARTED
Action-risk training         : BLOCKED
Independent evaluation       : NOT PERFORMED
Formal hypothesis testing    : BLOCKED
Reserved calibration access  : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

report_path = OUT / "reports/02_coverage_feasibility_report.txt"

report_path.write_text(report)
SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 7,
    "script": "02",
    "created_at": datetime.now(timezone.utc).isoformat(),

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,

    **feasibility_summary,

    "coverage_budget_comparisons": len(budgets),
    "action_support_profiles": len(support),
    "component_coverage_profiles": len(components),
    "crossfit_coverage_profiles": len(crossfit),
    "figures_generated": 4,

    "coverage_feasibility_assessed": True,
    "primary_coverage_target_changed": False,
    "frozen_policy_reconciliation_completed": False,
    "action_loss_supervision_constructed": False,
    "action_risk_training_authorized": False,
    "action_risk_training_performed": False,

    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,

    "independent_evaluation_performed": False,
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
    V / "02_coverage_feasibility_manifest.json",
    manifest
)

print(report)
