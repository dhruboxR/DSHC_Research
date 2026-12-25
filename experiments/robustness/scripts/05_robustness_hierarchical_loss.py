from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import math
import sys
import importlib.util

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.dont_write_bytecode = True


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

WORK = ROOT / "experiments/robustness"

OUT = WORK / "outputs"
V = OUT / "validated"
T = OUT / "tables"
F = OUT / "figures"
P = OUT / "predictions"
M = OUT / "metrics"
R = OUT / "reports"

FREEZE = (
    ROOT
    / "dataset/preparation/outputs/frozen/DSHC_v1"
)

CHECKS, VERIFIED, SAVED = [], {}, []

CONFIGURATIONS = [
    "B02", "R-B01", "R-B02", "R-B03"
]

BACKOFF_COSTS = [
    0.25, 0.50, 0.75
]

PRIMARY_BACKOFF = 0.50
PRIMARY_COVERAGE = 0.80

MANIFEST_PATH = (
    V / "05_robustness_hierarchical_loss_manifest.json"
)


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL"
    })

    if not passed:
        raise RuntimeError(name)


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1048576),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def save_csv(path, data):

    pd.DataFrame(data).to_csv(
        path,
        index=False
    )

    SAVED.append(path)


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2,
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


def save_figure(name):

    path = F / name

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 8 | ABLATION AND ROBUSTNESS EVALUATION")
print("05 | ROBUSTNESS HIERARCHICAL LOSS EVALUATION")
print("=" * 72)

check(
    "Loss evaluation not previously completed",
    not MANIFEST_PATH.exists()
)


# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

directories = [
    ROOT / "experiments/baselines/outputs/validated",

    ROOT / (
        "experiments/defect_error_association/"
        "outputs/validated"
    ),

    ROOT / (
        "experiments/error_prediction/"
        "outputs/validated"
    ),

    ROOT / (
        "experiments/selective_classification/"
        "outputs/validated"
    ),

    V
]

for directory in directories:

    for path in sorted(
        directory.glob("*manifest.json")
    ):

        manifest = read_json(path)

        if "exported_artifacts" not in manifest:
            continue

        check(
            f"Inherited validation: {path.name}",

            manifest.get(
                "all_validation_checks_passed",

                manifest.get(
                    "validation_passed",
                    False
                )
            ) is True
        )

        exported = manifest["exported_artifacts"]

        entries = (
            exported.items()

            if isinstance(exported, dict)

            else [
                (
                    item["path"],
                    item["sha256"]
                )
                for item in exported
            ]
        )

        for relative, expected in entries:

            artifact = (ROOT / relative).resolve()

            check(
                f"Artifact integrity: {relative}",

                artifact.is_relative_to(
                    ROOT.resolve()
                )

                and artifact.is_file()

                and sha256(artifact) == expected
            )

            if relative in VERIFIED:

                check(
                    "Consistent inherited checksum",
                    VERIFIED[relative] == expected
                )

            VERIFIED[relative] = expected


previous = read_json(
    V / "04_robustness_candidate_coverage_manifest.json"
)

check(
    "Previous robustness coverage completed",

    previous[
        "robustness_candidate_coverage_completed"
    ]

    and previous[
        "original_B02_eligibility_reproduced"
    ]
)

release_path = (
    FREEZE / "DSHC_v1_release_manifest.json"
)

release = read_json(release_path)
release_hash = sha256(release_path)

check(
    "Frozen release unchanged",

    release_hash
    == previous[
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

    path = (FREEZE / relative).resolve()

    check(
        f"Frozen integrity: {relative}",

        path.is_relative_to(FREEZE.resolve())

        and path.is_file()

        and sha256(path) == expected
    )


def frozen_file(filename):

    matches = [
        relative
        for relative in inventory
        if Path(relative).name == filename
    ]

    check(
        f"Unique frozen artifact: {filename}",
        len(matches) == 1
    )

    return FREEZE / matches[0]


# ============================================================
# 2. RECOVER FROZEN LOSS CONFIGURATION
# ============================================================

policy = read_json(
    frozen_file(
        "08_hierarchical_loss_policy.json"
    )
)

check(
    "Primary backoff cost preserved",

    policy["correct_parent_backoff_cost"]
    == PRIMARY_BACKOFF
)

check(
    "Registered sensitivity costs preserved",

    policy["backoff_cost_sensitivity"]
    == BACKOFF_COSTS
)

check(
    "Frozen hierarchical loss range",

    policy["loss_range"] == [0.0, 1.0]
)

contract = read_json(
    verified_file(
        V / "04_reconciled_candidate_contract.json"
    )
)

child_to_parent = contract[
    "child_to_parent"
]

taxonomy = read_json(
    frozen_file(
        "03_hierarchical_taxonomy.json"
    )
)

CHILDREN = taxonomy["child_labels"]

CHILD_TARGETS = taxonomy[
    "child_target_columns"
]

PARENTS = taxonomy["parent_labels"]

check(
    "Original taxonomy preserved",

    len(CHILDREN) == 40

    and len(PARENTS) == 9

    and set(child_to_parent) == set(CHILDREN)

    and set(child_to_parent.values())
    <= set(PARENTS)
)

utility_path = frozen_file(
    "dshc_evaluation_metrics.py"
)

sys.path.insert(
    0,
    str(utility_path.parent)
)

spec = importlib.util.spec_from_file_location(
    "dshc_frozen_robustness_metrics",
    utility_path
)

module = importlib.util.module_from_spec(spec)

spec.loader.exec_module(module)

frozen_hierarchical_loss = (
    module.hierarchical_decision_loss
)


def hierarchical_loss(
    gold_children,
    predicted_labels,
    child_to_parent,
    backoff_cost=0.5
):

    result = frozen_hierarchical_loss(
        gold_children,
        predicted_labels,
        child_to_parent,
        backoff_cost=backoff_cost
    )

    if not isinstance(result, dict):
        raise TypeError("Invalid frozen loss return type.")

    if "loss" not in result:
        raise KeyError("Frozen loss result missing numeric loss.")

    loss = float(result["loss"])

    if not np.isfinite(loss) or not 0 <= loss <= 1:
        raise ValueError("Invalid hierarchical loss.")

    return loss


child = CHILDREN[0]
parent = child_to_parent[child]

for cost in BACKOFF_COSTS:

    check(
        "Exact child match has zero loss",

        hierarchical_loss(
            {child},
            {child},
            child_to_parent,
            backoff_cost=cost
        ) == 0.0
    )

    check(
        "Correct parent backoff loss",

        abs(
            hierarchical_loss(
                {child},
                {parent},
                child_to_parent,
                backoff_cost=cost
            ) - cost
        ) <= 1e-12
    )

    check(
        "Empty prediction loss preserved",

        hierarchical_loss(
            {child},
            set(),
            child_to_parent,
            backoff_cost=cost
        ) == 1.0
    )


# ============================================================
# 3. LOAD CANDIDATES AND SEPARATE SUPERVISION
# ============================================================

candidates = pd.read_csv(
    verified_file(
        P / "04_robustness_hierarchical_candidates.csv"
    ),

    dtype={"requirementID": str}
)

gold = pd.read_csv(
    verified_file(
        M / "03E_traditional_robustness_oof_gold.csv"
    ),

    dtype={"requirementID": str}
)

slots = pd.read_csv(
    frozen_file(
        "06_primary_oof_prediction_slots.csv"
    ),

    dtype={"requirementID": str}
)

keys = [
    "outer_fold",
    "crossfit_fold",
    "requirementID"
]

gold_columns = [
    f"gold__{target}"
    for target in CHILD_TARGETS
]

check(
    "Complete candidate population",
    len(candidates) == 10292
)

check(
    "Complete gold supervision",
    len(gold) == 2573
)

check(
    "Unique gold supervision slots",
    not gold.duplicated(keys).any()
)

check(
    "Unique candidate slots",

    not candidates.duplicated(
        keys + ["configuration"]
    ).any()
)

check(
    "Gold supervision aligned with frozen slots",

    set(
        gold[keys].itertuples(
            index=False,
            name=None
        )
    )

    == set(
        slots[keys].itertuples(
            index=False,
            name=None
        )
    )
)

check(
    "Gold child supervision binary",

    np.isin(
        gold[gold_columns].to_numpy(),
        [0, 1]
    ).all()
)

check(
    "Each requirement has a gold child label",

    gold[gold_columns].sum(axis=1).gt(0).all()
)

check(
    "Gold labels excluded from operational candidates",

    not any(
        column.startswith("gold__")
        for column in candidates.columns
    )
)

check(
    "Robustness candidates remain isolated",

    not candidates[
        "primary_integration_eligible"
    ].any()

    and not candidates[
        "confirmatory_evaluation_eligible"
    ].any()
)

aligned = candidates.merge(
    gold[keys + gold_columns],

    on=keys,

    how="left",

    validate="many_to_one"
)

check(
    "Exact gold-to-candidate alignment",

    len(aligned) == 10292

    and not aligned[
        gold_columns
    ].isna().any().any()
)


# ============================================================
# 4. CALCULATE ACTION LOSS SUPERVISION
# ============================================================

loss_rows = []

for row in aligned.to_dict("records"):

    gold_children = {
        label

        for label, column in zip(
            CHILDREN,
            gold_columns
        )

        if int(row[column]) == 1
    }

    fine = set(
        json.loads(row["fine_candidate"])
    )

    parent = set(
        json.loads(row["parent_candidate"])
    )

    fine_eligible = bool(
        row["fine_eligible"]
    )

    parent_eligible = bool(
        row["parent_eligible"]
    )

    check(
        "Candidate eligibility preserved",
        fine_eligible == bool(fine)
        and parent_eligible == bool(parent)
    )

    if fine_eligible:

        check(
            "Fine candidate contains child label",
            bool(fine & set(CHILDREN))
        )

    check(
        "Parent candidate contains only parents",
        parent <= set(PARENTS)
    )

    for cost in BACKOFF_COSTS:

        fine_loss = (

            float(
                hierarchical_loss(
                    gold_children,
                    fine,
                    child_to_parent,
                    backoff_cost=cost
                )
            )

            if fine_eligible

            else np.nan
        )

        parent_loss = (

            float(
                hierarchical_loss(
                    gold_children,
                    parent,
                    child_to_parent,
                    backoff_cost=cost
                )
            )

            if parent_eligible

            else np.nan
        )

        check(
            "Fine loss validity",

            (
                np.isfinite(fine_loss)

                and 0 <= fine_loss <= 1
            )

            if fine_eligible

            else np.isnan(fine_loss)
        )

        check(
            "Parent loss validity",

            (
                np.isfinite(parent_loss)

                and 0 <= parent_loss <= 1
            )

            if parent_eligible

            else np.isnan(parent_loss)
        )

        losses = [
            loss

            for loss in [
                fine_loss,
                parent_loss
            ]

            if np.isfinite(loss)
        ]

        oracle_loss = (
            min(losses)
            if losses
            else np.nan
        )

        loss_rows.append({
            "outer_fold": row["outer_fold"],
            "crossfit_fold": row["crossfit_fold"],
            "requirementID": row["requirementID"],

            "configuration": row["configuration"],

            "backoff_cost": cost,

            "fine_eligible": fine_eligible,

            "parent_eligible": parent_eligible,

            "fine_loss": fine_loss,

            "parent_loss": parent_loss,

            "oracle_minimum_action_loss":
                oracle_loss,

            "review_only":
                not parent_eligible,

            "diagnostic_only": True,

            "operational_feature_eligible": False,

            "training_authorized": False
        })

losses = pd.DataFrame(
    loss_rows
)

check(
    "Complete cost sensitivity population",
    len(losses) == 30876
)

check(
    "Unique action-loss records",

    not losses.duplicated(
        keys + [
            "configuration",
            "backoff_cost"
        ]
    ).any()
)

check(
    "Ineligible fine losses undefined",

    losses.loc[
        ~losses["fine_eligible"],
        "fine_loss"
    ].isna().all()
)

check(
    "Ineligible parent losses undefined",

    losses.loc[
        ~losses["parent_eligible"],
        "parent_loss"
    ].isna().all()
)

check(
    "Review-only oracle loss undefined",

    losses.loc[
        losses["review_only"],
        "oracle_minimum_action_loss"
    ].isna().all()
)


# ============================================================
# 5. ACTION LOSS PROFILES
# ============================================================

profiles = []
matched_profiles = []
oracle_profiles = []

for (
    configuration,
    outer,
    cost
), frame in losses.groupby(
    [
        "configuration",
        "outer_fold",
        "backoff_cost"
    ]
):

    for action in ["fine", "parent"]:

        observed = frame[
            f"{action}_loss"
        ].dropna()

        eligible = int(
            frame[f"{action}_eligible"].sum()
        )

        check(
            "Action loss count reconciliation",
            len(observed) == eligible
        )

        profiles.append({
            "configuration": configuration,

            "outer_fold": int(outer),

            "backoff_cost": float(cost),

            "action": action.upper(),

            "eligible_records": eligible,

            "mean_loss": float(observed.mean()),

            "loss_std": float(observed.std()),

            "zero_loss_records": int(
                observed.eq(0).sum()
            ),

            "full_loss_records": int(
                observed.eq(1).sum()
            )
        })

    matched = frame.loc[
        frame["fine_eligible"]
        & frame["parent_eligible"]
    ].copy()

    difference = (
        matched["fine_loss"]
        - matched["parent_loss"]
    )

    fine_better = int(
        (difference < -1e-12).sum()
    )

    parent_better = int(
        (difference > 1e-12).sum()
    )

    equal = int(
        (difference.abs() <= 1e-12).sum()
    )

    check(
        "Matched action comparison complete",

        fine_better
        + parent_better
        + equal

        == len(matched)
    )

    matched_profiles.append({
        "configuration": configuration,

        "outer_fold": int(outer),

        "backoff_cost": float(cost),

        "matched_records": len(matched),

        "fine_better_records": fine_better,

        "parent_better_records": parent_better,

        "equal_loss_records": equal,

        "matched_mean_fine_loss":
            float(matched["fine_loss"].mean()),

        "matched_mean_parent_loss":
            float(matched["parent_loss"].mean())
    })


    # Hindsight lower bound, not operational policy risk.
    # No scores or policies are fitted.

    eligible_losses = frame[
        "oracle_minimum_action_loss"
    ].dropna().to_numpy(dtype=float)

    required = math.ceil(
        PRIMARY_COVERAGE * len(frame)
    )

    feasible = len(eligible_losses) >= required

    if feasible:

        oracle_risk = float(
            np.sort(
                eligible_losses
            )[:required].mean()
        )

    else:

        oracle_risk = np.nan

    check(
        "Oracle coverage feasibility respected",

        np.isfinite(oracle_risk)

        if feasible

        else np.isnan(oracle_risk)
    )

    oracle_profiles.append({
        "configuration": configuration,

        "outer_fold": int(outer),

        "backoff_cost": float(cost),

        "coverage_target": PRIMARY_COVERAGE,

        "records": len(frame),

        "eligible_records": len(
            eligible_losses
        ),

        "required_retained": required,

        "coverage_feasible": feasible,

        "oracle_minimum_retained_risk":
            oracle_risk,

        "hindsight_only": True,

        "deployable_policy": False
    })

profiles = pd.DataFrame(profiles)

matched_profiles = pd.DataFrame(
    matched_profiles
)

oracle_profiles = pd.DataFrame(
    oracle_profiles
)

check(
    "Complete action loss profiles",
    len(profiles) == 72
)

check(
    "Complete matched action profiles",
    len(matched_profiles) == 36
)

check(
    "Complete oracle coverage profiles",
    len(oracle_profiles) == 36
)


# ============================================================
# 6. ORIGINAL PHASE 7 RECONCILIATION
# ============================================================

original = matched_profiles.loc[
    matched_profiles["configuration"].eq("B02")

    & matched_profiles[
        "backoff_cost"
    ].eq(PRIMARY_BACKOFF)
]

check(
    "Original B02 matched action population",
    original["matched_records"].sum() == 552
)

check(
    "Original B02 FINE preference reproduced",
    original["fine_better_records"].sum() == 400
)

check(
    "Original B02 PARENT preference reproduced",
    original["parent_better_records"].sum() == 48
)

check(
    "Original B02 equal losses reproduced",
    original["equal_loss_records"].sum() == 104
)

expected_means = {
    (1, "FINE"): 0.32754,
    (1, "PARENT"): 0.63748,

    (2, "FINE"): 0.23958,
    (2, "PARENT"): 0.60248,

    (3, "FINE"): 0.30198,
    (3, "PARENT"): 0.65238
}

original_action_profiles = profiles.loc[
    profiles["configuration"].eq("B02")

    & profiles[
        "backoff_cost"
    ].eq(PRIMARY_BACKOFF)
]

for row in original_action_profiles.itertuples(
    index=False
):

    expected = expected_means[
        (
            row.outer_fold,
            row.action
        )
    ]

    check(
        "Original Phase 7 action mean reproduced",

        abs(
            row.mean_loss - expected
        ) <= 0.0000051
    )


# ============================================================
# 7. POOLED PRIMARY LOSS DIAGNOSTICS
# ============================================================

primary = losses.loc[
    losses["backoff_cost"].eq(
        PRIMARY_BACKOFF
    )
]

summary_rows = []

for configuration, frame in primary.groupby(
    "configuration"
):

    matched = matched_profiles.loc[
        matched_profiles[
            "configuration"
        ].eq(configuration)

        & matched_profiles[
            "backoff_cost"
        ].eq(PRIMARY_BACKOFF)
    ]

    oracle = oracle_profiles.loc[
        oracle_profiles[
            "configuration"
        ].eq(configuration)

        & oracle_profiles[
            "backoff_cost"
        ].eq(PRIMARY_BACKOFF)
    ]

    feasible_folds = int(
        oracle["coverage_feasible"].sum()
    )

    # Do not average away an infeasible fold.

    mean_oracle = (

        float(
            oracle[
                "oracle_minimum_retained_risk"
            ].mean()
        )

        if feasible_folds == 3

        else np.nan
    )

    summary_rows.append({
        "configuration": configuration,

        "fine_eligible_slots": int(
            frame["fine_eligible"].sum()
        ),

        "parent_eligible_slots": int(
            frame["parent_eligible"].sum()
        ),

        "mean_fine_loss": float(
            frame["fine_loss"].mean()
        ),

        "mean_parent_loss": float(
            frame["parent_loss"].mean()
        ),

        "matched_slots": int(
            matched["matched_records"].sum()
        ),

        "fine_better_slots": int(
            matched["fine_better_records"].sum()
        ),

        "parent_better_slots": int(
            matched["parent_better_records"].sum()
        ),

        "equal_loss_slots": int(
            matched["equal_loss_records"].sum()
        ),

        "feasible_80_folds": feasible_folds,

        "mean_oracle_risk_at_80":
            mean_oracle
    })

summary = pd.DataFrame(
    summary_rows
)

check(
    "Four primary diagnostic summaries",
    len(summary) == 4
)


# ============================================================
# 8. SAVE DIAGNOSTIC ARTIFACTS
# ============================================================

save_csv(
    M / "05_robustness_action_loss_supervision.csv",
    losses
)

save_csv(
    T / "05_robustness_action_loss_profiles.csv",
    profiles
)

save_csv(
    T / "05_matched_action_loss_profiles.csv",
    matched_profiles
)

save_csv(
    T / "05_hindsight_oracle_risk_profiles.csv",
    oracle_profiles
)

save_csv(
    T / "05_primary_loss_diagnostics.csv",
    summary
)

save_json(
    V / "05_robustness_loss_contract.json",
    {
        "primary_coverage": PRIMARY_COVERAGE,

        "primary_backoff_cost": PRIMARY_BACKOFF,

        "sensitivity_backoff_costs": BACKOFF_COSTS,

        "frozen_loss_utility":
            str(utility_path.relative_to(ROOT)),

        "frozen_loss_utility_sha256":
            sha256(utility_path),

        "ineligible_loss_policy": "NaN",

        "coverage_denominator":
            "ALL_EVALUATION_REQUIREMENTS",

        "oracle_definition":
            "Lowest observed eligible action losses "
            "at exact within-fold coverage",

        "oracle_role":
            "HINDSIGHT_LOWER_BOUND_ONLY",

        "infeasible_fold_risk": "UNDEFINED",

        "gold_operational_inputs": False,

        "action_risk_training_authorized": False,

        "formal_inference_performed": False
    }
)


# ============================================================
# 9. GENERATE SCIENTIFIC FIGURES
# ============================================================

indexed = summary.set_index(
    "configuration"
).loc[CONFIGURATIONS]


# Figure 1: Eligible action losses

ax = indexed[
    [
        "mean_fine_loss",
        "mean_parent_loss"
    ]
].plot(
    kind="bar",
    figsize=(9, 5),
    color=["#0d9488", "#2563eb"],
    rot=0
)

ax.set_title(
    "Observed Hierarchical Loss Among Eligible Actions"
)

ax.set_xlabel("Classifier configuration")
ax.set_ylabel("Mean hierarchical loss")
ax.set_ylim(0, 1)

ax.legend([
    "FINE",
    "PARENT"
])

ax.grid(axis="y", alpha=0.25)

save_figure(
    "05_robustness_action_loss_comparison.png"
)


# Figure 2: Matched action preferences

preference = indexed[
    [
        "fine_better_slots",
        "parent_better_slots",
        "equal_loss_slots"
    ]
].div(
    indexed["matched_slots"],
    axis=0
) * 100

ax = preference.plot(
    kind="bar",
    stacked=True,
    figsize=(9, 5),
    color=[
        "#0d9488",
        "#2563eb",
        "#94a3b8"
    ],
    rot=0
)

ax.set_title(
    "Hindsight Action Preference on Matched Candidates"
)

ax.set_xlabel("Classifier configuration")
ax.set_ylabel("Matched slots (%)")

ax.legend([
    "FINE lower loss",
    "PARENT lower loss",
    "Equal loss"
])

save_figure(
    "05_matched_action_preference.png"
)


# Figure 3: Oracle lower bounds at 80% coverage

oracle_plot = oracle_profiles.loc[
    oracle_profiles["backoff_cost"].eq(
        PRIMARY_BACKOFF
    )
].pivot(
    index="outer_fold",
    columns="configuration",
    values="oracle_minimum_retained_risk"
)

oracle_plot = oracle_plot.reindex(
    columns=CONFIGURATIONS
)

ax = oracle_plot.plot(
    marker="o",
    figsize=(9, 5)
)

ax.set_title(
    "Hindsight Minimum Risk at 80% Coverage"
)

ax.set_xlabel("Outer development fold")

ax.set_ylabel(
    "Minimum possible retained hierarchical risk"
)

ax.set_xticks([1, 2, 3])
ax.set_ylim(0, 1)

ax.grid(alpha=0.25)

ax.text(
    0.02,
    0.97,

    "Missing values indicate infeasible coverage.\n"
    "Hindsight bound; not an operational policy.",

    transform=ax.transAxes,

    va="top",

    fontsize=9
)

save_figure(
    "05_hindsight_oracle_risk_at_80.png"
)


# ============================================================
# 10. ARTIFACT PRESERVATION
# ============================================================

for relative, expected in VERIFIED.items():

    check(
        f"Inherited preservation: {relative}",
        sha256(ROOT / relative) == expected
    )

for relative, expected in inventory.items():

    check(
        f"Frozen preservation: {relative}",
        sha256(FREEZE / relative) == expected
    )

check(
    "Frozen manifest preserved",
    sha256(release_path) == release_hash
)

check(
    "Three figures generated",

    sum(
        path.suffix == ".png"
        for path in SAVED
    ) == 3
)

save_csv(
    T / "05_robustness_loss_validation_checks.csv",
    CHECKS
)


# ============================================================
# 11. FINAL REPORT
# ============================================================

display = summary[
    [
        "configuration",
        "mean_fine_loss",
        "mean_parent_loss",
        "fine_better_slots",
        "parent_better_slots",
        "equal_loss_slots",
        "feasible_80_folds",
        "mean_oracle_risk_at_80"
    ]
]

report = f"""
========================================================================
05 | FINAL ROBUSTNESS HIERARCHICAL LOSS SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Classifier configurations    : 4
Candidate slots evaluated    : 10292
Backoff cost configurations  : 3
Action-loss records          : {len(losses)}
Action loss profiles         : {len(profiles)}
Matched action profiles      : {len(matched_profiles)}
Oracle coverage profiles     : {len(oracle_profiles)}
Figures generated            : 3
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

PRIMARY HIERARCHICAL LOSS DIAGNOSTICS
{display.round(5).to_string(index=False)}

RESEARCH STATUS
Frozen loss utility           : RECONCILED
Original B02 losses           : REPRODUCED
Robustness action losses      : EVALUATED
Backoff cost sensitivity      : COMPLETED
Hindsight oracle analysis     : COMPLETED
Operational policy risk       : NOT EVALUATED
Gold operational inputs       : NONE
Downstream feature integration: PENDING
Additional model training     : NO
Action-risk training          : NOT PERFORMED
Primary classifier            : B02 PRESERVED
Primary hypotheses H1/H2/H3    : UNTESTED
Formal hypothesis testing     : BLOCKED
Reserved calibration access   : BLOCKED
Outer test access              : BLOCKED
Frozen artifacts modified      : NO
"""

report_path = (
    R / "05_robustness_hierarchical_loss_report.txt"
)

report_path.write_text(
    report,
    encoding="utf-8"
)

SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",

    "phase": 8,

    "script": "05",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "all_validation_checks_passed": True,

    "robustness_loss_evaluation_completed": True,

    "original_B02_losses_reproduced": True,

    "frozen_loss_utility_reconciled": True,

    "frozen_artifacts_verified": 422,

    "verified_inherited_artifacts": len(VERIFIED),

    "frozen_release_manifest_sha256":
        release_hash,

    "configurations": 4,

    "candidate_slots": 10292,

    "backoff_costs": BACKOFF_COSTS,

    "action_loss_records": len(losses),

    "primary_coverage": PRIMARY_COVERAGE,

    "oracle_role":
        "HINDSIGHT_LOWER_BOUND_ONLY",

    "operational_policy_evaluation_performed": False,

    "additional_model_training_performed": False,

    "gold_operational_inputs": False,

    "primary_classifier_changed": False,

    "empirical_hypotheses_tested": False,

    "formal_hypothesis_testing_performed": False,

    "reserved_calibration_accessed": False,

    "outer_test_accessed": False,

    "frozen_artifacts_modified": False,

    "figures_generated": 3,

    "validation_checks": len(CHECKS),

    "exported_artifacts": [
        {
            "path": str(path.relative_to(ROOT)),

            "sha256": sha256(path)
        }

        for path in SAVED
    ]
}

save_json(
    MANIFEST_PATH,
    manifest
)

print(report)

print("=" * 72)
print("05 | ROBUSTNESS HIERARCHICAL LOSS COMPLETED")
print("=" * 72)
