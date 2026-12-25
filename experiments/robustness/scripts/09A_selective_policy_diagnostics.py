import hashlib
import json
import math
import time

from pathlib import Path
from fractions import Fraction

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.cwd()

WORK = ROOT / "experiments/robustness"
OUTPUT = WORK / "outputs"

TABLES = OUTPUT / "tables"
METRICS = OUTPUT / "metrics"
VALIDATED = OUTPUT / "validated"
FIGURES = OUTPUT / "figures"

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

CONFIGURATIONS = [
    "B02",
    "R-B01",
    "R-B02",
    "R-B03"
]

POLICIES = {
    "S04": ("AR01", "AR02"),
    "S05": ("AR03", "AR04")
}

KEYS = [
    "outer_fold",
    "crossfit_fold",
    "requirementID"
]

ROLE = "RETROSPECTIVE_IN_SAMPLE_DIAGNOSTIC"

CHECKS = []
SAVED = []
VERIFIED = {}
FROZEN_HASHES = {}

START = time.perf_counter()


# ============================================================
# UTILITIES
# ============================================================

def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "validation": name,
        "passed": passed
    })

    if not passed:
        raise RuntimeError(name)


def relative(path):
    return str(path.relative_to(ROOT))


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_csv(path):

    return pd.read_csv(
        path,
        dtype={
            "requirementID": str,
            "leakage_group": str
        }
    )


def save_csv(data, path):

    pd.DataFrame(data).to_csv(
        path,
        index=False
    )

    SAVED.append(path)


def save_json(data, path):

    path.write_text(
        json.dumps(data, indent=2) + "\n"
    )

    SAVED.append(path)


def as_boolean(values):

    normalized = (
        values.astype(str)
        .str.strip()
        .str.lower()
    )

    check(
        "Boolean representation valid",
        normalized.isin(
            ["true", "false", "1", "0"]
        ).all()
    )

    return normalized.isin(
        ["true", "1"]
    ).to_numpy()


def verify_manifest(path):

    manifest = json.loads(path.read_text())

    check(
        f"Manifest validation: {path.name}",
        manifest.get(
            "all_validation_checks_passed",
            manifest.get("validation_passed", False)
        ) is True
    )

    artifacts = manifest["exported_artifacts"]

    if isinstance(artifacts, dict):

        artifacts = [
            {
                "path": name,
                "sha256": (
                    value["sha256"]
                    if isinstance(value, dict)
                    else value
                )
            }
            for name, value in artifacts.items()
        ]

    for item in artifacts:

        target = ROOT / item["path"]

        check(
            f"Artifact exists: {item['path']}",
            target.is_file()
        )

        actual = sha256(target)

        check(
            f"Artifact checksum: {item['path']}",
            actual == item["sha256"]
        )

        VERIFIED[relative(target)] = actual

    return manifest


# ============================================================
# 1. VERIFY AUTHORIZATION
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 8 | ABLATION AND ROBUSTNESS EVALUATION")
print("09A | ROBUSTNESS SELECTIVE POLICY DIAGNOSTICS")
print("=" * 72)

manifest = verify_manifest(
    VALIDATED /
    "09_selective_policy_protocol_manifest.json"
)

verify_manifest(
    VALIDATED /
    "08A_robustness_action_risk_manifest.json"
)

auth_path = (
    WORK / "configs" /
    "09_selective_diagnostic_authorization.json"
)

auth = json.loads(
    auth_path.read_text()
)

check(
    "Explicit diagnostic approval",
    auth["researcher_explicit_approval"] is True
)

check(
    "Retrospective diagnostics authorized",
    auth[
        "retrospective_policy_diagnostics_authorized"
    ] is True
)

check(
    "Manifest authorization confirmed",
    manifest[
        "retrospective_policy_diagnostics_authorized"
    ] is True
)

check(
    "Registered policy job count",
    auth["registered_policy_jobs"] == 240
)

check(
    "Primary coverage preserved",
    auth["primary_coverage"] == 0.8
)

check(
    "Fixed S04/S05 comparison preserved",
    auth["primary_comparison"] == ["S04", "S05"]
)

for prohibited in [

    "operational_policy_selection_authorized",

    "independent_evaluation_authorized",

    "formal_hypothesis_testing_authorized",

    "bootstrap_inference_authorized",

    "additional_model_training_authorized",

    "reserved_calibration_access_authorized",

    "outer_test_access_authorized",

    "gold_losses_used_to_select_actions"

]:

    check(
        f"Operation prohibited: {prohibited}",
        auth[prohibited] is False
    )


# ============================================================
# 2. FROZEN ARTIFACT VERIFICATION
# ============================================================

release_path = (
    FREEZE / "DSHC_v1_release_manifest.json"
)

release_hash = sha256(release_path)

check(
    "Frozen release checksum",
    release_hash ==
    auth["frozen_release_manifest_sha256"]
)

release = json.loads(
    release_path.read_text()
)

check(
    "Frozen artifact count",
    len(release["artifacts"]) == 422
)

for item in release["artifacts"]:

    path = FREEZE / item["path"]

    check(
        f"Frozen artifact: {item['path']}",
        path.is_file()
        and sha256(path) == item["sha256"]
    )

    FROZEN_HASHES[path] = item["sha256"]

check(
    "Original policy utility preserved",
    sha256(ROOT / auth["original_policy_source"])
    == auth["original_policy_sha256"]
)


# ============================================================
# 3. LOAD REGISTERED INPUTS
# ============================================================

score_path = ROOT / auth["score_source"]

loss_path = ROOT / auth["loss_source"]

check(
    "Action-risk scores checksum",
    sha256(score_path)
    == auth["score_source_sha256"]
)

check(
    "Action supervision checksum",
    sha256(loss_path)
    == auth["loss_source_sha256"]
)

scores = read_csv(score_path)

losses = read_csv(loss_path)

losses = losses.loc[
    np.isclose(losses["backoff_cost"], 0.5)
].copy()

plan = read_csv(
    TABLES / "09_selective_diagnostic_plan.csv"
)

check(
    "Registered diagnostic jobs",
    len(plan) == 240
)

check(
    "Unique registered jobs",
    not plan.duplicated([
        "configuration",
        "outer_fold",
        "policy",
        "coverage_target"
    ]).any()
)

check(
    "All registered diagnostics authorized",
    as_boolean(
        plan["policy_diagnostics_authorized"]
    ).all()
)

check(
    "Registered feasible jobs",
    int(as_boolean(plan["feasible"]).sum()) == 158
)

check(
    "Diagnostic score count",
    len(scores) == 41168
)

check(
    "Primary action supervision count",
    len(losses) == 10292
)

check(
    "Diagnostic score keys unique",
    not scores.duplicated(
        ["configuration", "model_id"] + KEYS
    ).any()
)

check(
    "Action supervision keys unique",
    not losses.duplicated(
        ["configuration"] + KEYS
    ).any()
)

check(
    "Fitted scores diagnostic only",
    scores["score_role"].eq(
        "IN_SAMPLE_TRAINING_DIAGNOSTIC_ONLY"
    ).all()
)

check(
    "Operational score use prohibited",
    not as_boolean(
        scores["operational_policy_eligible"]
    ).any()
)

print("PREFLIGHT PASSED")
print("Registered policy jobs: 240")


# ============================================================
# 4. FIXED DIAGNOSTIC POLICY IMPLEMENTATION
# ============================================================

def make_decisions(
    fine_risk,
    parent_risk,
    fine_mask,
    parent_mask,
    ids,
    required,
    role
):

    if role != ROLE:
        raise PermissionError(
            "Unauthorized policy execution role"
        )

    if not auth[
        "retrospective_policy_diagnostics_authorized"
    ]:
        raise PermissionError(
            "Diagnostics not authorized"
        )

    n = len(ids)

    check(
        "Policy requirement IDs unique",
        len(set(ids.tolist())) == n
    )

    for risks, mask in [

        (fine_risk, fine_mask),

        (parent_risk, parent_mask)

    ]:

        check(
            "Policy input shape",
            risks.shape == (n,)
            and mask.shape == (n,)
        )

        check(
            "Eligible risks valid",
            np.isfinite(risks[mask]).all()
            and ((risks[mask] >= 0)
                 & (risks[mask] <= 1)).all()
        )

        check(
            "Ineligible risks undefined",
            np.isnan(risks[~mask]).all()
        )

    preferred = np.full(
        n, "REVIEW", dtype="<U6"
    )

    preferred_risk = np.full(
        n, np.nan
    )

    both = fine_mask & parent_mask

    choose_fine = (
        (fine_mask & ~parent_mask)
        | (both & (fine_risk <= parent_risk))
    )

    choose_parent = (
        (parent_mask & ~fine_mask)
        | (both & (parent_risk < fine_risk))
    )

    preferred[choose_fine] = "FINE"

    preferred[choose_parent] = "PARENT"

    preferred_risk[choose_fine] = (
        fine_risk[choose_fine]
    )

    preferred_risk[choose_parent] = (
        parent_risk[choose_parent]
    )

    automated = fine_mask | parent_mask

    check(
        "Preferred action availability",
        np.array_equal(
            preferred != "REVIEW",
            automated
        )
    )

    eligible_indices = np.flatnonzero(
        automated
    )

    order = np.lexsort((
        ids[eligible_indices],
        preferred_risk[eligible_indices]
    ))

    ranking = eligible_indices[order]

    feasible = len(ranking) >= required

    retained = np.zeros(
        n, dtype=bool
    )

    actions = np.full(
        n, "REVIEW", dtype="<U6"
    )

    if feasible:

        retained[ranking[:required]] = True

        actions[retained] = preferred[retained]

    check(
        "Mandatory review preserved",
        not retained[~automated].any()
    )

    check(
        "Available FINE actions selected",
        not np.any(
            (actions == "FINE")
            & ~fine_mask
        )
    )

    check(
        "Available PARENT actions selected",
        not np.any(
            (actions == "PARENT")
            & ~parent_mask
        )
    )

    check(
        "Exact retention budget",
        int(retained.sum()) ==
        (required if feasible else 0)
    )

    return (
        feasible,
        preferred,
        preferred_risk,
        retained,
        actions
    )


def evaluate_realized_loss(
    actions,
    retained,
    fine_loss,
    parent_loss,
    feasible
):

    observed = np.full(
        len(actions), np.nan
    )

    if not feasible:
        return observed, np.nan

    fine = actions == "FINE"

    parent = actions == "PARENT"

    observed[fine] = fine_loss[fine]

    observed[parent] = parent_loss[parent]

    check(
        "Retained loss finite",
        np.isfinite(
            observed[retained]
        ).all()
    )

    check(
        "Deferred loss undefined",
        np.isnan(
            observed[~retained]
        ).all()
    )

    risk = float(
        observed[retained].mean()
    )

    check(
        "Realized risk within range",
        0 <= risk <= 1
    )

    return observed, risk


# ============================================================
# 5. EXECUTE REGISTERED DIAGNOSTICS
# ============================================================

profiles = []
decision_frames = []
results = {}

for configuration in CONFIGURATIONS:

    for fold in [1, 2, 3]:

        target = losses.loc[
            losses["configuration"].eq(configuration)
            & losses["outer_fold"].eq(fold)
        ].sort_values(
            KEYS
        ).reset_index(drop=True)

        n = len(target)

        ids = target[
            "requirementID"
        ].astype(str).to_numpy()

        fine_loss = target[
            "fine_loss"
        ].to_numpy(dtype=float)

        parent_loss = target[
            "parent_loss"
        ].to_numpy(dtype=float)

        fine_mask = as_boolean(
            target["fine_eligible"]
        )

        parent_mask = as_boolean(
            target["parent_eligible"]
        )

        risks = {}

        for model_id in [
            "AR01", "AR02", "AR03", "AR04"
        ]:

            model_scores = scores.loc[
                scores["configuration"].eq(configuration)
                & scores["outer_fold"].eq(fold)
                & scores["model_id"].eq(model_id)
            ].sort_values(
                KEYS
            ).reset_index(drop=True)

            check(
                "Model scores and supervision aligned",
                model_scores[KEYS].equals(
                    target[KEYS]
                )
            )

            mask = as_boolean(
                model_scores["eligible"]
            )

            expected_mask = (
                fine_mask
                if model_id in ["AR01", "AR03"]
                else parent_mask
            )

            check(
                "Matched action availability",
                np.array_equal(
                    mask, expected_mask
                )
            )

            risks[model_id] = model_scores[
                "predicted_action_risk"
            ].to_numpy(dtype=float)

        jobs = plan.loc[
            plan["configuration"].eq(configuration)
            & plan["outer_fold"].eq(fold)
        ]

        for job in jobs.itertuples(index=False):

            policy = job.policy

            coverage = float(job.coverage_target)

            required = math.ceil(
                Fraction(str(coverage)) * n
            )

            check(
                "Registered retention budget",
                required == int(job.required_records)
            )

            fine_id, parent_id = POLICIES[policy]

            check(
                "Registered policy model mapping",
                fine_id == job.fine_model
                and parent_id == job.parent_model
            )

            # Decision function receives predicted risks only.

            (
                feasible,
                preferred,
                preferred_risk,
                retained,
                actions

            ) = make_decisions(

                risks[fine_id],

                risks[parent_id],

                fine_mask,

                parent_mask,

                ids,

                required,

                role=ROLE

            )

            expected_feasible = (
                str(job.feasible).lower()
                in ["true", "1"]
            )

            check(
                "Registered feasibility reproduced",
                feasible == expected_feasible
            )

            # Gold-derived losses used only after decisions.

            observed, risk = evaluate_realized_loss(

                actions,

                retained,

                fine_loss,

                parent_loss,

                feasible

            )

            fine_count = int(
                (actions == "FINE").sum()
            )

            parent_count = int(
                (actions == "PARENT").sum()
            )

            review_count = int(
                (actions == "REVIEW").sum()
            )

            profile = {

                "configuration": configuration,

                "outer_fold": fold,

                "policy": policy,

                "coverage_target": coverage,

                "population_records": n,

                "required_records": required,

                "eligible_records": int(
                    (fine_mask | parent_mask).sum()
                ),

                "feasible": feasible,

                "selection_valid": feasible,

                "retained_records": (
                    required if feasible else np.nan
                ),

                "achieved_coverage": (
                    required / n
                    if feasible else np.nan
                ),

                "fine_records": (
                    fine_count if feasible else np.nan
                ),

                "parent_records": (
                    parent_count if feasible else np.nan
                ),

                "review_records": (
                    review_count if feasible else np.nan
                ),

                "realized_loss_sum": (
                    float(
                        observed[retained].sum()
                    )
                    if feasible else np.nan
                ),

                "selective_risk": risk,

                "mean_predicted_retained_risk": (
                    float(
                        preferred_risk[retained].mean()
                    )
                    if feasible else np.nan
                ),

                "evaluation_role": ROLE

            }

            profiles.append(profile)

            decisions = target[KEYS].copy()

            decisions["configuration"] = configuration
            decisions["policy"] = policy
            decisions["coverage_target"] = coverage
            decisions["selection_valid"] = feasible

            decisions["preferred_action"] = preferred

            decisions["preferred_risk"] = preferred_risk

            decisions["retained"] = retained

            decisions["final_action"] = actions

            decisions["observed_action_loss"] = observed

            decisions["evaluation_role"] = ROLE

            decisions["operational_policy_eligible"] = False

            decision_frames.append(decisions)

            results[
                (configuration, fold, coverage, policy)
            ] = {
                "profile": profile,
                "retained": retained,
                "actions": actions
            }


# ============================================================
# 6. PAIRED S04/S05 COMPARISONS
# ============================================================

comparisons = []

for configuration in CONFIGURATIONS:

    for fold in [1, 2, 3]:

        for coverage in auth[
            "exploratory_coverage_grid"
        ]:

            coverage = float(coverage)

            first = results[
                (configuration, fold, coverage, "S04")
            ]

            second = results[
                (configuration, fold, coverage, "S05")
            ]

            a = first["profile"]
            b = second["profile"]

            check(
                "Matched policy feasibility",
                a["feasible"] == b["feasible"]
            )

            feasible = a["feasible"]

            if feasible:

                retained_a = first["retained"]

                retained_b = second["retained"]

                budget = a["required_records"]

                check(
                    "Matched retention budgets",
                    retained_a.sum()
                    == retained_b.sum()
                    == budget
                )

                shared = retained_a & retained_b

                overlap = (
                    shared.sum() / budget
                )

                action_disagreement = int(
                    (
                        first["actions"][shared]
                        != second["actions"][shared]
                    ).sum()
                )

                risk_difference = (
                    b["selective_risk"]
                    - a["selective_risk"]
                )

            else:

                overlap = np.nan

                action_disagreement = np.nan

                risk_difference = np.nan

            comparisons.append({

                "configuration": configuration,

                "outer_fold": fold,

                "coverage_target": coverage,

                "feasible": feasible,

                "S04_risk": a["selective_risk"],

                "S05_risk": b["selective_risk"],

                "risk_difference_S05_minus_S04":
                    risk_difference,

                "retention_overlap": overlap,

                "shared_retained_action_disagreements":
                    action_disagreement

            })


# ============================================================
# 7. REQUIREMENT-WEIGHTED AGGREGATION
# ============================================================

profile = pd.DataFrame(profiles)

paired = pd.DataFrame(comparisons)

aggregate = []

for configuration in CONFIGURATIONS:

    for coverage in auth[
        "exploratory_coverage_grid"
    ]:

        subset = profile.loc[
            profile["configuration"].eq(configuration)
            & np.isclose(
                profile["coverage_target"],
                coverage
            )
        ]

        check(
            "Aggregate comparison population",
            len(subset) == 6
        )

        base = subset.loc[
            subset["policy"].eq("S04")
        ]

        informed = subset.loc[
            subset["policy"].eq("S05")
        ]

        feasible_folds = int(
            base["feasible"].sum()
        )

        all_feasible = feasible_folds == 3

        entry = {

            "configuration": configuration,

            "coverage_target": coverage,

            "feasible_folds": feasible_folds,

            "all_folds_feasible": all_feasible

        }

        for policy, rows in [

            ("S04", base),

            ("S05", informed)

        ]:

            if all_feasible:

                retained = rows[
                    "retained_records"
                ].sum()

                risk = (
                    rows["realized_loss_sum"].sum()
                    / retained
                )

                for action in [
                    "fine", "parent", "review"
                ]:

                    entry[
                        f"{policy}_{action}_records"
                    ] = int(
                        rows[
                            f"{action}_records"
                        ].sum()
                    )

            else:

                risk = np.nan

                for action in [
                    "fine", "parent", "review"
                ]:

                    entry[
                        f"{policy}_{action}_records"
                    ] = np.nan

            entry[f"{policy}_risk"] = risk

        entry[
            "risk_difference_S05_minus_S04"
        ] = (
            entry["S05_risk"]
            - entry["S04_risk"]
        )

        aggregate.append(entry)

aggregate = pd.DataFrame(aggregate)

primary = aggregate.loc[
    np.isclose(
        aggregate["coverage_target"], 0.8
    )
].copy()


# ============================================================
# 8. FINAL SCIENTIFIC VALIDATION
# ============================================================

decisions = pd.concat(
    decision_frames,
    ignore_index=True
)

check(
    "Expected policy evaluation count",
    len(profile) == 240
)

check(
    "Expected feasible evaluations",
    int(profile["feasible"].sum()) == 158
)

check(
    "Expected infeasible evaluations",
    int((~profile["feasible"]).sum()) == 82
)

check(
    "Infeasible risks remain undefined",
    profile.loc[
        ~profile["feasible"],
        "selective_risk"
    ].isna().all()
)

check(
    "All feasible risks finite",
    np.isfinite(
        profile.loc[
            profile["feasible"],
            "selective_risk"
        ]
    ).all()
)

check(
    "Expected paired comparisons",
    len(paired) == 120
)

check(
    "Expected feasible paired comparisons",
    int(paired["feasible"].sum()) == 79
)

check(
    "Expected diagnostic decision rows",
    len(decisions) == 205840
)

check(
    "Invalid selections explicitly identified",
    not decisions.loc[
        ~decisions["selection_valid"],
        "retained"
    ].any()
)

check(
    "No operational policy outputs",
    not decisions[
        "operational_policy_eligible"
    ].any()
)

expected_primary = {

    "B02": 0,

    "R-B01": 0,

    "R-B02": 3,

    "R-B03": 3

}

for row in primary.itertuples(index=False):

    check(
        f"{row.configuration}: primary coverage preserved",
        row.feasible_folds ==
        expected_primary[row.configuration]
    )

    if not row.all_folds_feasible:

        check(
            f"{row.configuration}: primary risk undefined",
            np.isnan(row.S04_risk)
            and np.isnan(row.S05_risk)
        )


# ============================================================
# 9. SAVE EVALUATION ARTIFACTS
# ============================================================

save_csv(
    profile,
    TABLES / "09A_fold_policy_diagnostics.csv"
)

save_csv(
    paired,
    TABLES / "09A_paired_policy_comparisons.csv"
)

save_csv(
    aggregate,
    TABLES / "09A_aggregate_risk_coverage.csv"
)

save_csv(
    primary,
    TABLES / "09A_primary_80_coverage_diagnostics.csv"
)

save_csv(
    decisions,
    METRICS /
    "09A_retrospective_policy_decisions.csv"
)


# ============================================================
# 10. GENERATE FIGURES
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

# Figure 1: risk-coverage curves.

fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 8),
    sharex=True,
    sharey=True
)

for ax, configuration in zip(
    axes.flat,
    CONFIGURATIONS
):

    rows = aggregate.loc[
        aggregate["configuration"].eq(configuration)
    ].sort_values("coverage_target")

    for policy, color in [

        ("S04", "#64748B"),

        ("S05", "#2563EB")

    ]:

        ax.plot(
            rows["coverage_target"] * 100,
            rows[f"{policy}_risk"],
            marker="o",
            color=color,
            label=policy
        )

    ax.axvline(
        80,
        color="#DC2626",
        linestyle="--",
        alpha=0.6
    )

    ax.set_title(configuration)

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1)

    ax.set_xlabel("Requested coverage (%)")
    ax.set_ylabel("Observed selective risk")

    ax.grid(alpha=0.2)
    ax.legend()

fig.suptitle(
    "Retrospective in-sample risk-coverage diagnostics"
)

fig.tight_layout()

path = (
    FIGURES /
    "09A_robustness_risk_coverage_curves.png"
)

fig.savefig(
    path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

SAVED.append(path)


# Figure 2: paired risk differences.

fig, ax = plt.subplots(
    figsize=(9, 5)
)

colors = [
    "#64748B",
    "#D97706",
    "#2563EB",
    "#16A34A"
]

for configuration, color in zip(
    CONFIGURATIONS,
    colors
):

    rows = aggregate.loc[
        aggregate["configuration"].eq(configuration)
    ].sort_values("coverage_target")

    ax.plot(
        rows["coverage_target"] * 100,
        rows["risk_difference_S05_minus_S04"],
        marker="o",
        label=configuration,
        color=color
    )

ax.axhline(
    0,
    color="black",
    linewidth=0.8
)

ax.axvline(
    80,
    color="#DC2626",
    linestyle="--",
    alpha=0.5
)

ax.set_xlabel("Requested coverage (%)")

ax.set_ylabel("Observed risk difference: S05 - S04")

ax.set_title(
    "Retrospective paired policy risk differences"
)

ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

path = (
    FIGURES /
    "09A_paired_policy_risk_differences.png"
)

fig.savefig(
    path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

SAVED.append(path)


# Figure 3: action distributions at feasible 80% coverage.

labels = []
fine_values = []
parent_values = []
review_values = []

for row in primary.itertuples(index=False):

    if not row.all_folds_feasible:
        continue

    for policy in ["S04", "S05"]:

        labels.append(
            f"{row.configuration}\n{policy}"
        )

        fine_values.append(
            getattr(row, f"{policy}_fine_records")
        )

        parent_values.append(
            getattr(row, f"{policy}_parent_records")
        )

        review_values.append(
            getattr(row, f"{policy}_review_records")
        )

fine_values = np.asarray(fine_values)

parent_values = np.asarray(parent_values)

review_values = np.asarray(review_values)

fig, ax = plt.subplots(
    figsize=(9, 5)
)

ax.bar(
    labels,
    fine_values,
    color="#2563EB",
    label="FINE"
)

ax.bar(
    labels,
    parent_values,
    bottom=fine_values,
    color="#D97706",
    label="PARENT"
)

ax.bar(
    labels,
    review_values,
    bottom=fine_values + parent_values,
    color="#CBD5E1",
    label="REVIEW"
)

ax.set_ylabel("Development requirement slots")

ax.set_title(
    "Retrospective actions at feasible 80% coverage"
)

ax.legend()

fig.tight_layout()

path = (
    FIGURES /
    "09A_primary_coverage_action_distributions.png"
)

fig.savefig(
    path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

SAVED.append(path)


# ============================================================
# 11. ARTIFACT PRESERVATION
# ============================================================

for path, expected in FROZEN_HASHES.items():

    check(
        f"Frozen artifact preserved: {relative(path)}",
        sha256(path) == expected
    )

for name, expected in VERIFIED.items():

    check(
        f"Inherited artifact preserved: {name}",
        sha256(ROOT / name) == expected
    )

check(
    "Diagnostic score input preserved",
    sha256(score_path)
    == auth["score_source_sha256"]
)

check(
    "Action supervision input preserved",
    sha256(loss_path)
    == auth["loss_source_sha256"]
)

check(
    "Frozen release manifest preserved",
    sha256(release_path) == release_hash
)

save_csv(
    CHECKS,
    TABLES / "09A_policy_diagnostic_validation_checks.csv"
)

save_json({

    "script": "09A_selective_policy_diagnostics",

    "all_validation_checks_passed": True,

    "retrospective_diagnostics_completed": True,

    "registered_evaluations": 240,

    "feasible_evaluations": 158,

    "infeasible_evaluations": 82,

    "paired_comparisons": 120,

    "feasible_paired_comparisons": 79,

    "evaluation_role": ROLE,

    "operational_policy_selection_performed": False,

    "independent_evaluation_performed": False,

    "formal_hypothesis_testing_performed": False,

    "additional_model_training_performed": False,

    "bootstrap_inference_performed": False,

    "frozen_artifacts_verified": 422,

    "frozen_artifacts_modified": False,

    "validation_checks": len(CHECKS),

    "exported_artifacts": [
        {
            "path": relative(path),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]

}, VALIDATED /
   "09A_selective_policy_diagnostics_manifest.json")


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("09A | FINAL ROBUSTNESS SELECTIVE DIAGNOSTICS SUMMARY")
print("=" * 72)

print(
    f"Inherited artifacts verified : {len(VERIFIED)}"
)

print("Frozen artifacts verified    : 422")
print("Policy evaluations           : 240")
print("Feasible evaluations         : 158")
print("Infeasible evaluations       : 82")
print("Paired comparisons           : 120")
print("Feasible paired comparisons  : 79")

print(
    f"Diagnostic decision rows     : {len(decisions)}"
)

print("Figures generated            : 3")

print(
    f"Execution seconds            : "
    f"{time.perf_counter() - START:.2f}"
)

print(
    f"Validation checks            : {len(CHECKS)}"
)

print("Failed validation checks     : 0")

print("\nPRIMARY 80% COVERAGE DIAGNOSTICS")

print(
    primary[
        [
            "configuration",
            "feasible_folds",
            "S04_risk",
            "S05_risk",
            "risk_difference_S05_minus_S04"
        ]
    ].round(6).to_string(index=False)
)

print("\nCOMMON 20% COVERAGE DIAGNOSTICS")

print(
    aggregate.loc[
        np.isclose(
            aggregate["coverage_target"], 0.2
        ),
        [
            "configuration",
            "S04_risk",
            "S05_risk",
            "risk_difference_S05_minus_S04"
        ]
    ].round(6).to_string(index=False)
)

print("\nRESEARCH STATUS")

print("Retrospective policy diagnostics: COMPLETED")
print("Matched coverage budgets        : VALIDATED")
print("Matched action availability     : PRESERVED")
print("Infeasible risk handling        : VALIDATED")
print("Diagnostic evaluation role      : IN-SAMPLE ONLY")
print("Independent improvement         : NOT ESTABLISHED")
print("Operational policy selection    : NOT PERFORMED")
print("Additional model training       : NO")
print("Primary classifier              : B02 PRESERVED")
print("Primary comparison              : S04 VS S05 PRESERVED")
print("Primary coverage target         : 80% PRESERVED")
print("Primary hypotheses H1/H2/H3      : UNTESTED")
print("Formal hypothesis testing       : BLOCKED")
print("Reserved calibration access     : BLOCKED")
print("Outer test access               : BLOCKED")
print("Frozen artifacts modified       : NO")

print("\n" + "=" * 72)
print("09A | ROBUSTNESS SELECTIVE POLICY DIAGNOSTICS COMPLETED")
print("=" * 72)
