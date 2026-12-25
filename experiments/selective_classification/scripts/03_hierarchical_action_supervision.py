from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.util
import sys
import json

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

META = [
    "outer_fold", "crossfit_fold",
    "requirementID", "projectID", "leakage_group"
]

FOLDS = {1: 860, 2: 934, 3: 779}

EXPECTED = {
    1: {"FINE": 259, "PARENT": 396},
    2: {"FINE": 192, "PARENT": 370},
    3: {"FINE": 101, "PARENT": 210}
}

COSTS = [0.25, 0.5, 0.75]

CHECKS, SAVED, VERIFIED = [], [], {}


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


def read_csv(path, **kwargs):
    return pd.read_csv(
        path,
        dtype={
            "requirementID": str,
            "projectID": str,
            "leakage_group": str
        },
        keep_default_na=False,
        **kwargs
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
    path.parent.mkdir(
        parents=True, exist_ok=True
    )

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


def save_figure(filename):
    path = F / filename

    plt.tight_layout()
    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    SAVED.append(path)


def verify_source(path):
    relative = str(path.relative_to(ROOT))

    check(
        f"Verified source: {relative}",
        relative in VERIFIED
        and sha256(path) == VERIFIED[relative]
    )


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
print("03 | HIERARCHICAL LOSS AND ACTION SUPERVISION")
print("=" * 72)


# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

for directory in [
    BASE / "outputs/validated",
    ASSOC / "outputs/validated",
    ERROR / "outputs/validated",
    V
]:

    for path in sorted(
        directory.glob("*manifest.json")
    ):

        if directory == V and path.name.startswith("03_"):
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

            assert sha256(
                ROOT / relative
            ) == expected, relative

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
    release_hash == initial[
        "frozen_release_manifest_sha256"
    ]
)

inventory = {
    item["path"]: item["sha256"]
    for item in release["artifacts"]
}

check("Frozen artifact count", len(inventory) == 422)

for relative, expected in inventory.items():
    assert sha256(FREEZE / relative) == expected


def frozen_file(filename):

    matches = [
        relative for relative in inventory
        if Path(relative).name == filename
    ]

    check(
        f"Unique frozen file: {filename}",
        len(matches) == 1
    )

    path = FREEZE / matches[0]

    check(
        f"Frozen file integrity: {filename}",
        sha256(path) == inventory[matches[0]]
    )

    return path


# ============================================================
# 2. AUTHORIZATION AND EXACT LOSS POLICY
# ============================================================

auth_path = C / "00_phase7_authorization.json"
verify_source(auth_path)

auth = read_json(auth_path)

check(
    "Action supervision construction authorized",
    auth["development_implementation_allowed"]
    and auth["development_action_loss_construction_allowed"]
    and auth["gold_labels_allowed_for_loss_supervision"]
)

check(
    "Action-risk training remains blocked",
    not auth["action_risk_model_fitting_allowed"]
)

check(
    "Gold operational features prohibited",
    not auth["gold_labels_allowed_as_operational_features"]
    and not auth["gold_defects_allowed_as_operational_features"]
)

check(
    "Reserved evaluation remains blocked",
    not auth["outer_test_access_allowed"]
    and not auth["reserved_calibration_access_allowed"]
    and not auth["formal_hypothesis_testing_allowed"]
)

previous = read_json(
    V / "02_coverage_feasibility_manifest.json"
)

check(
    "Coverage feasibility assessed",
    previous["coverage_feasibility_assessed"]
)

check(
    "Primary coverage target unchanged",
    not previous["primary_coverage_target_changed"]
    and auth["primary_coverage_target"] == 0.8
)

policy = read_json(
    frozen_file("08_hierarchical_loss_policy.json")
)

amendment = read_json(
    frozen_file("11A_integration_protocol_amendments.json")
)

check(
    "Frozen exact-match cost",
    policy["exact_child_match_cost"] == 0
)

check(
    "Frozen backoff cost",
    policy["correct_parent_backoff_cost"] == 0.5
)

check(
    "Frozen unmatched costs",
    policy["unmatched_gold_child_cost"] == 1
    and policy["unmatched_prediction_cost"] == 1
)

check(
    "Frozen sensitivity costs",
    policy["backoff_cost_sensitivity"] == COSTS
)

check(
    "Frozen loss bounds",
    policy["loss_range"] == [0.0, 1.0]
)

check(
    "Amendment preserves loss",
    amendment["hierarchical_loss_unchanged"]
    and amendment["primary_coverage_unchanged"] == 0.8
    and amendment["primary_comparison"] == ["S04", "S05"]
)

check(
    "Ineligible action NaN policy recovered",
    amendment["missing_value_policy"]
    == "NaN permitted for unavailable or ineligible action scores and losses only"
)


# ============================================================
# 3. LOAD ORIGINAL FROZEN UTILITIES
# ============================================================

loss_path = frozen_file(
    "dshc_evaluation_metrics.py"
)

candidate_path = frozen_file(
    "dshc_selective_policy_v2.py"
)

# Prevent Python from writing __pycache__ files
# into the frozen release.

sys.dont_write_bytecode = True


def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module


sys.path.insert(0, str(loss_path.parent))

metrics = load_module(
    "dshc_evaluation_metrics",
    loss_path
)

selective = load_module(
    "dshc_selective_policy_v2",
    candidate_path
)

loss_function = metrics.hierarchical_decision_loss

check(
    "Frozen loss function callable",
    callable(loss_function)
)

check(
    "Amended candidate function callable",
    callable(selective.construct_action_candidates)
)

taxonomy = read_json(
    frozen_file("03_hierarchical_taxonomy.json")
)

parents = taxonomy["parent_labels"]
children = taxonomy["child_labels"]

parent_targets = taxonomy["parent_target_columns"]
child_targets = taxonomy["child_target_columns"]

child_to_parent = taxonomy["child_to_parent"]

parent_set = set(parents)
child_set = set(children)

check(
    "Taxonomy dimensions preserved",
    len(parents) == 9
    and len(children) == 40
)

check(
    "Valid taxonomy mapping",
    set(child_to_parent) == child_set
    and set(child_to_parent.values()) <= parent_set
)


def hierarchical_loss(gold, predicted, cost=0.5):

    value = loss_function(
        set(gold),
        set(predicted),
        child_to_parent,
        backoff_cost=cost
    )

    # Support a scalar return or an explicitly named
    # loss field. Reject unknown return structures.

    if isinstance(value, dict):

        keys = [
            k for k in [
                "loss",
                "hierarchical_loss",
                "decision_loss"
            ]
            if k in value
        ]

        if len(keys) != 1:
            raise TypeError(
                f"Unknown loss return format: {value}"
            )

        value = value[keys[0]]

    value = float(value)

    if not np.isfinite(value):
        raise ValueError("Nonfinite hierarchical loss")

    if not 0 <= value <= 1:
        raise ValueError("Loss outside frozen bounds")

    return value


# ============================================================
# 4. INDEPENDENT SYNTHETIC LOSS RECONCILIATION
# ============================================================

# This reference calculation is used only for validation.
# Actual supervision uses the original frozen utility.

def reference_loss(gold, prediction, cost):

    gold = set(gold)
    prediction = set(prediction)

    predicted_children = prediction & child_set

    ancestors = {
        child_to_parent[c]
        for c in predicted_children
    }

    prediction = prediction - ancestors

    if not prediction:
        return 1.0

    exact = gold & prediction

    remaining_gold = gold - exact
    remaining_pred = prediction - exact

    backoff_matches = 0

    for parent in sorted(
        remaining_pred & parent_set
    ):

        matches = sorted([
            child for child in remaining_gold
            if child_to_parent[child] == parent
        ])

        if matches:

            remaining_gold.remove(matches[0])
            remaining_pred.remove(parent)
            backoff_matches += 1

    numerator = (
        len(remaining_gold)
        + len(remaining_pred)
        + cost * backoff_matches
    )

    denominator = (
        len(gold)
        + len(prediction)
        - len(exact)
        - backoff_matches
    )

    if denominator == 0:
        raise ValueError("Unexpected empty denominator")

    return numerator / denominator


child = children[0]
ancestor = child_to_parent[child]

other_child = next(
    c for c in children if c != child
)

siblings = [
    c for c in children
    if c != child
    and child_to_parent[c] == ancestor
]

if not siblings:

    for candidate in children:

        siblings = [
            c for c in children
            if c != candidate
            and child_to_parent[c]
                == child_to_parent[candidate]
        ]

        if siblings:
            child = candidate
            ancestor = child_to_parent[child]
            other_child = next(
                c for c in children if c != child
            )
            break

check(
    "Sibling labels available for omission testing",
    len(siblings) > 0
)

sibling = siblings[0]

other_parent = next(
    p for p in parents if p != ancestor
)

cases = [
    ("Exact child", {child}, {child}),
    ("Correct parent", {child}, {ancestor}),
    ("Incorrect child", {child}, {other_child}),
    ("Incorrect parent", {child}, {other_parent}),
    ("Empty prediction", {child}, set()),
    (
        "Redundant ancestor",
        {child},
        {child, ancestor}
    ),
    (
        "Omitted sibling",
        {child, sibling},
        {child}
    ),
    (
        "One parent for two gold children",
        {child, sibling},
        {ancestor}
    ),
    (
        "Correct child with extra parent",
        {child},
        {child, other_parent}
    ),
    (
        "Multiple exact children",
        {child, sibling},
        {child, sibling}
    )
]

synthetic = []

for name, gold, prediction in cases:

    for cost in COSTS:

        observed = hierarchical_loss(
            gold, prediction, cost
        )

        expected = reference_loss(
            gold, prediction, cost
        )

        check(
            f"Synthetic loss/{name}/{cost}",
            np.isclose(
                observed, expected,
                atol=1e-12, rtol=0
            )
        )

        synthetic.append({
            "case": name,
            "backoff_cost": cost,
            "gold_children": json.dumps(sorted(gold)),
            "predicted_labels":
                json.dumps(sorted(prediction)),
            "expected_loss": expected,
            "frozen_utility_loss": observed,
            "status": "PASS"
        })

check(
    "Correct parent receives partial credit",
    hierarchical_loss(
        {child}, {ancestor}
    ) == 0.5
)

check(
    "Parent cannot match two gold children",
    np.isclose(
        hierarchical_loss(
            {child, sibling}, {ancestor}
        ),
        0.75
    )
)

save_csv(
    T / "03_synthetic_hierarchical_loss_validation.csv",
    synthetic
)


# ============================================================
# 5. DEVELOPMENT ACTION-LOSS SUPERVISION
# ============================================================

profiles = []
matched_profiles = []
all_frames = []

for fold, expected in FOLDS.items():

    candidate_file = (
        V / f"fold_{fold}"
        / "01_hierarchical_candidates.csv"
    )

    gold_file = (
        BASE / "outputs/metrics/integrated"
        / f"fold_{fold}"
        / "06_traditional_gold_outcomes.csv"
    )

    verify_source(candidate_file)
    verify_source(gold_file)

    candidates = read_csv(candidate_file)

    # Load only the metadata and classification gold labels.
    # No gold defect annotations are loaded here.

    gold = read_csv(
        gold_file,
        usecols=META + parent_targets + child_targets
    )

    check(
        f"Fold {fold}: unique gold population",
        len(gold) == expected
        and gold["requirementID"].is_unique
        and candidates["requirementID"].is_unique
        and len(candidates) == expected
        and set(gold["requirementID"])
            == set(candidates["requirementID"])
    )

    gold = (
        gold[META + parent_targets + child_targets]
        .copy()
        .set_index("requirementID")
        .loc[candidates["requirementID"]]
        .reset_index()
    )

    check(
        f"Fold {fold}: metadata alignment",
        candidates[META].equals(gold[META])
    )

    check(
        f"Fold {fold}: development scope",
        candidates["candidate_role"]
        .eq("DEVELOPMENT_OOF").all()
        and candidates["outer_fold"].eq(fold).all()
    )

    gold_child_matrix = gold[
        child_targets
    ].to_numpy(dtype=float)

    gold_parent_matrix = gold[
        parent_targets
    ].to_numpy(dtype=float)

    check(
        f"Fold {fold}: binary gold labels",
        np.isin(gold_child_matrix, [0, 1]).all()
        and np.isin(gold_parent_matrix, [0, 1]).all()
    )

    check(
        f"Fold {fold}: nonempty gold child sets",
        (gold_child_matrix.sum(axis=1) > 0).all()
    )

    fine_mask = boolean_column(
        candidates["fine_eligible"]
    )

    parent_mask = boolean_column(
        candidates["parent_eligible"]
    )

    rows = []

    for i, candidate in enumerate(
        candidates.to_dict("records")
    ):

        gold_children = {
            label
            for label, value in zip(
                children, gold_child_matrix[i]
            )
            if value == 1
        }

        gold_parents = {
            label
            for label, value in zip(
                parents, gold_parent_matrix[i]
            )
            if value == 1
        }

        check(
            f"Fold {fold}/row {i}: gold taxonomy consistency",
            {
                child_to_parent[c]
                for c in gold_children
            } <= gold_parents
        )

        fine = set(
            json.loads(candidate["fine_candidate"])
        )

        parent = set(
            json.loads(candidate["parent_candidate"])
        )

        raw_children = set(
            json.loads(
                candidate["raw_predicted_children"]
            )
        )

        raw_parents = set(
            json.loads(
                candidate["raw_predicted_parents"]
            )
        )

        ancestors = {
            child_to_parent[c]
            for c in raw_children
        }

        check(
            f"Fold {fold}/row {i}: candidate consistency",
            fine == raw_children | (
                raw_parents - ancestors
            )
            and parent == raw_parents | ancestors
            and bool(fine & child_set)
                == bool(fine_mask.iloc[i])
            and bool(parent)
                == bool(parent_mask.iloc[i])
        )

        row = {
            key: candidate[key]
            for key in META
        }

        row.update({
            "fine_eligible": bool(fine_mask.iloc[i]),
            "parent_eligible": bool(parent_mask.iloc[i]),
            "gold_child_cardinality": len(gold_children),
            "supervision_role":
                "DEVELOPMENT_OOF_ACTION_LOSS",
            "evaluation_eligible": False
        })

        for action, prediction, eligible in [
            ("fine", fine, fine_mask.iloc[i]),
            ("parent", parent, parent_mask.iloc[i])
        ]:

            for cost in COSTS:

                suffix = {
                    0.25: "_cost025",
                    0.5: "",
                    0.75: "_cost075"
                }[cost]

                column = (
                    f"realized_{action}_loss{suffix}"
                )

                if not eligible:

                    row[column] = np.nan
                    continue

                value = hierarchical_loss(
                    gold_children,
                    prediction,
                    cost
                )

                reference = reference_loss(
                    gold_children,
                    prediction,
                    cost
                )

                check(
                    f"Fold {fold}/row {i}/{action}/{cost}: loss reconciliation",
                    np.isclose(
                        value, reference,
                        atol=1e-12,
                        rtol=0
                    )
                )

                row[column] = value

        rows.append(row)

    supervision = pd.DataFrame(rows)

    for action in ["FINE", "PARENT"]:

        lower = action.lower()

        eligible = supervision[
            f"{lower}_eligible"
        ]

        losses = supervision[
            f"realized_{lower}_loss"
        ]

        valid = losses.loc[eligible]

        check(
            f"Fold {fold}/{action}: expected support",
            len(valid) == EXPECTED[fold][action]
        )

        check(
            f"Fold {fold}/{action}: eligible losses finite",
            np.isfinite(valid).all()
            and valid.between(0, 1).all()
        )

        check(
            f"Fold {fold}/{action}: unavailable losses are NaN",
            losses.loc[~eligible].isna().all()
        )

        for suffix in ["_cost025", "_cost075"]:

            sensitivity = supervision[
                f"realized_{lower}_loss{suffix}"
            ]

            check(
                f"Fold {fold}/{action}{suffix}: sensitivity validity",
                np.isfinite(
                    sensitivity.loc[eligible]
                ).all()
                and sensitivity.loc[eligible]
                    .between(0, 1).all()
                and sensitivity.loc[~eligible]
                    .isna().all()
            )

        low = supervision[
            f"realized_{lower}_loss_cost025"
        ].loc[eligible]

        high = supervision[
            f"realized_{lower}_loss_cost075"
        ].loc[eligible]

        check(
            f"Fold {fold}/{action}: sensitivity monotonicity",
            (low <= valid + 1e-12).all()
            and (valid <= high + 1e-12).all()
        )

        subset = supervision.loc[eligible]

        profiles.append({
            "outer_fold": fold,
            "action": action,
            "eligible_records": len(valid),

            "eligible_components":
                subset["leakage_group"].nunique(),

            "mean_loss": float(valid.mean()),
            "median_loss": float(valid.median()),
            "loss_std": float(valid.std(ddof=0)),
            "minimum_loss": float(valid.min()),
            "maximum_loss": float(valid.max()),
            "unique_loss_values": int(valid.nunique()),

            "zero_loss_records":
                int(valid.eq(0).sum()),

            "full_loss_records":
                int(valid.eq(1).sum()),

            "mean_loss_cost025": float(low.mean()),
            "mean_loss_cost075": float(high.mean()),

            "constant_supervision":
                bool(valid.nunique() == 1),

            "evaluation_eligible": False
        })

    # Matched comparison only where both actions exist.

    both = supervision.loc[
        supervision["fine_eligible"]
        & supervision["parent_eligible"]
    ].copy()

    difference = (
        both["realized_fine_loss"]
        - both["realized_parent_loss"]
    )

    tolerance = 1e-12

    parent_better = difference > tolerance
    fine_better = difference < -tolerance
    tied = np.abs(difference) <= tolerance

    check(
        f"Fold {fold}: matched loss comparison reconciled",
        int(parent_better.sum())
        + int(fine_better.sum())
        + int(tied.sum()) == len(both)
    )

    matched_profiles.append({
        "outer_fold": fold,
        "both_eligible_records": len(both),

        "mean_fine_loss": float(
            both["realized_fine_loss"].mean()
        ),

        "mean_parent_loss": float(
            both["realized_parent_loss"].mean()
        ),

        "mean_fine_minus_parent_loss":
            float(difference.mean()),

        "parent_better_records":
            int(parent_better.sum()),

        "fine_better_records":
            int(fine_better.sum()),

        "equal_loss_records":
            int(tied.sum()),

        "mean_hindsight_minimum_loss": float(
            both[[
                "realized_fine_loss",
                "realized_parent_loss"
            ]].min(axis=1).mean()
        ),

        "diagnostic_only": True
    })

    save_csv(
        V / f"fold_{fold}"
        / "03_action_loss_supervision.csv",
        supervision
    )

    all_frames.append(supervision)


# ============================================================
# 6. OUTPUT RECONCILIATION
# ============================================================

profiles = pd.DataFrame(profiles)
matched = pd.DataFrame(matched_profiles)

supervision = pd.concat(
    all_frames,
    ignore_index=True
)

fine_count = int(
    supervision["realized_fine_loss"].notna().sum()
)

parent_count = int(
    supervision["realized_parent_loss"].notna().sum()
)

total_targets = fine_count + parent_count

check(
    "Development supervision population",
    len(supervision) == 2573
)

check(
    "Unique outer-fold supervision slots",
    not supervision.duplicated([
        "outer_fold", "requirementID"
    ]).any()
)

check("FINE supervision count", fine_count == 552)

check("PARENT supervision count", parent_count == 976)

check(
    "Total eligible action targets",
    total_targets == 1528
)

check(
    "Six action supervision profiles",
    len(profiles) == 6
)

check(
    "Three matched action profiles",
    len(matched) == 3
    and matched["both_eligible_records"].sum() == 552
)

check(
    "No independent evaluation claims",
    not supervision["evaluation_eligible"].any()
)

save_csv(
    T / "03_action_loss_profiles.csv",
    profiles
)

save_csv(
    T / "03_matched_action_loss_diagnostics.csv",
    matched
)

save_csv(
    T / "03_action_loss_sensitivity_profiles.csv",
    profiles[[
        "outer_fold",
        "action",
        "mean_loss_cost025",
        "mean_loss",
        "mean_loss_cost075"
    ]]
)


# ============================================================
# 7. DIAGNOSTIC FIGURES
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

positions = np.arange(3)
labels = ["Fold 1", "Fold 2", "Fold 3"]

# Figure 1: Realized action loss distributions.

fig, axes = plt.subplots(
    1, 3, figsize=(12, 4)
)

for ax, fold in zip(axes, FOLDS):

    part = supervision.loc[
        supervision["outer_fold"].eq(fold)
    ]

    ax.boxplot(
        [
            part["realized_fine_loss"].dropna(),
            part["realized_parent_loss"].dropna()
        ],
        tick_labels=["FINE", "PARENT"]
    )

    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("Realized hierarchical loss")
    ax.set_title(f"Fold {fold}")

fig.suptitle(
    "Development Action-Loss Distributions"
)

save_figure(
    "03_action_loss_distributions.png"
)


# Figure 2: Matched action loss.

plt.figure(figsize=(9, 5))

plt.bar(
    positions - 0.18,
    matched["mean_fine_loss"],
    width=0.36,
    label="FINE"
)

plt.bar(
    positions + 0.18,
    matched["mean_parent_loss"],
    width=0.36,
    label="PARENT"
)

plt.xticks(positions, labels)
plt.ylim(0, 1)
plt.ylabel("Mean realized loss")
plt.title("Matched Development Action-Loss Comparison")
plt.legend()

save_figure(
    "03_matched_action_loss_comparison.png"
)


# Figure 3: Action preference in hindsight.

counts = matched["both_eligible_records"]

fine_pct = (
    matched["fine_better_records"] / counts * 100
)

parent_pct = (
    matched["parent_better_records"] / counts * 100
)

tie_pct = (
    matched["equal_loss_records"] / counts * 100
)

plt.figure(figsize=(9, 5))

plt.bar(
    labels,
    fine_pct,
    label="FINE lower loss",
    color="#29966B"
)

plt.bar(
    labels,
    parent_pct,
    bottom=fine_pct,
    label="PARENT lower loss",
    color="#6489B5"
)

plt.bar(
    labels,
    tie_pct,
    bottom=fine_pct + parent_pct,
    label="Equal loss",
    color="#B0B0B0"
)

plt.ylim(0, 100)
plt.ylabel("Matched eligible records (%)")
plt.title("Hindsight Action-Loss Preference")
plt.legend()

save_figure(
    "03_hindsight_action_preferences.png"
)


# Figure 4: Backoff-cost sensitivity.

fig, axes = plt.subplots(
    1, 3, figsize=(12, 4)
)

for ax, fold in zip(axes, FOLDS):

    for action in ["FINE", "PARENT"]:

        row = profiles.loc[
            profiles["outer_fold"].eq(fold)
            & profiles["action"].eq(action)
        ].iloc[0]

        ax.plot(
            COSTS,
            [
                row["mean_loss_cost025"],
                row["mean_loss"],
                row["mean_loss_cost075"]
            ],
            marker="o",
            label=action
        )

    ax.set_ylim(0, 1)
    ax.set_xticks(COSTS)
    ax.set_xlabel("Parent backoff cost")
    ax.set_ylabel("Mean realized loss")
    ax.set_title(f"Fold {fold}")
    ax.legend()

fig.suptitle("Hierarchical Loss Cost Sensitivity")

save_figure(
    "03_backoff_cost_sensitivity.png"
)


# ============================================================
# 8. SUPERVISION CONTRACT
# ============================================================

save_json(
    C / "03_action_supervision_contract.json",
    {
        "research_name": "DSHC",
        "research_question": "RQ3",
        "primary_classifier": "B02",
        "primary_comparison": ["S04", "S05"],
        "primary_coverage_target": 0.8,

        "loss_utility": str(
            loss_path.relative_to(FREEZE)
        ),

        "loss_utility_sha256": sha256(loss_path),

        "loss_metric_status": policy["status"],

        "formal_metric_properties_established":
            policy["formal_metric_properties_established"],

        "primary_backoff_cost": 0.5,
        "sensitivity_backoff_costs": [0.25, 0.75],

        "action_targets": {
            "FINE": "realized_fine_loss",
            "PARENT": "realized_parent_loss"
        },

        "sensitivity_targets_used_for_primary_fitting":
            False,

        "ineligible_action_loss": "NaN",

        "gold_labels_used_for_supervision": True,
        "gold_labels_used_as_operational_features": False,
        "gold_defect_annotations_loaded": False,

        "supervision_stored_separately": True,

        "frozen_loss_utility_reconciliation_completed":
            True,

        "frozen_candidate_utility_loaded": True,

        "frozen_candidate_utility_reconciliation_completed":
            False,

        "action_risk_specification_reconciliation_pending":
            True,

        "hindsight_preferences_operationally_eligible":
            False,

        "action_risk_training_authorized": False,
        "action_risk_training_performed": False,

        "independent_evaluation_performed": False,
        "formal_hypothesis_testing_performed": False,
        "outer_test_access": False,
        "reserved_calibration_access": False
    }
)


# ============================================================
# 9. ARTIFACT PRESERVATION
# ============================================================

for relative, expected in VERIFIED.items():
    assert sha256(ROOT / relative) == expected

for relative, expected in inventory.items():
    assert sha256(FREEZE / relative) == expected

check(
    "Frozen release preserved",
    sha256(release_path) == release_hash
)

check("Inherited artifacts preserved", True)

check(
    "Four diagnostic figures",
    sum(p.suffix == ".png" for p in SAVED) == 4
)

save_csv(
    T / "03_action_supervision_validation_checks.csv",
    CHECKS
)


# ============================================================
# 10. COMPACT REPORT AND MANIFEST
# ============================================================

display = profiles[[
    "outer_fold",
    "action",
    "eligible_records",
    "mean_loss",
    "loss_std",
    "unique_loss_values"
]]

matched_display = matched[[
    "outer_fold",
    "fine_better_records",
    "parent_better_records",
    "equal_loss_records"
]]

report = f"""
========================================================================
03 | FINAL ACTION SUPERVISION SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Synthetic loss comparisons   : {len(synthetic)}
Development supervision slots: {len(supervision)}
FINE loss targets            : {fine_count}
PARENT loss targets          : {parent_count}
Total eligible loss targets  : {total_targets}
Matched action slots         : 552
Backoff cost configurations  : 3
Figures generated            : 4
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

ACTION LOSS PROFILES
{display.round(5).to_string(index=False)}

MATCHED HINDSIGHT COMPARISONS
{matched_display.to_string(index=False)}

RESEARCH STATUS
Frozen loss reconciliation   : COMPLETED
Action-loss supervision      : CONSTRUCTED
Ineligible action losses     : NaN VALIDATED
Backoff cost sensitivity     : VALIDATED
Gold operational inputs      : NONE
Frozen candidate reconciliation: PENDING
Action-risk specification    : PENDING
Action-risk training         : BLOCKED
Primary hypothesis H3        : UNTESTED
Independent evaluation       : NOT PERFORMED
Reserved calibration access  : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

report_path = (
    OUT / "reports/03_action_supervision_report.txt"
)

report_path.write_text(report)
SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 7,
    "script": "03",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,

    "synthetic_loss_comparisons": len(synthetic),
    "development_supervision_slots": len(supervision),

    "fine_loss_targets": fine_count,
    "parent_loss_targets": parent_count,
    "total_eligible_action_loss_targets": total_targets,
    "matched_action_slots": 552,

    "action_supervision_profiles": len(profiles),
    "backoff_cost_configurations": len(COSTS),
    "figures_generated": 4,

    "frozen_loss_utility_reconciliation_completed": True,
    "frozen_candidate_utility_reconciliation_completed":
        False,

    "action_loss_supervision_constructed": True,
    "ineligible_action_loss_policy_validated": True,
    "backoff_cost_sensitivity_validated": True,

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
    V / "03_action_supervision_manifest.json",
    manifest
)

print(report)
