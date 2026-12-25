from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sys
import math
import importlib.util

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Prevent Python from writing bytecode into the frozen release.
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
R = OUT / "reports"

FREEZE = (
    ROOT
    / "dataset/preparation/outputs/frozen/DSHC_v1"
)

CHECKS, VERIFIED, SAVED = [], {}, []

CONFIGURATIONS = [
    "B02",
    "R-B01",
    "R-B02",
    "R-B03"
]

PRIMARY_COVERAGE = 0.80

MANIFEST_PATH = (
    V / "04_robustness_candidate_coverage_manifest.json"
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

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1048576),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    SAVED.append(path)


def save_csv(path, data):

    pd.DataFrame(data).to_csv(
        path,
        index=False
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


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 8 | ABLATION AND ROBUSTNESS EVALUATION")
print("04 | ROBUSTNESS CANDIDATE AND COVERAGE EVALUATION")
print("=" * 72)

check(
    "Candidate coverage has not previously completed",
    not MANIFEST_PATH.exists()
)


# ============================================================
# 1. INHERITED ARTIFACT INTEGRITY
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
            )
            is True
        )

        exported = manifest["exported_artifacts"]

        if isinstance(exported, dict):

            entries = exported.items()

        else:

            entries = [
                (
                    item["path"],
                    item["sha256"]
                )
                for item in exported
            ]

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
    V / "03E_full_traditional_robustness_manifest.json"
)

check(
    "Full traditional robustness completed",
    previous["full_traditional_robustness_completed"]
    and previous["all_validation_checks_passed"]
    and previous["B02_reference_reproduced"]
)

check(
    "Original research configuration preserved",
    not previous["primary_classifier_changed"]
    and not previous["primary_threshold_changed"]
    and not previous["primary_coverage_target_changed"]
)

release_path = (
    FREEZE / "DSHC_v1_release_manifest.json"
)

release = read_json(release_path)

release_hash = sha256(release_path)

check(
    "Frozen release preserved",

    release_hash
    == previous["frozen_release_manifest_sha256"]
)

inventory = {
    artifact["path"]: artifact["sha256"]
    for artifact in release["artifacts"]
}

check(
    "Frozen artifact inventory",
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
        f"Unique frozen source: {filename}",
        len(matches) == 1
    )

    return FREEZE / matches[0]


# ============================================================
# 2. RECOVER FROZEN TAXONOMY
# ============================================================

taxonomy = read_json(
    frozen_file(
        "03_hierarchical_taxonomy.json"
    )
)

PARENTS = taxonomy["parent_labels"]
CHILDREN = taxonomy["child_labels"]

PARENT_TARGETS = taxonomy[
    "parent_target_columns"
]

CHILD_TARGETS = taxonomy[
    "child_target_columns"
]

TARGETS = PARENT_TARGETS + CHILD_TARGETS

check(
    "Frozen taxonomy dimensions",
    len(PARENTS) == 9
    and len(CHILDREN) == 40
    and len(TARGETS) == 49
)

parent_universe = set(PARENTS)
child_universe = set(CHILDREN)

mapping_candidates = []


def recover_mapping(value):

    if isinstance(value, dict):

        # Direct child-to-parent mapping.

        if child_universe <= set(value):

            mapping = {
                child: value[child]
                for child in CHILDREN
            }

            if all(
                isinstance(parent, str)
                and parent in parent_universe
                for parent in mapping.values()
            ):

                mapping_candidates.append(mapping)

        # Parent-to-children mapping.

        if parent_universe <= set(value):

            mapping = {}
            valid = True

            for parent in PARENTS:

                children = value[parent]

                if not isinstance(children, list):

                    valid = False
                    break

                for child in children:

                    if (
                        not isinstance(child, str)
                        or child not in child_universe
                        or child in mapping
                    ):

                        valid = False
                        break

                    mapping[child] = parent

            if valid and set(mapping) == child_universe:

                mapping_candidates.append(mapping)

        for nested in value.values():
            recover_mapping(nested)

    elif isinstance(value, list):

        # Explicit taxonomy edge records.

        if value and all(
            isinstance(item, dict)
            for item in value
        ):

            for child_key, parent_key in [
                ("child", "parent"),
                ("child_label", "parent_label")
            ]:

                mapping = {}
                valid = True

                for edge in value:

                    child = edge.get(child_key)
                    parent = edge.get(parent_key)

                    if (
                        isinstance(child, str)
                        and child in child_universe
                        and isinstance(parent, str)
                        and parent in parent_universe
                    ):

                        if (
                            child in mapping
                            and mapping[child] != parent
                        ):
                            valid = False

                        mapping[child] = parent

                if (
                    valid
                    and set(mapping) == child_universe
                ):

                    mapping_candidates.append(mapping)

        for nested in value:
            recover_mapping(nested)


recover_mapping(taxonomy)

unique_mappings = {
    json.dumps(mapping, sort_keys=True)
    for mapping in mapping_candidates
}

check(
    "Unique explicit frozen child-to-parent mapping",
    len(unique_mappings) == 1
)

child_to_parent = json.loads(
    next(iter(unique_mappings))
)

check(
    "All child categories have a registered parent",
    set(child_to_parent) == child_universe
    and set(child_to_parent.values())
    <= parent_universe
)


# ============================================================
# 3. RECOVER FROZEN CANDIDATE UTILITY
# ============================================================

utility_path = frozen_file(
    "dshc_selective_policy_v2.py"
)

sys.path.insert(
    0,
    str(utility_path.parent)
)

spec = importlib.util.spec_from_file_location(
    "dshc_frozen_robustness_candidates",
    utility_path
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

construct_candidates = (
    module.construct_action_candidates
)

# Validate the frozen parent-only contract.

example = construct_candidates(
    [PARENTS[0]],
    [],
    child_to_parent
)

check(
    "Parent-only candidate cannot support FINE",
    not example["FINE"]
    and bool(example["PARENT"])
)

example = construct_candidates(
    [],
    [CHILDREN[0]],
    child_to_parent
)

check(
    "Child candidate supports both actions",
    CHILDREN[0] in example["FINE"]
    and child_to_parent[CHILDREN[0]]
    in example["PARENT"]
)

example = construct_candidates(
    [],
    [],
    child_to_parent
)

check(
    "Empty predictions require REVIEW",
    not example["FINE"]
    and not example["PARENT"]
)


# ============================================================
# 4. LOAD OPERATIONAL ROBUSTNESS PREDICTIONS
# ============================================================

predictions = pd.read_csv(
    verified_file(
        P / "03E_traditional_robustness_oof_predictions.csv"
    ),
    dtype={
        "requirementID": str,
        "projectID": str,
        "leakage_group": str
    }
)

reference = pd.read_csv(
    verified_file(
        T / "03E_outer_development_profiles.csv"
    )
)

slots = pd.read_csv(
    frozen_file(
        "06_primary_oof_prediction_slots.csv"
    ),
    dtype={"requirementID": str}
)

check(
    "Complete robustness prediction population",
    len(predictions) == 10292
)

check(
    "Four registered configurations",
    set(predictions["configuration"])
    == set(CONFIGURATIONS)
)

check(
    "No gold labels in operational inputs",

    not any(
        column.startswith("gold__")
        for column in predictions.columns
    )
)

check(
    "Robustness predictions remain isolated",

    not predictions[
        "primary_integration_eligible"
    ].any()

    and not predictions[
        "confirmatory_evaluation_eligible"
    ].any()
)

slot_keys = [
    "outer_fold",
    "crossfit_fold",
    "requirementID"
]

expected_slots = set(
    slots[slot_keys].itertuples(
        index=False,
        name=None
    )
)

probability_columns = [
    f"prob__{target}"
    for target in TARGETS
]

prediction_columns = [
    f"pred__{target}"
    for target in TARGETS
]

for configuration in CONFIGURATIONS:

    subset = predictions.loc[
        predictions["configuration"].eq(
            configuration
        )
    ]

    check(
        f"{configuration}: frozen-slot alignment",

        len(subset) == 2573

        and set(
            subset[slot_keys].itertuples(
                index=False,
                name=None
            )
        ) == expected_slots
    )

check(
    "Unique configuration-level OOF slots",

    not predictions.duplicated(
        [
            "configuration",
            "outer_fold",
            "requirementID"
        ]
    ).any()
)

probabilities = predictions[
    probability_columns
].to_numpy(dtype=float)

decisions = predictions[
    prediction_columns
].to_numpy()

thresholds = predictions[
    "threshold"
].to_numpy(dtype=float)

check(
    "Valid prediction probabilities",
    np.isfinite(probabilities).all()
    and (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()
)

check(
    "Valid binary decisions",
    np.isin(decisions, [0, 1]).all()
)

check(
    "Threshold decisions reproduced",

    np.array_equal(
        decisions,
        (
            probabilities
            >= thresholds[:, None]
        ).astype(int)
    )
)

check(
    "Original fixed threshold preserved",

    predictions.loc[
        predictions["configuration"].isin(
            ["B02", "R-B01"]
        ),
        "threshold"
    ].eq(0.5).all()
)


# ============================================================
# 5. CONSTRUCT HIERARCHICAL CANDIDATES
# ============================================================

metadata_columns = [
    "outer_fold",
    "crossfit_fold",
    "requirementID",
    "projectID",
    "leakage_group",
    "configuration",
    "threshold"
]

metadata = predictions[
    metadata_columns
].to_dict("records")

candidate_rows = []

for i, row in enumerate(metadata):

    parents = {
        label

        for label, value in zip(
            PARENTS,
            decisions[i, :9]
        )

        if value == 1
    }

    children = {
        label

        for label, value in zip(
            CHILDREN,
            decisions[i, 9:]
        )

        if value == 1
    }

    result = construct_candidates(
        parents,
        children,
        child_to_parent
    )

    fine = set(result["FINE"])
    parent = set(result["PARENT"])

    fine_eligible = bool(fine)
    parent_eligible = bool(parent)

    expected_parent = parents | {
        child_to_parent[child]
        for child in children
    }

    expected_fine = (
        children
        | (
            parents
            - {
                child_to_parent[child]
                for child in children
            }
        )
        if children
        else set()
    )

    context = (
        f"{row['configuration']}/"
        f"{row['outer_fold']}/"
        f"{row['requirementID']}"
    )

    check(
        f"Frozen FINE candidate: {context}",
        fine == expected_fine
    )

    check(
        f"Frozen PARENT candidate: {context}",
        parent == expected_parent
    )

    check(
        f"Fine eligibility: {context}",

        fine_eligible == bool(children)

        and (
            not fine_eligible
            or parent_eligible
        )
    )

    check(
        f"Automated eligibility: {context}",
        parent_eligible
        == bool(parents or children)
    )

    row.update({
        "emitted_parent_labels": json.dumps(
            sorted(parents)
        ),

        "emitted_child_labels": json.dumps(
            sorted(children)
        ),

        "fine_candidate": json.dumps(
            sorted(fine)
        ),

        "parent_candidate": json.dumps(
            sorted(parent)
        ),

        "fine_eligible": fine_eligible,
        "parent_eligible": parent_eligible,

        "parent_only": (
            parent_eligible
            and not fine_eligible
        ),

        "review_only": not parent_eligible,

        "automated_eligible": parent_eligible,

        "fine_candidate_cardinality": len(fine),

        "parent_candidate_cardinality": len(parent),

        "prediction_role":
            "DEVELOPMENT_ROBUSTNESS_CANDIDATE",

        "primary_integration_eligible": False,

        "confirmatory_evaluation_eligible": False
    })

    candidate_rows.append(row)

candidates = pd.DataFrame(
    candidate_rows
)

check(
    "Complete robustness candidate population",
    len(candidates) == 10292
)


# ============================================================
# 6. COVERAGE PROFILES
# ============================================================

fold_rows = []

for (configuration, outer), frame in (
    candidates.groupby(
        ["configuration", "outer_fold"]
    )
):

    records = len(frame)

    fine = int(
        frame["fine_eligible"].sum()
    )

    automated = int(
        frame["automated_eligible"].sum()
    )

    parent_only = int(
        frame["parent_only"].sum()
    )

    review = int(
        frame["review_only"].sum()
    )

    required = math.ceil(
        PRIMARY_COVERAGE * records
    )

    check(
        "Fine/parent/review population reconciliation",
        fine + parent_only + review == records
        and automated == fine + parent_only
    )

    original = reference.loc[
        reference["configuration"].eq(configuration)
        & reference["outer_fold"].eq(outer)
    ]

    check(
        "Unique inherited coverage profile",
        len(original) == 1
    )

    original = original.iloc[0]

    check(
        "03E eligibility counts reproduced",
        fine == original["fine_eligible_records"]
        and parent_only == original["parent_only_records"]
        and review == original["review_only_records"]
        and automated
        == original["automated_eligible_records"]
    )

    fold_rows.append({
        "configuration": configuration,
        "outer_fold": int(outer),
        "records": records,

        "fine_eligible_records": fine,
        "parent_eligible_records": automated,
        "parent_only_records": parent_only,
        "review_only_records": review,

        "maximum_fine_coverage":
            fine / records,

        "maximum_automated_coverage":
            automated / records,

        "required_80_slots": required,

        "shortfall_80_slots":
            max(0, required - automated),

        "mandatory_review_rate":
            review / records,

        "coverage_80_feasible":
            automated >= required
    })

fold_profiles = pd.DataFrame(
    fold_rows
)

check(
    "Twelve configuration-fold profiles",
    len(fold_profiles) == 12
)

summary_rows = []

for configuration, frame in (
    fold_profiles.groupby("configuration")
):

    records = int(
        frame["records"].sum()
    )

    fine = int(
        frame["fine_eligible_records"].sum()
    )

    automated = int(
        frame["parent_eligible_records"].sum()
    )

    review = int(
        frame["review_only_records"].sum()
    )

    summary_rows.append({
        "configuration": configuration,
        "development_slots": records,

        "fine_eligible_slots": fine,
        "automated_eligible_slots": automated,
        "review_only_slots": review,

        "pooled_fine_coverage":
            fine / records,

        "pooled_automated_coverage":
            automated / records,

        "common_fine_ceiling":
            float(
                frame[
                    "maximum_fine_coverage"
                ].min()
            ),

        "common_automated_ceiling":
            float(
                frame[
                    "maximum_automated_coverage"
                ].min()
            ),

        "required_80_slots": int(
            frame["required_80_slots"].sum()
        ),

        "shortfall_80_slots": int(
            frame["shortfall_80_slots"].sum()
        ),

        "feasible_80_folds": int(
            frame["coverage_80_feasible"].sum()
        )
    })

summary = pd.DataFrame(
    summary_rows
)

baseline = summary.loc[
    summary["configuration"].eq("B02")
].iloc[0]

check(
    "Phase 7 original B02 eligibility reproduced",

    baseline["fine_eligible_slots"] == 552

    and baseline["automated_eligible_slots"] == 976

    and baseline["review_only_slots"] == 1597

    and baseline["shortfall_80_slots"] == 1084

    and baseline["feasible_80_folds"] == 0
)


# ============================================================
# 7. DESCRIPTIVE COVERAGE FEASIBILITY
# ============================================================

coverage_budget_rows = []

for row in fold_profiles.itertuples(index=False):

    for coverage in [
        round(i / 10, 1)
        for i in range(1, 11)
    ]:

        required = math.ceil(
            coverage * row.records
        )

        coverage_budget_rows.append({
            "configuration": row.configuration,

            "outer_fold": row.outer_fold,

            "coverage_target": coverage,

            "required_slots": required,

            "fine_only_feasible":
                row.fine_eligible_records
                >= required,

            "automated_feasible":
                row.parent_eligible_records
                >= required,

            "automated_shortfall_slots":
                max(
                    0,
                    required
                    - row.parent_eligible_records
                ),

            "research_role":
                "DESCRIPTIVE_ROBUSTNESS",

            "primary_target":
                coverage == PRIMARY_COVERAGE
        })

coverage_budgets = pd.DataFrame(
    coverage_budget_rows
)

check(
    "Complete descriptive coverage budgets",
    len(coverage_budgets) == 120
)

transitions = []

baseline_candidates = candidates.loc[
    candidates["configuration"].eq("B02"),
    slot_keys + ["automated_eligible", "fine_eligible"]
]

for configuration in CONFIGURATIONS[1:]:

    alternative = candidates.loc[
        candidates["configuration"].eq(
            configuration
        ),

        slot_keys
        + ["automated_eligible", "fine_eligible"]
    ]

    matched = baseline_candidates.merge(
        alternative,
        on=slot_keys,
        suffixes=("_B02", "_alternative"),
        validate="one_to_one"
    )

    check(
        "Complete matched candidate transitions",
        len(matched) == 2573
    )

    for outer, group in matched.groupby(
        "outer_fold"
    ):

        old = group["automated_eligible_B02"]

        new = group[
            "automated_eligible_alternative"
        ]

        transitions.append({
            "configuration": configuration,

            "outer_fold": int(outer),

            "records": len(group),

            "newly_automatable":
                int((~old & new).sum()),

            "lost_automation_eligibility":
                int((old & ~new).sum()),

            "both_automatable":
                int((old & new).sum()),

            "both_review_only":
                int((~old & ~new).sum()),

            "newly_fine_eligible": int(
                (
                    ~group["fine_eligible_B02"]

                    & group[
                        "fine_eligible_alternative"
                    ]
                ).sum()
            )
        })

transitions = pd.DataFrame(
    transitions
)

check(
    "Nine matched eligibility transition profiles",
    len(transitions) == 9
)


# ============================================================
# 8. SAVE OUTPUTS
# ============================================================

save_csv(
    P / "04_robustness_hierarchical_candidates.csv",
    candidates
)

save_csv(
    T / "04_robustness_fold_coverage_profiles.csv",
    fold_profiles
)

save_csv(
    T / "04_robustness_coverage_summary.csv",
    summary
)

save_csv(
    T / "04_robustness_coverage_budgets.csv",
    coverage_budgets
)

save_csv(
    T / "04_robustness_eligibility_transitions.csv",
    transitions
)

save_json(
    V / "04_reconciled_candidate_contract.json",
    {
        "frozen_candidate_utility":
            str(utility_path.relative_to(ROOT)),

        "frozen_candidate_utility_sha256":
            sha256(utility_path),

        "child_to_parent": child_to_parent,

        "fine_requires_child": True,

        "parent_only_predictions_allowed": True,

        "empty_predictions_require_review": True,

        "coverage_denominator":
            "ALL_EVALUATION_REQUIREMENTS",

        "primary_coverage": 0.8,

        "gold_operational_inputs": False,

        "action_risk_models_fitted": False,

        "primary_classifier_changed": False
    }
)


# ============================================================
# 9. FIGURES
# ============================================================

colors = [
    "#64748b",
    "#2563eb",
    "#0d9488",
    "#ea580c"
]

indexed = summary.set_index(
    "configuration"
).loc[CONFIGURATIONS]


# Figure 1: Overall candidate eligibility

plot = pd.DataFrame({
    "FINE eligible":
        indexed["fine_eligible_slots"],

    "PARENT only":
        indexed["automated_eligible_slots"]
        - indexed["fine_eligible_slots"],

    "REVIEW only":
        indexed["review_only_slots"]
})

ax = plot.plot(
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
    "Hierarchical Action Eligibility"
)

ax.set_xlabel("Classifier configuration")
ax.set_ylabel("Development OOF slots")

ax.legend()

save_figure(
    "04_robustness_candidate_eligibility.png"
)


# Figure 2: Common coverage ceiling

ax = (
    indexed[
        [
            "pooled_automated_coverage",
            "common_automated_ceiling"
        ]
    ] * 100
).plot(
    kind="bar",
    figsize=(9, 5),
    color=["#2563eb", "#0d9488"],
    rot=0
)

ax.axhline(
    80,
    color="#b91c1c",
    linestyle="--",
    label="80% target"
)

ax.set_title(
    "Automated Coverage Robustness"
)

ax.set_xlabel("Classifier configuration")
ax.set_ylabel("Coverage (%)")
ax.set_ylim(0, 105)

ax.legend([
    "80% target",
    "Pooled coverage",
    "Common fold ceiling"
])

save_figure(
    "04_robustness_coverage_ceilings.png"
)


# Figure 3: Mandatory-review population

ax = indexed[
    "review_only_slots"
].plot(
    kind="bar",
    figsize=(8, 5),
    color=colors,
    rot=0
)

ax.set_title(
    "Mandatory Review Requirements"
)

ax.set_xlabel("Classifier configuration")
ax.set_ylabel("Review-only development slots")

ax.grid(
    axis="y",
    alpha=0.25
)

save_figure(
    "04_robustness_mandatory_review.png"
)


# ============================================================
# 10. FINAL ARTIFACT PRESERVATION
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
    "Frozen release manifest preserved",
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
    T / "04_robustness_candidate_validation_checks.csv",
    CHECKS
)


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

display = summary[
    [
        "configuration",
        "fine_eligible_slots",
        "automated_eligible_slots",
        "review_only_slots",
        "pooled_automated_coverage",
        "common_automated_ceiling",
        "shortfall_80_slots",
        "feasible_80_folds"
    ]
].copy()

report = f"""
========================================================================
04 | FINAL ROBUSTNESS CANDIDATE COVERAGE SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Classifier configurations    : 4
Candidate prediction rows    : {len(candidates)}
Configuration-fold profiles  : {len(fold_profiles)}
Coverage budget comparisons  : {len(coverage_budgets)}
Eligibility transitions      : {len(transitions)}
Figures generated            : 3
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

ROBUSTNESS COVERAGE RESULTS
{display.round(5).to_string(index=False)}

RESEARCH STATUS
Frozen candidate utility      : RECONCILED
Original B02 eligibility      : REPRODUCED
Robustness candidate coverage : EVALUATED
Primary classifier            : B02 PRESERVED
Primary threshold             : 0.5 PRESERVED
Primary coverage target       : 80% PRESERVED
Gold operational inputs       : NONE
Additional model training     : NO
Action-risk training          : NOT PERFORMED
Downstream integration        : PENDING
Primary hypotheses H1/H2/H3    : UNTESTED
Independent evaluation        : NOT PERFORMED
Formal hypothesis testing     : BLOCKED
Reserved calibration access   : BLOCKED
Outer test access              : BLOCKED
Frozen artifacts modified      : NO
"""

report_path = (
    R / "04_robustness_candidate_coverage_report.txt"
)

report_path.write_text(
    report,
    encoding="utf-8"
)

SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 8,
    "script": "04",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "all_validation_checks_passed": True,

    "robustness_candidate_coverage_completed": True,

    "verified_inherited_artifacts": len(VERIFIED),

    "frozen_artifacts_verified": 422,

    "frozen_release_manifest_sha256":
        release_hash,

    "candidate_rows": len(candidates),

    "classifier_configurations": 4,

    "coverage_budget_comparisons":
        len(coverage_budgets),

    "matched_transition_profiles":
        len(transitions),

    "original_B02_eligibility_reproduced": True,

    "frozen_candidate_utility_reconciled": True,

    "primary_classifier_changed": False,

    "primary_threshold_changed": False,

    "primary_coverage_target_changed": False,

    "gold_operational_inputs": False,

    "additional_model_training_performed": False,

    "primary_prediction_integration_performed": False,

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
print("04 | ROBUSTNESS CANDIDATE COVERAGE COMPLETED")
print("=" * 72)
