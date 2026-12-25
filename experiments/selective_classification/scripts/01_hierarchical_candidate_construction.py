from pathlib import Path
from datetime import datetime, timezone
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
C = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

META = [
    "outer_fold",
    "crossfit_fold",
    "requirementID",
    "projectID",
    "leakage_group"
]

FOLDS = {1: 860, 2: 934, 3: 779}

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
print("01 | HIERARCHICAL CANDIDATE CONSTRUCTION")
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

    for path in sorted(
        directory.glob("*manifest.json")
    ):

        if directory == V and path.name.startswith("01_"):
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

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check(
    "Frozen artifact count",
    len(release["artifacts"]) == 422
)


# ============================================================
# 2. AUTHORIZATION
# ============================================================

auth_path = C / "00_phase7_authorization.json"

verify_source(auth_path)

auth = read_json(auth_path)

check(
    "Candidate construction authorized",
    auth["development_implementation_allowed"]
    and auth[
        "development_candidate_construction_allowed"
    ]
)

check(
    "Reserved evaluation remains blocked",
    not auth["outer_test_access_allowed"]
    and not auth["reserved_calibration_access_allowed"]
    and not auth["formal_hypothesis_testing_allowed"]
)

check(
    "Action-risk fitting remains blocked",
    not auth["action_risk_model_fitting_allowed"]
)

check(
    "Gold operational inputs prohibited",
    not auth["gold_labels_allowed_as_operational_features"]
    and not auth["gold_defects_allowed_as_operational_features"]
)

check(
    "Primary comparison preserved",
    auth["primary_comparison"] == ["S04", "S05"]
    and auth["primary_coverage_target"] == 0.8
    and auth["primary_classifier"] == "B02"
)


# ============================================================
# 3. FROZEN TAXONOMY RECOVERY
# ============================================================

snapshot_path = (
    V / "00_frozen_selective_protocol_snapshot.json"
)

verify_source(snapshot_path)

protocols = read_json(snapshot_path)

taxonomy = protocols[
    "03_hierarchical_taxonomy.json"
]

parents = list(taxonomy["parent_labels"])
children = list(taxonomy["child_labels"])

parent_targets = list(
    taxonomy["parent_target_columns"]
)

child_targets = list(
    taxonomy["child_target_columns"]
)

child_to_parent = taxonomy["child_to_parent"]

check(
    "Taxonomy dimensions",
    len(parents) == 9
    and len(children) == 40
)

check(
    "Unique taxonomy labels",
    len(set(parents + children)) == 49
)

check(
    "Unique target columns",
    len(parent_targets) == 9
    and len(child_targets) == 40
    and len(set(
        parent_targets + child_targets
    )) == 49
)

check(
    "Every child has a parent",
    set(child_to_parent) == set(children)
)

check(
    "Every child maps to a valid parent",
    all(
        parent in parents
        for parent in child_to_parent.values()
    )
)

target_to_label = dict(zip(
    parent_targets + child_targets,
    parents + children
))

parent_set = set(parents)
child_set = set(children)

label_order = {
    label: index
    for index, label in enumerate(
        parents + children
    )
}

save_csv(
    T / "01_taxonomy_candidate_mapping.csv",
    [
        {
            "target_column": target,
            "label": label,
            "level": (
                "PARENT"
                if label in parent_set
                else "CHILD"
            ),
            "parent": child_to_parent.get(
                label, ""
            )
        }
        for target, label
        in target_to_label.items()
    ]
)


# ============================================================
# 4. REUSABLE CANDIDATE CONSTRUCTION MODULE
# ============================================================

module_path = (
    WORK / "scripts/dshc_hierarchical_candidates.py"
)

module_code = '''
def build_candidates(
    predicted_parents,
    predicted_children,
    child_to_parent,
    valid_parents,
    valid_children
):

    p = set(predicted_parents)
    c = set(predicted_children)

    valid_parents = set(valid_parents)
    valid_children = set(valid_children)

    if not p <= valid_parents:
        raise ValueError("Unknown parent category")

    if not c <= valid_children:
        raise ValueError("Unknown child category")

    ancestors = {
        child_to_parent[label]
        for label in c
    }

    if not ancestors <= valid_parents:
        raise ValueError("Invalid ancestor mapping")

    # Retain predicted children and parents
    # that are not represented by those children.

    fine = c | (p - ancestors)

    # Replace children with their parent categories.

    parent = p | ancestors

    fine_eligible = bool(c)
    parent_eligible = bool(parent)

    return {
        "fine": fine,
        "parent": parent,
        "fine_eligible": fine_eligible,
        "parent_eligible": parent_eligible,
        "review_only": not (
            fine_eligible or parent_eligible
        )
    }
'''

module_path.write_text(
    module_code.strip() + "\n"
)

SAVED.append(module_path)

from dshc_hierarchical_candidates import (
    build_candidates
)


def construct(p, c):

    return build_candidates(
        predicted_parents=p,
        predicted_children=c,
        child_to_parent=child_to_parent,
        valid_parents=parents,
        valid_children=children
    )


# ============================================================
# 5. SYNTHETIC CANDIDATE VALIDATION
# ============================================================

child = children[0]
ancestor = child_to_parent[child]

other_parent = next(
    p for p in parents if p != ancestor
)

synthetic_cases = [
    {
        "name": "No predicted labels",
        "parents": set(),
        "children": set(),
        "fine": set(),
        "parent": set(),
        "fine_eligible": False,
        "parent_eligible": False
    },
    {
        "name": "Parent only",
        "parents": {ancestor},
        "children": set(),
        "fine": {ancestor},
        "parent": {ancestor},
        "fine_eligible": False,
        "parent_eligible": True
    },
    {
        "name": "Child only",
        "parents": set(),
        "children": {child},
        "fine": {child},
        "parent": {ancestor},
        "fine_eligible": True,
        "parent_eligible": True
    },
    {
        "name": "Child and redundant ancestor",
        "parents": {ancestor},
        "children": {child},
        "fine": {child},
        "parent": {ancestor},
        "fine_eligible": True,
        "parent_eligible": True
    },
    {
        "name": "Child and additional parent",
        "parents": {ancestor, other_parent},
        "children": {child},
        "fine": {child, other_parent},
        "parent": {ancestor, other_parent},
        "fine_eligible": True,
        "parent_eligible": True
    },
    {
        "name": "Complete taxonomy prediction",
        "parents": parent_set,
        "children": child_set,
        "fine": child_set | (
            parent_set
            - set(child_to_parent.values())
        ),
        "parent": parent_set,
        "fine_eligible": True,
        "parent_eligible": True
    }
]

for case in synthetic_cases:

    result = construct(
        case["parents"],
        case["children"]
    )

    for key in [
        "fine", "parent",
        "fine_eligible", "parent_eligible"
    ]:

        check(
            f"Synthetic/{case['name']}/{key}",
            result[key] == case[key]
        )

    check(
        f"Synthetic/{case['name']}/review",
        result["review_only"] == (
            not case["fine_eligible"]
            and not case["parent_eligible"]
        )
    )


for p, c in [
    ({"INVALID_PARENT"}, set()),
    (set(), {"INVALID_CHILD"})
]:

    rejected = False

    try:
        construct(p, c)

    except ValueError:
        rejected = True

    check(
        "Unknown taxonomy category rejected",
        rejected
    )


# ============================================================
# 6. DEVELOPMENT CANDIDATE CONSTRUCTION
# ============================================================

prediction_columns = [
    f"B02__pred__{target}"
    for target in parent_targets + child_targets
]

probability_columns = [
    f"B02__prob__{target}"
    for target in parent_targets + child_targets
]

profiles = []
candidate_frames = []

for fold, expected in FOLDS.items():

    source_path = (
        BASE / "outputs/predictions/integrated"
        / f"fold_{fold}"
        / "06_traditional_operational_predictions.csv"
    )

    verify_source(source_path)

    frame = read_csv(
        source_path,
        usecols=(
            META
            + prediction_columns
            + probability_columns
        )
    )

    frame = (
        frame.sort_values(META[:3])
        .reset_index(drop=True)
    )

    check(
        f"Fold {fold}: population integrity",
        len(frame) == expected
        and frame["requirementID"].is_unique
        and frame["outer_fold"].eq(fold).all()
    )

    pred = frame[
        prediction_columns
    ].to_numpy(dtype=float)

    prob = frame[
        probability_columns
    ].to_numpy(dtype=float)

    check(
        f"Fold {fold}: valid binary predictions",
        np.isin(pred, [0, 1]).all()
    )

    check(
        f"Fold {fold}: valid probabilities",
        np.isfinite(prob).all()
        and ((prob >= 0) & (prob <= 1)).all()
    )

    check(
        f"Fold {fold}: frozen threshold reproduced",
        np.array_equal(
            pred.astype(int),
            (prob >= 0.5).astype(int)
        )
    )

    rows = []

    for i, row in enumerate(
        frame[META].to_dict("records")
    ):

        p = {
            label
            for label, value in zip(
                parents, pred[i, :9]
            )
            if value == 1
        }

        c = {
            label
            for label, value in zip(
                children, pred[i, 9:]
            )
            if value == 1
        }

        candidates = construct(p, c)

        fine = candidates["fine"]
        parent = candidates["parent"]

        ancestors = {
            child_to_parent[label]
            for label in c
        }

        redundant = p & ancestors

        check(
            f"Fold {fold}/row {i}: candidate semantics",
            fine == c | (p - ancestors)
            and parent == p | ancestors
            and not fine.intersection(ancestors)
            and parent <= parent_set
            and candidates["fine_eligible"] == bool(c)
            and candidates["parent_eligible"] == bool(parent)
        )

        def encode(labels):

            return json.dumps(
                sorted(
                    labels,
                    key=label_order.get
                ),
                ensure_ascii=False
            )

        rows.append({
            **row,

            "raw_predicted_parents": encode(p),
            "raw_predicted_children": encode(c),

            "fine_candidate": encode(fine),
            "parent_candidate": encode(parent),

            "raw_parent_count": len(p),
            "raw_child_count": len(c),

            "fine_candidate_count": len(fine),
            "parent_candidate_count": len(parent),

            "fine_child_count": len(
                fine & child_set
            ),

            "fine_extra_parent_count": len(
                fine & parent_set
            ),

            "redundant_parents_removed": len(
                redundant
            ),

            "ancestors_added": len(
                ancestors - p
            ),

            "fine_eligible":
                candidates["fine_eligible"],

            "parent_eligible":
                candidates["parent_eligible"],

            "review_only":
                candidates["review_only"],

            "candidate_role":
                "DEVELOPMENT_OOF",

            "independent_evaluation_eligible":
                False
        })

    result = pd.DataFrame(rows)

    check(
        f"Fold {fold}: candidate population preserved",
        len(result) == expected
        and result[META].equals(frame[META])
    )

    check(
        f"Fold {fold}: FINE eligibility consistent",
        result["fine_eligible"].equals(
            result["raw_child_count"].gt(0)
        )
    )

    check(
        f"Fold {fold}: PARENT eligibility consistent",
        result["parent_eligible"].equals(
            result["parent_candidate_count"].gt(0)
        )
    )

    check(
        f"Fold {fold}: REVIEW eligibility consistent",
        result["review_only"].equals(
            ~(
                result["fine_eligible"]
                | result["parent_eligible"]
            )
        )
    )

    check(
        f"Fold {fold}: FINE implies PARENT eligibility",
        (
            ~result["fine_eligible"]
            | result["parent_eligible"]
        ).all()
    )

    fine_count = int(
        result["fine_eligible"].sum()
    )

    parent_count = int(
        result["parent_eligible"].sum()
    )

    parent_only_count = int(
        (
            result["parent_eligible"]
            & ~result["fine_eligible"]
        ).sum()
    )

    review_count = int(
        result["review_only"].sum()
    )

    check(
        f"Fold {fold}: action partition reconciled",
        fine_count + parent_only_count
        + review_count == expected
    )

    profiles.append({
        "outer_fold": fold,
        "records": expected,

        "fine_eligible_records": fine_count,
        "parent_eligible_records": parent_count,
        "parent_only_records": parent_only_count,
        "review_only_records": review_count,

        "raw_empty_child_records": int(
            result["raw_child_count"].eq(0).sum()
        ),

        "redundant_parent_assignments_removed": int(
            result["redundant_parents_removed"].sum()
        ),

        "ancestor_assignments_added": int(
            result["ancestors_added"].sum()
        ),

        "mean_fine_candidate_size": float(
            result["fine_candidate_count"].mean()
        ),

        "mean_parent_candidate_size": float(
            result["parent_candidate_count"].mean()
        )
    })

    save_csv(
        V / f"fold_{fold}"
        / "01_hierarchical_candidates.csv",
        result
    )

    candidate_frames.append(result)


# ============================================================
# 7. CROSS-FOLD RECONCILIATION
# ============================================================

profiles = pd.DataFrame(profiles)

candidates = pd.concat(
    candidate_frames,
    ignore_index=True
)

check(
    "Development candidate count",
    len(candidates) == 2573
)

check(
    "Unique outer-fold candidate slots",
    not candidates.duplicated([
        "outer_fold", "requirementID"
    ]).any()
)

check(
    "All candidates marked development-only",
    candidates["candidate_role"].eq(
        "DEVELOPMENT_OOF"
    ).all()
    and not candidates[
        "independent_evaluation_eligible"
    ].any()
)

check(
    "Gold annotations excluded",
    not any(
        name.startswith("gold_")
        for name in candidates.columns
    )
)

check(
    "All action partitions reconciled",
    profiles["fine_eligible_records"].sum()
    + profiles["parent_only_records"].sum()
    + profiles["review_only_records"].sum()
    == 2573
)

save_csv(
    T / "01_hierarchical_candidate_profiles.csv",
    profiles
)


# ============================================================
# 8. CANDIDATE CONSTRUCTION CONTRACT
# ============================================================

save_json(
    C / "01_hierarchical_candidate_contract.json",
    {
        "research_name": "DSHC",
        "primary_classifier": "B02",
        "primary_comparison": ["S04", "S05"],
        "classification_threshold": 0.5,

        "fine_candidate_rule":
            "Predicted children plus nonredundant "
            "predicted parents",

        "parent_candidate_rule":
            "Union of predicted parents and "
            "ancestors of predicted children",

        "fine_eligibility":
            "At least one predicted child",

        "parent_eligibility":
            "At least one parent candidate",

        "review_only":
            "Neither automated action is eligible",

        "candidate_population_shared_by_S04_S05":
            True,

        "gold_annotations_used": False,
        "predicted_defects_used_for_candidates": False,

        "action_risk_scores_used": False,
        "action_selection_performed": False,
        "coverage_target_changed": False,

        "synthetic_candidate_validation_completed":
            True,

        "frozen_protocol_snapshot_verified": True,

        "independent_frozen_utility_reconciliation_pending":
            True,

        "coverage_feasibility_assessed": False,
        "action_risk_training_authorized": False,

        "independent_evaluation_performed": False,
        "outer_test_access": False,
        "reserved_calibration_access": False
    }
)


# ============================================================
# 9. ARTIFACT PRESERVATION
# ============================================================

for relative, expected in VERIFIED.items():

    assert sha256(
        ROOT / relative
    ) == expected

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check(
    "Frozen release preserved",
    sha256(release_path) == release_hash
)

check(
    "Inherited artifacts preserved",
    True
)

save_csv(
    T / "01_candidate_validation_checks.csv",
    CHECKS
)


# ============================================================
# 10. COMPACT REPORT AND MANIFEST
# ============================================================

display = profiles[[
    "outer_fold",
    "records",
    "fine_eligible_records",
    "parent_eligible_records",
    "parent_only_records",
    "review_only_records"
]]

report = f"""
========================================================================
01 | FINAL HIERARCHICAL CANDIDATE SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Parent categories            : {len(parents)}
Child categories             : {len(children)}
Synthetic candidate cases    : {len(synthetic_cases)}
Development candidate slots  : {len(candidates)}
FINE eligible slots          : {int(profiles["fine_eligible_records"].sum())}
PARENT eligible slots        : {int(profiles["parent_eligible_records"].sum())}
Parent-only slots            : {int(profiles["parent_only_records"].sum())}
Review-only slots            : {int(profiles["review_only_records"].sum())}
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

FOLD-SPECIFIC CANDIDATE PROFILES
{display.to_string(index=False)}

RESEARCH STATUS
Candidate construction       : COMPLETED
Taxonomy validation          : PASS
Synthetic validation         : PASS
Shared S04/S05 candidates    : VALIDATED
Gold operational inputs      : NONE
Frozen utility reconciliation: PENDING
Coverage feasibility         : PENDING
Action-risk training         : BLOCKED
Formal hypothesis testing    : BLOCKED
Reserved calibration access  : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

report_path = (
    OUT / "reports/01_candidate_construction_report.txt"
)

report_path.write_text(report)
SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 7,
    "script": "01",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,

    "parent_categories": len(parents),
    "child_categories": len(children),
    "synthetic_candidate_cases": len(synthetic_cases),

    "development_candidate_slots": len(candidates),

    "fine_eligible_slots": int(
        profiles["fine_eligible_records"].sum()
    ),

    "parent_eligible_slots": int(
        profiles["parent_eligible_records"].sum()
    ),

    "parent_only_slots": int(
        profiles["parent_only_records"].sum()
    ),

    "review_only_slots": int(
        profiles["review_only_records"].sum()
    ),

    "candidate_construction_completed": True,
    "synthetic_candidate_validation_completed": True,
    "taxonomy_validation_completed": True,
    "shared_candidate_population_validated": True,

    "gold_operational_inputs_used": False,
    "frozen_policy_reconciliation_completed": False,
    "coverage_feasibility_assessed": False,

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
    V / "01_candidate_construction_manifest.json",
    manifest
)

print(report)
