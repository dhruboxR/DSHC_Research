from pathlib import Path
from datetime import datetime

import hashlib
import json
import py_compile

import numpy as np
import pandas as pd

# ============================================================
# DSHC RESEARCH
# PHASE 3 | CORRECTIVE VALIDATION
# 11A | STATISTICAL AND SELECTIVE INTEGRATION CORRECTION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

SCRIPT_DIR = ROOT / "dataset/preparation/scripts"
PREP = ROOT / "dataset/preparation/outputs"

VALIDATED_DIR = PREP / "validated"
TABLE_DIR = PREP / "tables"
REPORT_DIR = PREP / "reports"

PROTOCOL_DIR = ROOT / "documentation/experimental_protocol"

REPORT = []
TESTS = []
SAVED = []


def log(message=""):
    print(message)
    REPORT.append(str(message))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    SAVED.append(path)


def check(name, condition):

    passed = bool(condition)

    TESTS.append({
        "test": name,
        "status": "PASS" if passed else "FAIL"
    })

    log(
        f"{name:62s}: "
        f"{'PASS' if passed else 'FAIL'}"
    )

    assert passed, name


def raises_value_error(function):

    try:
        function()
    except ValueError:
        return True

    return False


log("=" * 80)
log("DSHC RESEARCH")
log("PHASE 3 | CORRECTIVE VALIDATION")
log("11A | STATISTICAL AND SELECTIVE INTEGRATION CORRECTION")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. VERIFY PHASE 3 CANDIDATE SNAPSHOT
# ============================================================

log("\n1. INHERITED SNAPSHOT VERIFICATION")
log("-" * 80)

freeze = read_json(
    VALIDATED_DIR /
    "11_candidate_dataset_freeze_manifest.json"
)

readiness = read_json(
    VALIDATED_DIR /
    "11_final_protocol_readiness_manifest.json"
)

assert readiness["technical_validation_passed"] is True
assert readiness["modeling_approved"] is False

inventory = freeze["snapshot_artifacts"]

expected_digest = hashlib.sha256(
    json.dumps(
        inventory,
        sort_keys=True,
        ensure_ascii=False
    ).encode("utf-8")
).hexdigest()

assert expected_digest == freeze[
    "snapshot_inventory_sha256"
]

for artifact in inventory:

    path = ROOT / artifact["path"]

    if not path.is_file():
        raise FileNotFoundError(path)

    if sha256(path) != artifact["sha256"]:

        raise ValueError(
            f"Snapshot artifact changed: {path}"
        )

log(f"Verified snapshot artifacts: {len(inventory)}")
log("Snapshot integrity: PASS")

for artifact in readiness["exported_artifacts"]:

    path = ROOT / artifact["path"]

    assert sha256(path) == artifact["sha256"]

log("Script 11 exported artifact integrity: PASS")

# ============================================================
# 2. REPRODUCE ORIGINAL INTEGRATION ISSUES
# ============================================================

log("\n2. REPRODUCE ORIGINAL INTEGRATION ISSUES")
log("-" * 80)

from dshc_statistical_inference import (
    fixed_budget_risk as original_fixed_budget_risk
)

from dshc_selective_policy import (
    construct_action_candidates as original_candidates
)

taxonomy = read_json(
    VALIDATED_DIR /
    "03_hierarchical_taxonomy.json"
)

CHILD_TO_PARENT = taxonomy["child_to_parent"]

child_a = taxonomy["child_labels"][0]
parent_a = CHILD_TO_PARENT[child_a]

child_b = next(
    child
    for child in taxonomy["child_labels"]
    if CHILD_TO_PARENT[child] != parent_a
)

parent_b = CHILD_TO_PARENT[child_b]

check(
    "FB01 reproduced",
    raises_value_error(
        lambda: original_fixed_budget_risk(
            losses=[0.0, np.nan],
            scores=[0.2, np.nan],
            eligible=[1, 0],
            ids=["1", "2"],
            coverage=0.5
        )
    )
)

original_parent_only = original_candidates(
    [parent_a],
    [],
    CHILD_TO_PARENT
)

check(
    "FB02 reproduced",
    original_parent_only["FINE"] == {parent_a}
)

# ============================================================
# 3. CREATE VERSIONED STATISTICAL MODULE
# ============================================================

log("\n3. CORRECT STATISTICAL MISSING-VALUE CONTRACT")
log("-" * 80)

statistical_path = (
    SCRIPT_DIR /
    "dshc_statistical_inference_v2.py"
)

statistical_code = r'''
import numpy as np

# Preserve previously validated statistical utilities.
from dshc_statistical_inference import *


def validate_eligible_values(
    losses,
    scores,
    eligible
):

    losses = np.asarray(losses, dtype=float)
    scores = np.asarray(scores, dtype=float)
    eligible = np.asarray(eligible)

    if not (
        losses.ndim
        == scores.ndim
        == eligible.ndim
        == 1
    ):
        raise ValueError("Expected one-dimensional inputs.")

    if not len(losses):
        raise ValueError("Empty evaluation population.")

    if not (
        len(losses)
        == len(scores)
        == len(eligible)
    ):
        raise ValueError("Input length mismatch.")

    if not np.isin(eligible, [0, 1]).all():
        raise ValueError("Invalid eligibility indicators.")

    eligible = eligible.astype(bool)

    # Only eligible records require valid losses
    # and prediction scores.

    for name, values in [
        ("loss", losses),
        ("score", scores)
    ]:

        available = values[eligible]

        if not np.isfinite(available).all():
            raise ValueError(
                f"Nonfinite eligible {name}."
            )

        if np.any(available < 0) or np.any(
            available > 1
        ):
            raise ValueError(
                f"Eligible {name} outside [0, 1]."
            )

        # NaN is permitted for ineligible records.
        # Infinity is rejected for every record.

        if np.isinf(values).any():
            raise ValueError(
                f"Infinite {name}."
            )

        finite = values[np.isfinite(values)]

        if np.any(finite < 0) or np.any(finite > 1):
            raise ValueError(
                f"Finite {name} outside [0, 1]."
            )

    return losses, scores, eligible


def fixed_budget_risk(
    losses,
    scores,
    eligible,
    ids,
    coverage
):

    losses, scores, eligible = (
        validate_eligible_values(
            losses,
            scores,
            eligible
        )
    )

    ids = np.asarray(ids, dtype=str)

    n = len(losses)

    if ids.ndim != 1 or len(ids) != n:
        raise ValueError("Identifier length mismatch.")

    if not 0 < coverage <= 1:
        raise ValueError("Invalid coverage.")

    # Coverage denominator includes every record,
    # including ineligible records.

    requested = int(np.ceil(n * coverage))

    available = np.flatnonzero(eligible)

    if len(available) < requested:

        return {
            "risk": np.nan,
            "requested_records": requested,
            "available_records": len(available),
            "actual_coverage": np.nan,
            "feasible": False
        }

    # Stable occurrence-level tie-breaking permits
    # repeated identifiers in bootstrap resamples.

    order = np.lexsort((
        available,
        ids[available],
        scores[available]
    ))

    selected = available[order[:requested]]

    return {
        "risk": float(losses[selected].mean()),
        "requested_records": requested,
        "available_records": len(available),
        "actual_coverage": len(selected) / n,
        "feasible": True
    }


def paired_fixed_budget_risk_difference(
    baseline_losses,
    proposed_losses,
    baseline_scores,
    proposed_scores,
    baseline_eligible,
    proposed_eligible,
    ids,
    groups,
    strata,
    coverage=0.8,
    **bootstrap_kwargs
):

    bl, bs, be = validate_eligible_values(
        baseline_losses,
        baseline_scores,
        baseline_eligible
    )

    pl, ps, pe = validate_eligible_values(
        proposed_losses,
        proposed_scores,
        proposed_eligible
    )

    ids = np.asarray(ids, dtype=str)
    groups = np.asarray(groups, dtype=str)
    strata = np.asarray(strata, dtype=str)

    if any(
        array.ndim != 1
        for array in [ids, groups, strata]
    ):
        raise ValueError("Expected metadata vectors.")

    if not (
        len(bl)
        == len(pl)
        == len(ids)
        == len(groups)
        == len(strata)
    ):
        raise ValueError("Paired input length mismatch.")

    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate original identifiers.")

    if not 0 < coverage <= 1:
        raise ValueError("Invalid coverage.")

    def statistic(indices):

        weighted_difference = 0.0
        retained_total = 0

        for fold in np.unique(strata[indices]):

            selected = indices[
                strata[indices] == fold
            ]

            baseline = fixed_budget_risk(
                bl[selected],
                bs[selected],
                be[selected],
                ids[selected],
                coverage
            )

            proposed = fixed_budget_risk(
                pl[selected],
                ps[selected],
                pe[selected],
                ids[selected],
                coverage
            )

            if not baseline["feasible"]:
                return np.nan

            if not proposed["feasible"]:
                return np.nan

            count = baseline["requested_records"]

            weighted_difference += count * (
                baseline["risk"] - proposed["risk"]
            )

            retained_total += count

        return weighted_difference / retained_total

    return paired_cluster_bootstrap(
        groups,
        strata,
        statistic,
        **bootstrap_kwargs
    )
'''

statistical_path.write_text(
    statistical_code.strip() + "\n",
    encoding="utf-8"
)

SAVED.append(statistical_path)

py_compile.compile(
    str(statistical_path),
    doraise=True
)

log(f"Created: {statistical_path.name}")

# ============================================================
# 4. CREATE VERSIONED SELECTIVE MODULE
# ============================================================

log("\n4. CORRECT FINE-ACTION ELIGIBILITY")
log("-" * 80)

selective_path = (
    SCRIPT_DIR /
    "dshc_selective_policy_v2.py"
)

selective_code = r'''
# Preserve previously validated selective utilities.
from dshc_selective_policy import *

from dshc_evaluation_metrics import (
    nonredundant_prediction
)


def construct_action_candidates(
    parent_predictions,
    child_predictions,
    child_to_parent
):

    parents = set(parent_predictions)
    children = set(child_predictions)

    parent_universe = set(
        child_to_parent.values()
    )

    child_universe = set(child_to_parent)

    if not parents <= parent_universe:
        raise ValueError("Unknown parent prediction.")

    if not children <= child_universe:
        raise ValueError("Unknown child prediction.")

    # FINE must contain at least one child label.
    # Additional nonredundant parents are permitted.

    if children:

        fine = nonredundant_prediction(
            parents | children,
            child_to_parent
        )

    else:

        fine = set()

    # Parent-only predictions remain available
    # even when no child is predicted.

    parent = parents | {
        child_to_parent[child]
        for child in children
    }

    return {
        "FINE": fine,
        "PARENT": parent
    }
'''

selective_path.write_text(
    selective_code.strip() + "\n",
    encoding="utf-8"
)

SAVED.append(selective_path)

py_compile.compile(
    str(selective_path),
    doraise=True
)

log(f"Created: {selective_path.name}")

# ============================================================
# 5. IMPORT CORRECTED IMPLEMENTATIONS
# ============================================================

from dshc_statistical_inference_v2 import (
    fixed_budget_risk,
    paired_fixed_budget_risk_difference
)

from dshc_selective_policy_v2 import (
    construct_action_candidates,
    construct_action_losses,
    choose_automated_action,
    fixed_budget_retention
)

# ============================================================
# 6. STATISTICAL CORRECTION TESTS
# ============================================================

log("\n5. STATISTICAL CORRECTION TESTS")
log("-" * 80)

result = fixed_budget_risk(
    losses=[0.0, np.nan],
    scores=[0.2, np.nan],
    eligible=[1, 0],
    ids=["1", "2"],
    coverage=0.5
)

check(
    "Ineligible NaN values accepted",
    result["feasible"]
)

check(
    "Correct risk with ineligible NaN values",
    np.isclose(result["risk"], 0.0)
)

check(
    "Ineligible records remain in coverage denominator",
    np.isclose(result["actual_coverage"], 0.5)
)

check(
    "Eligible NaN loss rejected",
    raises_value_error(
        lambda: fixed_budget_risk(
            losses=[np.nan, 0.0],
            scores=[0.2, 0.3],
            eligible=[1, 0],
            ids=["1", "2"],
            coverage=0.5
        )
    )
)

check(
    "Eligible NaN score rejected",
    raises_value_error(
        lambda: fixed_budget_risk(
            losses=[0.0, 0.0],
            scores=[np.nan, 0.3],
            eligible=[1, 0],
            ids=["1", "2"],
            coverage=0.5
        )
    )
)

check(
    "Infinite ineligible score rejected",
    raises_value_error(
        lambda: fixed_budget_risk(
            losses=[0.0, np.nan],
            scores=[0.2, np.inf],
            eligible=[1, 0],
            ids=["1", "2"],
            coverage=0.5
        )
    )
)

check(
    "Invalid eligibility indicator rejected",
    raises_value_error(
        lambda: fixed_budget_risk(
            losses=[0.0, 0.5],
            scores=[0.2, 0.3],
            eligible=[1, 2],
            ids=["1", "2"],
            coverage=0.5
        )
    )
)

impossible = fixed_budget_risk(
    losses=[0.0, np.nan],
    scores=[0.2, np.nan],
    eligible=[1, 0],
    ids=["1", "2"],
    coverage=1.0
)

check(
    "Infeasible coverage remains explicitly undefined",
    not impossible["feasible"]
    and np.isnan(impossible["risk"])
)

all_ineligible = fixed_budget_risk(
    losses=[np.nan, np.nan],
    scores=[np.nan, np.nan],
    eligible=[0, 0],
    ids=["1", "2"],
    coverage=0.5
)

check(
    "All-ineligible population handled correctly",
    not all_ineligible["feasible"]
    and all_ineligible["available_records"] == 0
)

# Verify unchanged behavior for fully eligible data.

original = original_fixed_budget_risk(
    losses=[0.0, 0.5, 1.0, 0.0],
    scores=[0.1, 0.2, 0.9, 0.3],
    eligible=[1, 1, 1, 1],
    ids=["1", "2", "3", "4"],
    coverage=0.75
)

corrected = fixed_budget_risk(
    losses=[0.0, 0.5, 1.0, 0.0],
    scores=[0.1, 0.2, 0.9, 0.3],
    eligible=[1, 1, 1, 1],
    ids=["1", "2", "3", "4"],
    coverage=0.75
)

check(
    "Original fully eligible behavior preserved",
    original == corrected
)

# ============================================================
# 7. PAIRED BOOTSTRAP INTEGRATION TESTS
# ============================================================

log("\n6. PAIRED BOOTSTRAP INTEGRATION TESTS")
log("-" * 80)

# Synthetic groups contain one eligible and one
# ineligible record each.

groups = np.repeat(
    ["A", "B", "C", "D", "E", "F"],
    2
)

strata = np.repeat(
    [1, 2, 3],
    4
)

eligible = np.tile([1, 0], 6)

baseline_losses = np.tile(
    [0.50, np.nan], 6
)

proposed_losses = np.tile(
    [0.25, np.nan], 6
)

scores = np.tile(
    [0.20, np.nan], 6
)

ids = [
    str(index)
    for index in range(12)
]

bootstrap, samples = (
    paired_fixed_budget_risk_difference(
        baseline_losses=baseline_losses,
        proposed_losses=proposed_losses,
        baseline_scores=scores,
        proposed_scores=scores,
        baseline_eligible=eligible,
        proposed_eligible=eligible,
        ids=ids,
        groups=groups,
        strata=strata,
        coverage=0.5,
        n_bootstrap=300,
        seed=2026
    )
)

check(
    "Paired bootstrap accepts ineligible NaN values",
    bootstrap["valid_replicates"] == 300
)

check(
    "Paired bootstrap point estimate correct",
    np.isclose(
        bootstrap["point_estimate"],
        0.25
    )
)

check(
    "Paired bootstrap interval correct",
    np.isclose(bootstrap["ci_lower"], 0.25)
    and np.isclose(bootstrap["ci_upper"], 0.25)
)

check(
    "Bootstrap repeated identifiers handled",
    len(samples) == 300
)

# Infeasible coverage should not become a zero-risk result.

infeasible_bootstrap, _ = (
    paired_fixed_budget_risk_difference(
        baseline_losses=baseline_losses,
        proposed_losses=proposed_losses,
        baseline_scores=scores,
        proposed_scores=scores,
        baseline_eligible=eligible,
        proposed_eligible=eligible,
        ids=ids,
        groups=groups,
        strata=strata,
        coverage=0.8,
        n_bootstrap=100,
        seed=2026
    )
)

check(
    "Infeasible bootstrap comparison remains undefined",
    np.isnan(
        infeasible_bootstrap["point_estimate"]
    )
    and not infeasible_bootstrap["interval_available"]
)

# ============================================================
# 8. SELECTIVE ACTION CORRECTION TESTS
# ============================================================

log("\n7. SELECTIVE ACTION CORRECTION TESTS")
log("-" * 80)

parent_only = construct_action_candidates(
    [parent_a],
    [],
    CHILD_TO_PARENT
)

check(
    "Parent-only prediction cannot be FINE",
    parent_only["FINE"] == set()
)

check(
    "Parent-only prediction remains available",
    parent_only["PARENT"] == {parent_a}
)

selected = choose_automated_action(
    parent_only,
    {
        "FINE": np.nan,
        "PARENT": 0.3
    }
)

check(
    "Parent-only prediction selects PARENT action",
    selected["action"] == "PARENT"
    and selected["eligible"]
)

selected = choose_automated_action(
    parent_only,
    {
        "FINE": np.nan,
        "PARENT": 0.3
    },
    allowed_actions=("FINE",)
)

check(
    "Fine-only policy defers parent-only prediction",
    selected["action"] == "REVIEW"
    and not selected["eligible"]
)

child_only = construct_action_candidates(
    [],
    [child_a],
    CHILD_TO_PARENT
)

check(
    "Child-only prediction supports FINE action",
    child_only["FINE"] == {child_a}
)

check(
    "Child-only prediction supports parent back-off",
    child_only["PARENT"] == {parent_a}
)

mixed = construct_action_candidates(
    [parent_a, parent_b],
    [child_a],
    CHILD_TO_PARENT
)

check(
    "Fine action retains nonredundant additional parents",
    mixed["FINE"] == {
        child_a,
        parent_b
    }
)

multiple = construct_action_candidates(
    [parent_a, parent_b],
    [child_a, child_b],
    CHILD_TO_PARENT
)

check(
    "Multiple child branches preserved",
    multiple["FINE"] == {
        child_a,
        child_b
    }
)

check(
    "Multiple parent branches preserved",
    multiple["PARENT"] == {
        parent_a,
        parent_b
    }
)

empty = construct_action_candidates(
    [],
    [],
    CHILD_TO_PARENT
)

check(
    "Empty classifier prediction has no automated action",
    empty["FINE"] == set()
    and empty["PARENT"] == set()
)

losses = construct_action_losses(
    {child_a},
    parent_only,
    CHILD_TO_PARENT
)

check(
    "Unavailable FINE action has undefined loss",
    np.isnan(losses["FINE"])
)

check(
    "Available PARENT action retains valid loss",
    np.isclose(losses["PARENT"], 0.5)
)

check(
    "Unknown parent labels rejected",
    raises_value_error(
        lambda: construct_action_candidates(
            ["UNKNOWN_PARENT"],
            [],
            CHILD_TO_PARENT
        )
    )
)

check(
    "Unknown child labels rejected",
    raises_value_error(
        lambda: construct_action_candidates(
            [],
            ["UNKNOWN_CHILD"],
            CHILD_TO_PARENT
        )
    )
)

# ============================================================
# 9. COMPLETE SELECTIVE-STATISTICAL INTEGRATION
# ============================================================

log("\n8. COMPLETE INTEGRATION VALIDATION")
log("-" * 80)

synthetic_gold = [
    {child_a},
    {child_a},
    {child_b},
    {child_b}
]

predictions = [
    ([parent_a], [child_a]),
    ([parent_a], []),
    ([], []),
    ([parent_b], [child_b])
]

estimated = [
    {"FINE": 0.1, "PARENT": 0.5},
    {"FINE": np.nan, "PARENT": 0.4},
    {"FINE": np.nan, "PARENT": np.nan},
    {"FINE": 0.2, "PARENT": 0.5}
]

integration_rows = []

for index, (
    parent_prediction,
    child_prediction
) in enumerate(predictions):

    candidates = construct_action_candidates(
        parent_prediction,
        child_prediction,
        CHILD_TO_PARENT
    )

    # Operational action selection uses estimated losses,
    # not gold targets or observed action losses.

    decision = choose_automated_action(
        candidates,
        estimated[index]
    )

    # Gold targets are used only after action selection.

    action_losses = construct_action_losses(
        synthetic_gold[index],
        candidates,
        CHILD_TO_PARENT
    )

    observed_loss = (
        action_losses[decision["action"]]
        if decision["eligible"]
        else np.nan
    )

    integration_rows.append({
        "requirementID": str(index + 1),
        "action": decision["action"],
        "eligible": decision["eligible"],
        "risk_score": decision["risk_score"],
        "observed_loss": observed_loss,
        "emitted_labels": "; ".join(
            sorted(decision["labels"])
        )
    })

integration_df = pd.DataFrame(
    integration_rows
)

retention = fixed_budget_retention(
    scores=integration_df["risk_score"],
    eligible=integration_df["eligible"],
    requirement_ids=integration_df["requirementID"],
    coverage=0.75
)

risk = fixed_budget_risk(
    losses=integration_df["observed_loss"],
    scores=integration_df["risk_score"],
    eligible=integration_df["eligible"],
    ids=integration_df["requirementID"],
    coverage=0.75
)

check(
    "Integrated policy achieves feasible coverage",
    retention["feasible"]
    and risk["feasible"]
)

check(
    "Integrated policy retains exactly three requirements",
    retention["retained"].sum() == 3
)

check(
    "Integrated statistical risk is correct",
    np.isclose(risk["risk"], 0.5 / 3)
)

check(
    "Integrated policy preserves mandatory deferral",
    not retention["retained"][2]
)

check(
    "Selective and statistical risk calculations agree",
    np.isclose(
        integration_df.loc[
            retention["retained"],
            "observed_loss"
        ].mean(),
        risk["risk"]
    )
)

integration_df["retained"] = retention["retained"]

log("\nSynthetic integration results:")

log(
    integration_df.round(4)
    .to_string(index=False)
)

# ============================================================
# 10. REGISTER PROTOCOL AMENDMENTS
# ============================================================

log("\n9. PROTOCOL AMENDMENTS")
log("-" * 80)

amendments = {
    "research_name": "DSHC",

    "amendment_id": "11A",

    "amendment_scope": [
        "FB01",
        "FB02"
    ],

    "original_modules_preserved": True,

    "active_statistical_module": (
        "dshc_statistical_inference_v2.py"
    ),

    "active_selective_module": (
        "dshc_selective_policy_v2.py"
    ),

    "fine_action_definition": (
        "Nonredundant hierarchical prediction "
        "containing at least one child label"
    ),

    "additional_parent_predictions_allowed": True,

    "parent_only_predictions": (
        "Eligible only under the PARENT action"
    ),

    "missing_value_policy": (
        "NaN permitted for unavailable or ineligible "
        "action scores and losses only"
    ),

    "coverage_denominator": (
        "All evaluation requirements"
    ),

    "infeasible_coverage_policy": (
        "Return undefined risk and report infeasibility"
    ),

    "bootstrap_policy": (
        "Preserve repeated component occurrences "
        "and recompute within-fold coverage budgets"
    ),

    "primary_comparison": [
        "S04",
        "S05"
    ],

    "primary_coverage_unchanged": 0.8,

    "hierarchical_loss_unchanged": True,

    "review_cost_unchanged": True,

    "research_hypotheses_unchanged": True,

    "empirical_predictions_used": False,

    "model_training_performed": False,

    "scientific_approval_granted": False
}

save_json(
    VALIDATED_DIR /
    "11A_integration_protocol_amendments.json",
    amendments
)

# ============================================================
# 11. VERIFY HISTORICAL ARTIFACT PRESERVATION
# ============================================================

log("\n10. HISTORICAL ARTIFACT PRESERVATION")
log("-" * 80)

for artifact in inventory:

    path = ROOT / artifact["path"]

    assert sha256(path) == artifact["sha256"]

for artifact in readiness["exported_artifacts"]:

    path = ROOT / artifact["path"]

    assert sha256(path) == artifact["sha256"]

check(
    "Original candidate snapshot preserved",
    True
)

check(
    "Original final readiness artifacts preserved",
    True
)

# ============================================================
# 12. UPDATE BLOCKER REGISTER
# ============================================================

log("\n11. UPDATED BLOCKER REGISTER")
log("-" * 80)

blockers = pd.read_csv(
    TABLE_DIR / "11_open_blockers.csv",
    dtype=str,
    keep_default_na=False
)

blockers["corrective_status"] = blockers[
    "blocker_id"
].map({
    "FB01": "TECHNICALLY_RESOLVED",
    "FB02": "TECHNICALLY_RESOLVED",
    "FB03": "OPEN",
    "FB04": "OPEN",
    "FB05": "OPEN"
})

assert blockers[
    "corrective_status"
].notna().all()

blockers["corrective_evidence"] = blockers[
    "blocker_id"
].map({
    "FB01": (
        "Eligibility-aware risk validation and "
        "paired bootstrap tests passed"
    ),

    "FB02": (
        "Child-containing FINE action and "
        "parent-only eligibility tests passed"
    ),

    "FB03": (
        "Explicit annotation polarity review required"
    ),

    "FB04": (
        "Version-specific annotation policy required"
    ),

    "FB05": (
        "Scientific protocol approval required"
    )
})

log(
    blockers[
        [
            "blocker_id",
            "issue",
            "corrective_status"
        ]
    ].to_string(index=False)
)

remaining = blockers.loc[
    blockers["corrective_status"].eq("OPEN")
]

check(
    "Three unresolved approval blockers retained",
    len(remaining) == 3
)

# ============================================================
# 13. SAVE CORRECTIVE VALIDATION ARTIFACTS
# ============================================================

log("\n12. SAVE CORRECTIVE VALIDATION ARTIFACTS")
log("-" * 80)

tables = {
    "11A_corrective_validation_tests.csv":
        pd.DataFrame(TESTS),

    "11A_synthetic_integration_results.csv":
        integration_df,

    "11A_updated_blocker_register.csv":
        blockers
}

for filename, data in tables.items():

    path = TABLE_DIR / filename

    data.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    SAVED.append(path)

protocol_path = (
    PROTOCOL_DIR /
    "11A_corrective_integration_amendment.md"
)

protocol_path.write_text(
    """# DSHC Research
## Corrective Integration Amendment

Status: Technically validated; scientific approval pending.

### FB01: Statistical missing-value contract

Undefined action scores and observed losses are
permitted for ineligible requirements.

Eligible requirements must have finite scores and
losses within the interval [0, 1].

Coverage uses the complete evaluation population
as its denominator.

Infeasible coverage produces undefined risk rather
than an artificial zero-risk result.

Paired component bootstrap inference preserves these
rules during resampling.

### FB02: Fine-action eligibility

The FINE action requires at least one predicted child.

Additional nonredundant parent predictions are allowed.

Parent-only predictions are available through the
PARENT action.

A requirement without an eligible automated action
must be deferred.

### Version control

The original evaluation modules remain unchanged.

The corrected statistical and selective modules use
the v2 suffix and supersede the affected interfaces
for subsequent experiments.

The original snapshot and its recorded checksums
remain valid historical evidence.

### Remaining blockers

FB03: Binary annotation polarity.

FB04: Annotation-version suitability.

FB05: Final scientific protocol approval.

Dataset freeze and model training remain unauthorized.
""",
    encoding="utf-8"
)

SAVED.append(protocol_path)

# ============================================================
# 14. SAVE CORRECTIVE VALIDATION MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",

    "phase": 3,

    "script": "11A",

    "created_at": datetime.now().isoformat(),

    "source_dataset_sha256": freeze[
        "source_dataset_sha256"
    ],

    "inherited_snapshot_sha256": freeze[
        "snapshot_inventory_sha256"
    ],

    "historical_snapshot_preserved": True,

    "verified_snapshot_artifacts": len(inventory),

    "validation_tests": len(TESTS),

    "all_validation_tests_passed": all(
        item["status"] == "PASS"
        for item in TESTS
    ),

    "technically_resolved_blockers": [
        "FB01",
        "FB02"
    ],

    "remaining_blockers": [
        "FB03",
        "FB04",
        "FB05"
    ],

    "remaining_blocker_count": len(remaining),

    "active_statistical_module": str(
        statistical_path.relative_to(ROOT)
    ),

    "active_selective_module": str(
        selective_path.relative_to(ROOT)
    ),

    "original_modules_modified": False,

    "source_records_removed": 0,

    "labels_modified": 0,

    "binary_polarities_approved": False,

    "annotation_version_policy_finalized": False,

    "dataset_frozen": False,

    "experimental_protocol_finalized": False,

    "modeling_approved": False,

    "model_training_performed": False,

    "exported_artifacts": [
        {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]
}

manifest_path = (
    VALIDATED_DIR /
    "11A_corrective_integration_manifest.json"
)

save_json(
    manifest_path,
    manifest
)

# ============================================================
# 15. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("11A | FINAL CORRECTIVE INTEGRATION SUMMARY")
log("=" * 80)

log(f"Historical snapshot artifacts : {len(inventory)}")
log(f"Validation tests              : {len(TESTS)}")
log(f"Passed tests                  : {len(TESTS)}")
log("Failed tests                  : 0")

log("\nBLOCKER STATUS")

log("FB01 | Missing-value contract : TECHNICALLY_RESOLVED")
log("FB02 | Fine-action eligibility: TECHNICALLY_RESOLVED")
log("FB03 | Annotation polarity    : OPEN")
log("FB04 | Annotation versions    : OPEN")
log("FB05 | Scientific approval    : OPEN")

log("\nRESEARCH STATUS")

log("Original artifact preservation : PASS")
log("Corrected statistical module    : VALIDATED")
log("Corrected selective module      : VALIDATED")
log("Integration correction          : COMPLETED")
log("Remaining blockers              : 3")
log("Final annotation approval       : PENDING")
log("Final dataset freeze            : PENDING")
log("Final protocol approval         : PENDING")
log("Modeling approval               : PENDING")
log("Model training                  : NO")
log("Source records removed          : 0")
log("Labels modified                 : 0")

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED:

    log(str(path.relative_to(ROOT)))

report_path = (
    REPORT_DIR /
    "11A_corrective_integration_validation_report.txt"
)

log(str(report_path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("11A | CORRECTIVE INTEGRATION VALIDATION COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
