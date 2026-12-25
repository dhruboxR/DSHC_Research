from pathlib import Path
from datetime import datetime, timezone
from fractions import Fraction
from tempfile import TemporaryDirectory
import hashlib
import json
import ast
import sys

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

CHECKS, SAVED, VERIFIED = [], [], {}

sys.dont_write_bytecode = True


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


def expect_failure(name, exception, function):

    rejected = False

    try:
        function()
    except exception:
        rejected = True

    check(name, rejected)


def save_figure(filename):
    path = F / filename

    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 7 | SELECTIVE HIERARCHICAL CLASSIFICATION")
print("07 | SELECTIVE POLICY IMPLEMENTATION")
print("=" * 72)


# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

manifest_path = (
    V / "07_selective_policy_manifest.json"
)

check(
    "No completed Script 07 manifest",
    not manifest_path.exists()
)

check(
    "No subsequent Phase 7 manifests",
    not any(
        p.name[:2].isdigit()
        and int(p.name[:2]) >= 8
        for p in V.glob("*manifest.json")
    )
)

for directory in [
    BASE / "outputs/validated",
    ASSOC / "outputs/validated",
    ERROR / "outputs/validated",
    V
]:

    for path in sorted(directory.glob("*manifest.json")):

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

            if sha256(ROOT / relative) != expected:
                raise RuntimeError(
                    f"Checksum mismatch: {relative}"
                )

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

inventory = {
    item["path"]: item["sha256"]
    for item in release["artifacts"]
}

check("Frozen artifact count", len(inventory) == 422)

for relative, expected in inventory.items():
    assert sha256(FREEZE / relative) == expected


def frozen_file(filename):

    matches = [
        relative
        for relative in inventory
        if Path(relative).name == filename
    ]

    check(
        f"Unique frozen file: {filename}",
        len(matches) == 1
    )

    return FREEZE / matches[0]


# ============================================================
# 2. POLICY AUTHORIZATION AND PROTOCOL
# ============================================================

auth = read_json(
    verified_file(
        C / "04A_development_action_risk_authorization.json"
    )
)

initial_auth = read_json(
    verified_file(
        C / "00_phase7_authorization.json"
    )
)

previous = read_json(
    V / "06_defect_informed_action_risk_manifest.json"
)

check(
    "Synthetic policy validation authorized",
    initial_auth["development_implementation_allowed"]
    and initial_auth["synthetic_policy_validation_allowed"]
)

check(
    "All action-risk models trained",
    previous["all_action_risk_models_trained"]
    and previous["total_action_risk_models"] == 12
)

check(
    "Matched action availability validated",
    previous["matched_action_availability_validated"]
    and auth["same_available_action_set_required"]
)

check(
    "Frozen candidate and loss utilities reconciled",
    auth["frozen_candidate_utility_reconciled"]
    and auth["frozen_loss_utility_reconciled"]
)

check(
    "In-sample policy selection prohibited",
    not auth["in_sample_policy_selection_allowed"]
    and not previous[
        "diagnostic_scores_policy_selection_eligible"
    ]
)

check(
    "Reserved evaluation prohibited",
    not auth["outer_test_execution_authorized"]
    and not auth["reserved_calibration_access_authorized"]
    and not auth["formal_hypothesis_testing_authorized"]
)

check(
    "Primary comparison preserved",
    auth["primary_comparison"] == ["S04", "S05"]
    and auth["primary_coverage_target"] == 0.8
)

amendment = read_json(
    frozen_file(
        "11A_integration_protocol_amendments.json"
    )
)

check(
    "Frozen primary comparison",
    amendment["primary_comparison"] == ["S04", "S05"]
    and amendment["primary_coverage_unchanged"] == 0.8
)

check(
    "Frozen coverage denominator",
    amendment["coverage_denominator"]
    == "All evaluation requirements"
)

check(
    "Frozen infeasible coverage policy",
    amendment["infeasible_coverage_policy"]
    == "Return undefined risk and report infeasibility"
)

check(
    "Frozen missing-value policy",
    amendment["missing_value_policy"]
    == "NaN permitted for unavailable or ineligible action scores and losses only"
)

registry = pd.read_csv(
    verified_file(
        T / "06_combined_action_risk_registry.csv"
    )
)

check(
    "Twelve unique action-risk models registered",
    len(registry) == 12
    and not registry.duplicated(
        ["outer_fold", "model"]
    ).any()
    and set(registry["model"])
        == {"AR01", "AR02", "AR03", "AR04"}
)

# No fitted action-risk score files are parsed.
# No empirical models are loaded or executed.


# ============================================================
# 3. RECOVER FROZEN POLICY EVIDENCE
# ============================================================

policy_documents = {}

for filename in [
    "08_selective_prediction_policy.json",
    "08_selective_comparison_policy.json",
    "08_metric_aggregation_policy.json",
    "11A_integration_protocol_amendments.json",
    "11C_final_experimental_specification.json"
]:

    path = frozen_file(filename)

    policy_documents[filename] = {
        "path": str(path.relative_to(FREEZE)),
        "sha256": sha256(path),
        "document": read_json(path)
    }

save_json(
    V / "07_frozen_selective_policy_evidence.json",
    policy_documents
)

# Recover inference utility interfaces for later
# exact numerical reconciliation.

utility_interfaces = []

for filename in [
    "dshc_evaluation_metrics.py",
    "dshc_selective_policy_v2.py",
    "dshc_statistical_inference_v2.py"
]:

    path = frozen_file(filename)
    tree = ast.parse(path.read_text())

    for node in tree.body:

        if isinstance(node, ast.FunctionDef):

            utility_interfaces.append({
                "module": filename,
                "function": node.name,
                "signature": ast.unparse(node.args),
                "sha256": sha256(path)
            })

save_csv(
    T / "07_frozen_inference_utility_interfaces.csv",
    utility_interfaces
)


# ============================================================
# 4. REUSABLE SELECTIVE POLICY MODULE
# ============================================================

module_path = (
    WORK / "scripts/dshc_selective_decision.py"
)

module_code = '''
from fractions import Fraction
import math

import numpy as np


POLICIES = {
    "S04": ("AR01", "AR02"),
    "S05": ("AR03", "AR04")
}


def validate_ids(requirement_ids):

    ids = np.asarray(requirement_ids, dtype=str)

    if ids.ndim != 1 or len(ids) == 0:
        raise ValueError("Invalid requirement IDs")

    if any(not x.strip() for x in ids):
        raise ValueError("Blank requirement ID")

    if len(set(ids.tolist())) != len(ids):
        raise ValueError("Duplicate requirement IDs")

    return ids


def validate_action_risk(risk, eligibility, n):

    risk = np.asarray(risk, dtype=float)
    mask = np.asarray(eligibility)

    if risk.shape != (n,) or mask.shape != (n,):
        raise ValueError("Action input shape mismatch")

    if mask.dtype != bool:
        raise ValueError("Eligibility must be Boolean")

    if not np.isfinite(risk[mask]).all():
        raise ValueError("Eligible action risk must be finite")

    if not (
        (risk[mask] >= 0) & (risk[mask] <= 1)
    ).all():
        raise ValueError("Action risk outside [0, 1]")

    if not np.isnan(risk[~mask]).all():
        raise ValueError("Ineligible risk must be NaN")

    return risk, mask


def choose_actions(
    fine_risk,
    parent_risk,
    fine_eligible,
    parent_eligible,
    requirement_ids,
    policy,
    role
):

    if role != "synthetic":
        raise PermissionError(
            "Only synthetic policy validation authorized"
        )

    if policy not in POLICIES:
        raise ValueError("Unsupported policy")

    ids = validate_ids(requirement_ids)
    n = len(ids)

    fine, fm = validate_action_risk(
        fine_risk, fine_eligible, n
    )

    parent, pm = validate_action_risk(
        parent_risk, parent_eligible, n
    )

    action = np.full(n, "REVIEW", dtype="<U6")
    risk = np.full(n, np.nan)

    fine_only = fm & ~pm
    parent_only = pm & ~fm
    both = fm & pm

    # Prefer FINE when estimated losses are equal.

    choose_fine = (
        fine_only | (both & (fine <= parent))
    )

    choose_parent = (
        parent_only | (both & (parent < fine))
    )

    action[choose_fine] = "FINE"
    action[choose_parent] = "PARENT"

    risk[choose_fine] = fine[choose_fine]
    risk[choose_parent] = parent[choose_parent]

    return {
        "policy": policy,
        "role": role,
        "requirement_ids": ids,
        "preferred_action": action,
        "preferred_risk": risk,
        "fine_eligible": fm.copy(),
        "parent_eligible": pm.copy(),
        "automated_eligible": fm | pm
    }


def validate_matched_availability(first, second):

    if first["policy"] != "S04":
        raise ValueError("Expected S04 reference policy")

    if second["policy"] != "S05":
        raise ValueError("Expected S05 comparison policy")

    for name in [
        "requirement_ids",
        "fine_eligible",
        "parent_eligible",
        "automated_eligible"
    ]:

        if not np.array_equal(first[name], second[name]):
            raise ValueError("Unmatched action availability")

    return True


def rank_eligible(scores, eligibility, requirement_ids):

    ids = validate_ids(requirement_ids)
    risk, mask = validate_action_risk(
        scores, eligibility, len(ids)
    )

    indices = np.flatnonzero(mask)

    # Primary sorting key: estimated risk.
    # Secondary key: requirement ID.

    order = np.lexsort((
        ids[indices],
        risk[indices]
    ))

    return indices[order]


def apply_coverage_budget(decisions, coverage, role):

    if role != "synthetic" or decisions["role"] != "synthetic":
        raise PermissionError("Unauthorized policy role")

    budget = Fraction(str(coverage))

    if not 0 < budget <= 1:
        raise ValueError("Coverage must be in (0, 1]")

    ids = validate_ids(decisions["requirement_ids"])

    mask = decisions["automated_eligible"]
    risk = decisions["preferred_risk"]
    preferred = decisions["preferred_action"]

    n = len(ids)
    required = math.ceil(budget * n)

    if preferred.shape != (n,):
        raise ValueError("Invalid preferred-action shape")

    if not np.isin(
        preferred, ["FINE", "PARENT", "REVIEW"]
    ).all():
        raise ValueError("Unknown preferred action")

    if not np.array_equal(preferred != "REVIEW", mask):
        raise ValueError("Action and eligibility disagree")

    if np.any(
        (preferred == "FINE")
        & ~decisions["fine_eligible"]
    ):
        raise ValueError("Unavailable FINE action")

    if np.any(
        (preferred == "PARENT")
        & ~decisions["parent_eligible"]
    ):
        raise ValueError("Unavailable PARENT action")

    ranking = rank_eligible(risk, mask, ids)

    eligible_count = len(ranking)
    feasible = eligible_count >= required

    retained = np.zeros(n, dtype=bool)
    final_action = np.full(n, "REVIEW", dtype="<U6")

    # Infeasible budgets do not produce a valid selection.
    # The all-REVIEW output is a safe placeholder only.

    if feasible:

        retained[ranking[:required]] = True

        final_action[retained] = preferred[retained]

    return {
        "policy": decisions["policy"],
        "coverage_target": float(budget),
        "population_records": n,
        "required_records": required,
        "eligible_records": eligible_count,
        "maximum_coverage": eligible_count / n,
        "feasible": feasible,
        "selection_valid": feasible,
        "retained": retained,
        "final_action": final_action,
        "achieved_coverage": (
            float(retained.mean()) if feasible else np.nan
        )
    }


def realized_selective_risk(
    selection,
    fine_losses,
    parent_losses,
    fine_eligible,
    parent_eligible,
    role
):

    if role != "synthetic":
        raise PermissionError("Unauthorized risk evaluation")

    n = selection["population_records"]

    fine, fm = validate_action_risk(
        fine_losses, fine_eligible, n
    )

    parent, pm = validate_action_risk(
        parent_losses, parent_eligible, n
    )

    if not selection["feasible"]:
        return np.nan

    actions = selection["final_action"]
    retained = selection["retained"]

    if not np.array_equal(
        retained, actions != "REVIEW"
    ):
        raise ValueError("Retained action inconsistency")

    f = actions == "FINE"
    p = actions == "PARENT"

    if np.any(f & ~fm) or np.any(p & ~pm):
        raise ValueError("Unavailable realized action")

    losses = np.full(n, np.nan)

    losses[f] = fine[f]
    losses[p] = parent[p]

    if not retained.any():
        return np.nan

    if not np.isfinite(losses[retained]).all():
        raise ValueError("Nonfinite retained loss")

    return float(losses[retained].mean())
'''

module_path.write_text(
    module_code.strip() + "\n"
)

SAVED.append(module_path)

from dshc_selective_decision import (
    choose_actions,
    validate_matched_availability,
    apply_coverage_budget,
    realized_selective_risk,
    rank_eligible
)


# ============================================================
# 5. CONTROLLED SYNTHETIC CASES
# ============================================================

IDS = np.array([
    "R006", "R002", "R003",
    "R001", "R005", "R004"
])

FM = np.array([
    True, True, True,
    False, False, False
])

PM = np.array([
    True, True, True,
    True, False, True
])

FINE_RISK = np.array([
    0.20, 0.60, 0.30,
    np.nan, np.nan, np.nan
])

PARENT_RISK = np.array([
    0.40, 0.10, 0.30,
    0.20, np.nan, 0.20
])

FINE_LOSS = np.array([
    0.0, 1.0, 0.0,
    np.nan, np.nan, np.nan
])

PARENT_LOSS = np.array([
    0.5, 0.5, 0.5,
    1.0, np.nan, 0.5
])

reference = choose_actions(
    FINE_RISK,
    PARENT_RISK,
    FM,
    PM,
    IDS,
    policy="S04",
    role="synthetic"
)

expected_actions = [
    "FINE", "PARENT", "FINE",
    "PARENT", "REVIEW", "PARENT"
]

check(
    "Correct minimum-risk actions",
    reference["preferred_action"].tolist()
    == expected_actions
)

check(
    "FINE preferred on equal action risk",
    reference["preferred_action"][2] == "FINE"
)

check(
    "Parent-only candidate retained as PARENT",
    reference["preferred_action"][3] == "PARENT"
)

check(
    "All-ineligible row becomes REVIEW",
    reference["preferred_action"][4] == "REVIEW"
    and np.isnan(reference["preferred_risk"][4])
)

ranking = rank_eligible(
    reference["preferred_risk"],
    reference["automated_eligible"],
    IDS
)

check(
    "Deterministic risk and requirement ID ranking",
    IDS[ranking].tolist()
    == ["R002", "R001", "R004", "R006", "R003"]
)

selection = apply_coverage_budget(
    reference,
    0.5,
    role="synthetic"
)

check(
    "50 percent coverage requires three records",
    selection["required_records"] == 3
    and selection["retained"].sum() == 3
)

check(
    "Deterministic retained population",
    set(IDS[selection["retained"]])
    == {"R002", "R001", "R004"}
)

observed_risk = realized_selective_risk(
    selection,
    FINE_LOSS,
    PARENT_LOSS,
    FM,
    PM,
    role="synthetic"
)

check(
    "Realized retained risk reproduced",
    np.isclose(
        observed_risk,
        (0.5 + 1.0 + 0.5) / 3
    )
)

rounded = apply_coverage_budget(
    reference,
    0.51,
    role="synthetic"
)

check(
    "Coverage count uses ceiling",
    rounded["required_records"] == 4
    and rounded["retained"].sum() == 4
)

primary = apply_coverage_budget(
    reference,
    0.8,
    role="synthetic"
)

check(
    "80 percent feasible synthetic budget",
    primary["required_records"] == 5
    and primary["feasible"]
    and primary["retained"].sum() == 5
)

infeasible = apply_coverage_budget(
    reference,
    0.9,
    role="synthetic"
)

check(
    "Insufficient coverage explicitly infeasible",
    not infeasible["feasible"]
    and not infeasible["selection_valid"]
    and np.isnan(infeasible["achieved_coverage"])
)

check(
    "Infeasible selective risk undefined",
    np.isnan(
        realized_selective_risk(
            infeasible,
            FINE_LOSS,
            PARENT_LOSS,
            FM,
            PM,
            role="synthetic"
        )
    )
)

empty = choose_actions(
    np.full(6, np.nan),
    np.full(6, np.nan),
    np.zeros(6, dtype=bool),
    np.zeros(6, dtype=bool),
    IDS,
    policy="S04",
    role="synthetic"
)

empty_selection = apply_coverage_budget(
    empty,
    0.1,
    role="synthetic"
)

check(
    "All-ineligible population handled",
    not empty_selection["feasible"]
    and empty_selection["eligible_records"] == 0
)

fine_only = choose_actions(
    FINE_RISK,
    np.full(6, np.nan),
    FM,
    np.zeros(6, dtype=bool),
    IDS,
    policy="S04",
    role="synthetic"
)

check(
    "Unavailable PARENT estimator handled",
    np.all(
        fine_only["preferred_action"][FM] == "FINE"
    )
)

parent_only = choose_actions(
    np.full(6, np.nan),
    PARENT_RISK,
    np.zeros(6, dtype=bool),
    PM,
    IDS,
    policy="S04",
    role="synthetic"
)

check(
    "Unavailable FINE estimator handled",
    np.all(
        parent_only["preferred_action"][PM] == "PARENT"
    )
)


# ============================================================
# 6. MATCHED POLICY AND FAILURE-MODE TESTS
# ============================================================

comparison = choose_actions(
    np.where(FM, FINE_RISK + 0.01, np.nan),
    PARENT_RISK,
    FM,
    PM,
    IDS,
    policy="S05",
    role="synthetic"
)

check(
    "Matched S04/S05 action availability",
    validate_matched_availability(
        reference, comparison
    )
)

unmatched = choose_actions(
    np.full(6, np.nan),
    PARENT_RISK,
    np.zeros(6, dtype=bool),
    PM,
    IDS,
    policy="S05",
    role="synthetic"
)

expect_failure(
    "Unmatched action availability rejected",
    ValueError,
    lambda: validate_matched_availability(
        reference, unmatched
    )
)

for bad_value in [np.nan, np.inf, -0.01, 1.01]:

    invalid = FINE_RISK.copy()
    invalid[0] = bad_value

    expect_failure(
        f"Invalid eligible risk rejected: {bad_value}",
        ValueError,
        lambda: choose_actions(
            invalid,
            PARENT_RISK,
            FM,
            PM,
            IDS,
            policy="S04",
            role="synthetic"
        )
    )

for bad_value in [0.5, np.inf]:

    invalid = FINE_RISK.copy()
    invalid[-1] = bad_value

    expect_failure(
        f"Invalid ineligible risk rejected: {bad_value}",
        ValueError,
        lambda: choose_actions(
            invalid,
            PARENT_RISK,
            FM,
            PM,
            IDS,
            policy="S04",
            role="synthetic"
        )
    )

for role in [
    "development_fit_diagnostic",
    "calibration",
    "outer_test",
    "independent_evaluation"
]:

    expect_failure(
        f"Unauthorized action selection rejected: {role}",
        PermissionError,
        lambda: choose_actions(
            FINE_RISK,
            PARENT_RISK,
            FM,
            PM,
            IDS,
            policy="S04",
            role=role
        )
    )

    expect_failure(
        f"Unauthorized coverage selection rejected: {role}",
        PermissionError,
        lambda: apply_coverage_budget(
            reference,
            0.8,
            role=role
        )
    )

    expect_failure(
        f"Unauthorized risk evaluation rejected: {role}",
        PermissionError,
        lambda: realized_selective_risk(
            selection,
            FINE_LOSS,
            PARENT_LOSS,
            FM,
            PM,
            role=role
        )
    )

for coverage in [0, -0.1, 1.01]:

    expect_failure(
        f"Invalid coverage rejected: {coverage}",
        ValueError,
        lambda: apply_coverage_budget(
            reference,
            coverage,
            role="synthetic"
        )
    )

duplicate_ids = IDS.copy()
duplicate_ids[0] = duplicate_ids[1]

expect_failure(
    "Duplicate requirement IDs rejected",
    ValueError,
    lambda: choose_actions(
        FINE_RISK,
        PARENT_RISK,
        FM,
        PM,
        duplicate_ids,
        policy="S04",
        role="synthetic"
    )
)

# Verify that input row order does not change
# the selected requirement IDs.

permutation = np.array([5, 3, 0, 4, 1, 2])

permuted = choose_actions(
    FINE_RISK[permutation],
    PARENT_RISK[permutation],
    FM[permutation],
    PM[permutation],
    IDS[permutation],
    policy="S04",
    role="synthetic"
)

permuted_selection = apply_coverage_budget(
    permuted,
    0.5,
    role="synthetic"
)

check(
    "Selection invariant to input row order",
    set(
        IDS[permutation][permuted_selection["retained"]]
    ) == set(IDS[selection["retained"]])
)


# ============================================================
# 7. RANDOMIZED SYNTHETIC POLICY VALIDATION
# ============================================================

rng = np.random.default_rng(42)

random_cases = 200
random_comparisons = 0

random_profiles = []

for case in range(random_cases):

    n = int(rng.integers(10, 201))

    ids = np.array([
        f"SYN_{i:04d}" for i in range(n)
    ])

    pm = rng.random(n) < rng.uniform(0.2, 1.0)
    fm = pm & (rng.random(n) < 0.6)

    fine_loss = np.where(
        fm, rng.uniform(0, 1, n), np.nan
    )

    parent_loss = np.where(
        pm, rng.uniform(0, 1, n), np.nan
    )

    def synthetic_score(loss, mask):

        return np.where(
            mask,
            np.clip(
                loss + rng.normal(0, 0.15, n),
                0, 1
            ),
            np.nan
        )

    d04 = choose_actions(
        synthetic_score(fine_loss, fm),
        synthetic_score(parent_loss, pm),
        fm, pm, ids,
        policy="S04",
        role="synthetic"
    )

    d05 = choose_actions(
        synthetic_score(fine_loss, fm),
        synthetic_score(parent_loss, pm),
        fm, pm, ids,
        policy="S05",
        role="synthetic"
    )

    check(
        f"Random case {case}: matched availability",
        validate_matched_availability(d04, d05)
    )

    for budget in [
        0.1, 0.25, 0.4,
        0.6, 0.7, 0.8, 0.9, 1.0
    ]:

        results = []

        for decision in [d04, d05]:

            result = apply_coverage_budget(
                decision,
                budget,
                role="synthetic"
            )

            risk = realized_selective_risk(
                result,
                fine_loss,
                parent_loss,
                fm,
                pm,
                role="synthetic"
            )

            expected_feasible = (
                result["required_records"]
                <= int(pm.sum())
            )

            check(
                f"Random {case}/{budget}/{decision['policy']}: feasibility",
                result["feasible"] == expected_feasible
            )

            if expected_feasible:

                retained = result["retained"]
                actions = result["final_action"]

                check(
                    f"Random {case}/{budget}/{decision['policy']}: valid selection",
                    retained.sum()
                    == result["required_records"]
                    and not np.any(retained & ~pm)
                    and not np.any(
                        (actions == "FINE") & ~fm
                    )
                    and np.isfinite(risk)
                    and 0 <= risk <= 1
                )

                manual = [
                    fine_loss[i]
                    if actions[i] == "FINE"
                    else parent_loss[i]
                    for i in np.flatnonzero(retained)
                ]

                check(
                    f"Random {case}/{budget}/{decision['policy']}: risk reproduction",
                    np.isclose(
                        risk,
                        np.mean(manual),
                        atol=1e-12,
                        rtol=0
                    )
                )

            else:

                check(
                    f"Random {case}/{budget}/{decision['policy']}: undefined risk",
                    np.isnan(risk)
                    and not result["selection_valid"]
                )

            results.append(result)

        check(
            f"Random {case}/{budget}: matched coverage feasibility",
            results[0]["feasible"]
            == results[1]["feasible"]
            and results[0]["required_records"]
            == results[1]["required_records"]
        )

        random_comparisons += 1

        random_profiles.append({
            "synthetic_case": case,
            "population_records": n,
            "coverage_target": budget,
            "eligible_records": int(pm.sum()),
            "required_records":
                results[0]["required_records"],
            "feasible": results[0]["feasible"],
            "synthetic_only": True
        })

check(
    "Expected randomized comparisons",
    random_comparisons == 1600
)

save_csv(
    T / "07_randomized_policy_validation_profiles.csv",
    random_profiles
)


# ============================================================
# 8. SYNTHETIC RISK-COVERAGE DEMONSTRATION
# ============================================================

n = 100

ids = np.array([
    f"DEMO_{i:03d}" for i in range(n)
])

fm = np.arange(n) < 60
pm = np.arange(n) < 85

fine_losses = np.where(
    fm,
    rng.choice([0.0, 0.5, 1.0], n),
    np.nan
)

parent_losses = np.where(
    pm,
    rng.choice([0.5, 0.75, 1.0], n),
    np.nan
)

decisions = choose_actions(
    np.where(
        fm,
        np.clip(
            fine_losses + rng.normal(0, 0.15, n),
            0, 1
        ),
        np.nan
    ),
    np.where(
        pm,
        np.clip(
            parent_losses + rng.normal(0, 0.15, n),
            0, 1
        ),
        np.nan
    ),
    fm,
    pm,
    ids,
    policy="S04",
    role="synthetic"
)

demo_profiles = []

for percent in range(1, 101):

    budget = Fraction(percent, 100)

    result = apply_coverage_budget(
        decisions,
        budget,
        role="synthetic"
    )

    risk = realized_selective_risk(
        result,
        fine_losses,
        parent_losses,
        fm,
        pm,
        role="synthetic"
    )

    actions = result["final_action"]

    demo_profiles.append({
        "coverage_target": float(budget),
        "feasible": result["feasible"],
        "achieved_coverage": result["achieved_coverage"],
        "realized_risk": risk,
        "fine_actions": int((actions == "FINE").sum())
            if result["feasible"] else np.nan,
        "parent_actions": int((actions == "PARENT").sum())
            if result["feasible"] else np.nan,
        "review_actions": int((actions == "REVIEW").sum())
            if result["feasible"] else np.nan,
        "synthetic_only": True
    })

demo = pd.DataFrame(demo_profiles)

check(
    "Synthetic feasible coverage ceiling",
    demo["feasible"].sum() == 85
    and demo.loc[
        ~demo["feasible"], "realized_risk"
    ].isna().all()
)

save_csv(
    T / "07_synthetic_risk_coverage_demonstration.csv",
    demo
)

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

valid = demo.loc[demo["feasible"]]

plt.figure(figsize=(9, 5))

plt.plot(
    valid["achieved_coverage"] * 100,
    valid["realized_risk"],
    label="Synthetic selective risk"
)

plt.axvline(
    80,
    linestyle="--",
    color="gray",
    label="Registered primary target"
)

plt.axvspan(
    85, 100,
    alpha=0.15,
    color="red",
    label="Infeasible coverage"
)

plt.xlim(0, 100)
plt.ylim(0, 1)
plt.xlabel("Coverage (%)")
plt.ylabel("Realized risk")
plt.title("Synthetic Risk-Coverage Demonstration")
plt.legend()

save_figure(
    "07_synthetic_risk_coverage_curve.png"
)


plt.figure(figsize=(9, 5))

plt.stackplot(
    valid["achieved_coverage"] * 100,
    valid["fine_actions"],
    valid["parent_actions"],
    valid["review_actions"],
    labels=["FINE", "PARENT", "REVIEW"],
    alpha=0.8
)

plt.xlim(0, 100)
plt.ylim(0, 100)
plt.xlabel("Coverage (%)")
plt.ylabel("Synthetic records")
plt.title("Synthetic Selective Action Allocation")
plt.legend(loc="upper right")

save_figure(
    "07_synthetic_action_allocation.png"
)


# ============================================================
# 9. SELECTIVE POLICY CONTRACT
# ============================================================

save_json(
    C / "07_selective_policy_contract.json",
    {
        "research_name": "DSHC",
        "research_question": "RQ3",

        "primary_comparison": ["S04", "S05"],

        "policy_models": {
            "S04": {
                "FINE": "AR01",
                "PARENT": "AR02"
            },
            "S05": {
                "FINE": "AR03",
                "PARENT": "AR04"
            }
        },

        "primary_coverage_target": 0.8,
        "primary_coverage_target_changed": False,

        "registered_coverage_budgets": [
            0.6, 0.7, 0.8, 0.9, 1.0
        ],

        "action_selection":
            "Minimum estimated eligible action loss",

        "equal_risk_tie_break": "FINE",

        "retention_ranking":
            "Ascending preferred action risk",

        "ranking_tie_break":
            "Ascending requirement ID",

        "coverage_denominator":
            "All evaluation requirements",

        "coverage_count_rule":
            "ceil(coverage * population_records)",

        "infeasible_coverage":
            "Undefined risk; invalid selection reported",

        "unavailable_action_risk": "NaN",
        "unavailable_action_loss": "NaN",

        "matched_action_availability_required": True,

        "synthetic_validation_only": True,
        "randomized_synthetic_cases": random_cases,
        "randomized_policy_comparisons": random_comparisons,

        "additional_synthetic_budgets_are_diagnostic": True,

        "frozen_policy_evidence_recovered": True,

        "frozen_candidate_utility_reconciled": True,
        "frozen_loss_utility_reconciled": True,

        "full_frozen_inference_reconciliation_pending": True,
        "common_range_aurc_implementation_pending": True,
        "calibration_threshold_implementation_pending": True,
        "secondary_policy_integration_pending": True,
        "bootstrap_occurrence_handling_pending": True,

        "empirical_models_executed": False,
        "empirical_diagnostic_scores_used": False,
        "empirical_policy_selection_performed": False,

        "independent_evaluation_performed": False,
        "formal_hypothesis_testing_authorized": False,
        "reserved_calibration_access_authorized": False,
        "outer_test_execution_authorized": False
    }
)


# ============================================================
# 10. ARTIFACT PRESERVATION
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
    "Two synthetic figures generated",
    sum(path.suffix == ".png" for path in SAVED) == 2
)

save_csv(
    T / "07_selective_policy_validation_checks.csv",
    CHECKS
)


# ============================================================
# 11. FINAL REPORT AND MANIFEST
# ============================================================

report = f"""
========================================================================
07 | FINAL SELECTIVE POLICY VALIDATION SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Action-risk models registered : 12
Primary policies implemented  : 2
Randomized synthetic cases    : {random_cases}
Randomized policy comparisons : {random_comparisons}
Synthetic coverage points     : {len(demo)}
Feasible synthetic points     : {int(demo["feasible"].sum())}
Frozen utility interfaces     : {len(utility_interfaces)}
Figures generated             : 2
Validation checks             : {len(CHECKS)}
Failed validation checks      : 0

RESEARCH STATUS
S04/S05 decision mechanism    : IMPLEMENTED
Minimum-risk action selection : VALIDATED
FINE action tie-breaking      : VALIDATED
Deterministic retention       : VALIDATED
Matched action availability   : VALIDATED
Ineligible action handling    : VALIDATED
Infeasible coverage handling  : VALIDATED
Synthetic risk calculation    : VALIDATED
Frozen inference integration  : PENDING
Secondary policy integration  : PENDING
Empirical models executed     : NO
Empirical policy selection    : NOT PERFORMED
Primary coverage target       : 80% PRESERVED
Primary hypothesis H3         : UNTESTED
Independent evaluation        : NOT PERFORMED
Formal hypothesis testing     : BLOCKED
Reserved calibration access   : BLOCKED
Outer test access             : BLOCKED
Frozen artifacts modified     : NO
"""

report_path = (
    OUT / "reports/07_selective_policy_validation_report.txt"
)

report_path.write_text(report)
SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 7,
    "script": "07",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,

    "registered_action_risk_models": 12,
    "primary_policies_implemented": 2,

    "randomized_synthetic_cases": random_cases,
    "randomized_policy_comparisons": random_comparisons,

    "synthetic_coverage_points": len(demo),
    "feasible_synthetic_coverage_points":
        int(demo["feasible"].sum()),

    "frozen_utility_interfaces_recovered":
        len(utility_interfaces),

    "figures_generated": 2,

    "selective_policy_implementation_completed": True,
    "synthetic_policy_validation_completed": True,

    "minimum_risk_action_selection_validated": True,
    "deterministic_retention_validated": True,
    "matched_action_availability_validated": True,
    "ineligible_action_handling_validated": True,
    "infeasible_coverage_handling_validated": True,
    "synthetic_risk_calculation_validated": True,

    "full_frozen_inference_reconciliation_completed": False,
    "secondary_policy_integration_completed": False,

    "primary_comparison": ["S04", "S05"],
    "primary_coverage_target": 0.8,
    "primary_coverage_target_changed": False,

    "empirical_models_executed": False,
    "empirical_diagnostic_scores_used": False,

    "policy_selection_performed": False,
    "additional_model_training_performed": False,

    "independent_evaluation_performed": False,
    "empirical_hypotheses_tested": False,

    "formal_hypothesis_testing_authorized": False,
    "outer_test_execution_authorized": False,
    "reserved_calibration_access_authorized": False,

    "frozen_artifacts_modified": False,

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

save_json(manifest_path, manifest)

print(report)
