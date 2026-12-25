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
