import numpy as np

from dshc_evaluation_metrics import (
    nonredundant_prediction,
    hierarchical_decision_loss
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

    child_universe = set(
        child_to_parent
    )

    if not parents <= parent_universe:

        raise ValueError(
            "Unknown parent prediction."
        )

    if not children <= child_universe:

        raise ValueError(
            "Unknown child prediction."
        )

    fine = nonredundant_prediction(
        parents | children,
        child_to_parent
    )

    parent = parents | {
        child_to_parent[child]
        for child in children
    }

    return {
        "FINE": fine,
        "PARENT": parent
    }


def construct_action_losses(
    gold_children,
    candidates,
    child_to_parent,
    backoff_cost=0.5
):

    result = {}

    for action in ["FINE", "PARENT"]:

        labels = candidates[action]

        result[action] = (
            hierarchical_decision_loss(
                gold_children,
                labels,
                child_to_parent,
                backoff_cost=backoff_cost
            )["loss"]
            if labels else np.nan
        )

    return result


def choose_automated_action(
    candidates,
    estimated_losses,
    allowed_actions=("FINE", "PARENT")
):

    available = []

    for priority, action in enumerate(
        ["FINE", "PARENT"]
    ):

        if action not in allowed_actions:
            continue

        if not candidates[action]:
            continue

        score = float(
            estimated_losses[action]
        )

        if not np.isfinite(score):

            raise ValueError(
                "Invalid estimated action loss."
            )

        if not 0 <= score <= 1:

            raise ValueError(
                "Estimated loss outside [0, 1]."
            )

        available.append(
            (score, priority, action)
        )

    if not available:

        return {
            "action": "REVIEW",
            "labels": set(),
            "risk_score": np.nan,
            "eligible": False
        }

    score, _, action = min(available)

    return {
        "action": action,
        "labels": set(candidates[action]),
        "risk_score": score,
        "eligible": True
    }


def fixed_budget_retention(
    scores,
    eligible,
    requirement_ids,
    coverage=0.8
):

    scores = np.asarray(scores, dtype=float)

    eligible = np.asarray(eligible)

    if not np.isin(eligible, [0, 1]).all():

        raise ValueError(
            "Invalid eligibility indicators."
        )

    eligible = eligible.astype(bool)

    ids = np.asarray(
        requirement_ids,
        dtype=str
    )

    if not (
        scores.ndim == eligible.ndim == ids.ndim == 1
    ):

        raise ValueError("Expected vectors.")

    n = len(scores)

    if not n or not (
        n == len(eligible) == len(ids)
    ):

        raise ValueError("Invalid input lengths.")

    if len(set(ids)) != n:

        raise ValueError("Duplicate identifiers.")

    if not 0 < coverage <= 1:

        raise ValueError("Invalid coverage.")

    available = np.flatnonzero(eligible)

    if not np.isfinite(scores[available]).all():

        raise ValueError(
            "Invalid eligible prediction scores."
        )

    requested = int(np.ceil(n * coverage))

    retained = np.zeros(n, dtype=bool)

    if len(available) < requested:

        return {
            "feasible": False,
            "retained": None,
            "requested": requested,
            "available": len(available)
        }

    order = np.lexsort((
        ids[available],
        scores[available]
    ))

    retained[
        available[order[:requested]]
    ] = True

    return {
        "feasible": True,
        "retained": retained,
        "requested": requested,
        "available": len(available)
    }


def select_empirical_risk_threshold(
    scores,
    observed_losses,
    eligible,
    target_risk,
    minimum_retained=30
):

    scores = np.asarray(scores, dtype=float)

    losses = np.asarray(
        observed_losses,
        dtype=float
    )

    eligible = np.asarray(eligible)

    if not np.isin(eligible, [0, 1]).all():

        raise ValueError("Invalid eligibility.")

    eligible = eligible.astype(bool)

    if not (
        scores.ndim == losses.ndim == eligible.ndim == 1
    ):

        raise ValueError("Expected vectors.")

    if not len(scores) or not (
        len(scores) == len(losses) == len(eligible)
    ):

        raise ValueError("Invalid input lengths.")

    if not 0 <= target_risk <= 1:

        raise ValueError("Invalid risk target.")

    if minimum_retained < 1:

        raise ValueError("Invalid minimum support.")

    available = np.flatnonzero(eligible)

    if not np.isfinite(scores[available]).all():

        raise ValueError("Invalid calibration scores.")

    if not np.isfinite(losses[available]).all():

        raise ValueError("Invalid calibration losses.")

    if np.any(losses[available] < 0) or np.any(
        losses[available] > 1
    ):

        raise ValueError("Loss outside [0, 1].")

    best = None

    # Search unique calibration score thresholds.
    # All equal scores are retained together.

    for threshold in np.unique(scores[available]):

        retained = eligible & (
            scores <= threshold
        )

        count = int(retained.sum())

        if count < minimum_retained:

            continue

        risk = float(
            losses[retained].mean()
        )

        if risk <= target_risk:

            if best is None or count > best["records"]:

                best = {
                    "threshold": float(threshold),
                    "records": count,
                    "coverage": count / len(scores),
                    "empirical_risk": risk
                }

    if best is None:

        return {
            "feasible": False,
            "threshold": None,
            "records": 0,
            "coverage": 0.0,
            "empirical_risk": np.nan
        }

    return {
        "feasible": True,
        **best
    }


def classify_evidence(
    estimate,
    ci_lower,
    ci_upper,
    minimum_effect
):

    values = np.asarray([
        estimate,
        ci_lower,
        ci_upper,
        minimum_effect
    ], dtype=float)

    if not np.isfinite(values).all():

        return "NOT_ESTIMABLE"

    if ci_lower > ci_upper:

        raise ValueError(
            "Invalid confidence interval."
        )

    if minimum_effect <= 0:

        raise ValueError(
            "Invalid practical effect threshold."
        )

    if ci_upper < 0:

        return "EVIDENCE_OF_NEGATIVE_EFFECT"

    if estimate >= minimum_effect and ci_lower > 0:

        if ci_lower >= minimum_effect:

            return "PRACTICAL_EFFECT_SUPPORTED"

        return "POSITIVE_EFFECT_PRACTICAL_POINT_ESTIMATE"

    if ci_upper < minimum_effect:

        return "PRACTICAL_EFFECT_NOT_SUPPORTED"

    if ci_lower > 0:

        return "POSITIVE_EFFECT_BELOW_PRACTICAL_TARGET"

    return "INCONCLUSIVE"
