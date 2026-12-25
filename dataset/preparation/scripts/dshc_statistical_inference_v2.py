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
