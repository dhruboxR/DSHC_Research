import numpy as np
import pandas as pd

from dshc_adjusted_association import fit_adjusted


def prepare_clusters(frame):

    required = {"outer_fold", "leakage_group"}

    if not required <= set(frame.columns):
        raise ValueError("Missing cluster metadata")

    if frame[list(required)].isna().any().any():
        raise ValueError("Missing cluster identifiers")

    frame = frame.reset_index(drop=True)

    # Each component must belong to exactly one
    # outer evaluation fold.
    #
    # Repeated development OOF slots must not be passed
    # directly to this inference procedure.

    membership = (
        frame.groupby("leakage_group")["outer_fold"]
        .nunique()
    )

    if membership.gt(1).any():
        raise ValueError(
            "Components span multiple outer folds"
        )

    if "requirementID" in frame.columns:

        if not frame["requirementID"].is_unique:
            raise ValueError(
                "Duplicate evaluation requirement IDs"
            )

    clusters = {}

    for fold, subset in frame.groupby("outer_fold"):

        groups = []

        for _, group in subset.groupby(
            "leakage_group", sort=True
        ):

            groups.append(
                group.index.to_numpy(dtype=int)
            )

        if len(groups) < 2:
            raise ValueError(
                "Insufficient clusters within fold"
            )

        clusters[fold] = groups

    return frame, clusters


def draw_cluster_indices(clusters, rng):

    sampled = []

    for fold in sorted(clusters):

        groups = clusters[fold]

        selections = rng.integers(
            0, len(groups), size=len(groups)
        )

        sampled.extend(
            groups[index] for index in selections
        )

    return np.concatenate(sampled)


def bootstrap_scalar(
    frame,
    statistic,
    replicates=10000,
    seed=2026,
    minimum_valid_fraction=0.95,
    confidence=0.95,
    adjusted_confidence=1 - 0.05 / 3
):

    frame, clusters = prepare_clusters(frame)

    if replicates < 1:
        raise ValueError("Invalid replicate count")

    point = float(statistic(frame))

    if not np.isfinite(point):

        return {
            "status": "POINT_ESTIMATE_INFEASIBLE",
            "point_estimate": None,
            "valid_replicates": 0,
            "requested_replicates": replicates,
            "valid_fraction": 0.0
        }

    rng = np.random.default_rng(seed)

    estimates = []

    for _ in range(replicates):

        indices = draw_cluster_indices(
            clusters, rng
        )

        sample = frame.iloc[indices]

        value = float(statistic(sample))

        if np.isfinite(value):
            estimates.append(value)

    values = np.asarray(estimates, dtype=float)

    valid_fraction = len(values) / replicates

    result = {
        "point_estimate": point,
        "valid_replicates": len(values),
        "requested_replicates": replicates,
        "valid_fraction": valid_fraction
    }

    if valid_fraction < minimum_valid_fraction:

        result["status"] = "INSUFFICIENT_VALID_REPLICATES"
        return result

    alpha = 1 - confidence
    adjusted_alpha = 1 - adjusted_confidence

    ci = np.quantile(
        values,
        [alpha / 2, 1 - alpha / 2]
    )

    adjusted_ci = np.quantile(
        values,
        [
            adjusted_alpha / 2,
            1 - adjusted_alpha / 2
        ]
    )

    result.update({
        "status": "ESTIMABLE",
        "confidence": confidence,
        "ci_lower": float(ci[0]),
        "ci_upper": float(ci[1]),
        "adjusted_confidence": adjusted_confidence,
        "adjusted_ci_lower": float(adjusted_ci[0]),
        "adjusted_ci_upper": float(adjusted_ci[1])
    })

    return result


def adjusted_risk_difference(
    frame,
    exposure,
    outcome,
    controls
):

    result = fit_adjusted(
        frame=frame,
        exposure=exposure,
        outcome=outcome,
        controls=controls,
        fold_indicators=True
    )

    if result["status"] != "ESTIMABLE":
        return np.nan

    return float(result["risk_difference"])


def unadjusted_risk_difference(
    frame,
    exposure,
    outcome
):

    exposed = frame.loc[
        frame[exposure].eq(1), outcome
    ]

    unexposed = frame.loc[
        frame[exposure].eq(0), outcome
    ]

    if len(exposed) == 0 or len(unexposed) == 0:
        return np.nan

    return float(exposed.mean() - unexposed.mean())
