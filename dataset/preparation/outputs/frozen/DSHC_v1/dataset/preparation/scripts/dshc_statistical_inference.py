import numpy as np

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score
)


def validate_vector(values, name):

    array = np.asarray(values)

    if array.ndim != 1 or len(array) == 0:

        raise ValueError(
            f"{name} must be a nonempty vector."
        )

    return array


def validate_binary(values):

    array = validate_vector(values, "Binary targets")

    if not np.isin(array, [0, 1]).all():

        raise ValueError("Invalid binary targets.")

    return array.astype(int)


def validate_scores(values):

    array = validate_vector(
        values, "Prediction scores"
    ).astype(float)

    if not np.isfinite(array).all():

        raise ValueError("Nonfinite scores.")

    if np.any(array < 0) or np.any(array > 1):

        raise ValueError("Scores outside [0, 1].")

    return array


def safe_ap(y, score, sample_weight=None):

    y = validate_binary(y)
    score = validate_scores(score)

    if y.shape != score.shape:

        raise ValueError("Shape mismatch.")

    if len(np.unique(y)) < 2:

        return np.nan

    return float(
        average_precision_score(
            y,
            score,
            sample_weight=sample_weight
        )
    )


def safe_auroc(y, score, sample_weight=None):

    y = validate_binary(y)
    score = validate_scores(score)

    if y.shape != score.shape:

        raise ValueError("Shape mismatch.")

    if len(np.unique(y)) < 2:

        return np.nan

    return float(
        roc_auc_score(
            y,
            score,
            sample_weight=sample_weight
        )
    )


def brier_score(y, score):

    y = validate_binary(y)
    score = validate_scores(score)

    if y.shape != score.shape:

        raise ValueError("Shape mismatch.")

    return float(np.mean((y - score) ** 2))


def marginal_risk_difference(exposure, outcome):

    exposure = validate_binary(exposure)
    outcome = validate_binary(outcome)

    if exposure.shape != outcome.shape:

        raise ValueError("Shape mismatch.")

    if len(np.unique(exposure)) < 2:

        return np.nan

    return float(
        outcome[exposure == 1].mean()
        - outcome[exposure == 0].mean()
    )


def cluster_bootstrap_indices(
    groups,
    strata,
    n_bootstrap=10000,
    seed=2026
):

    groups = validate_vector(groups, "Groups").astype(str)
    strata = validate_vector(strata, "Strata").astype(str)

    if groups.shape != strata.shape:

        raise ValueError("Group and stratum shape mismatch.")

    if n_bootstrap < 1:

        raise ValueError("Invalid bootstrap count.")

    for group in np.unique(groups):

        if len(np.unique(strata[groups == group])) != 1:

            raise ValueError(
                "A leakage component crosses strata."
            )

    rng = np.random.default_rng(seed)

    strata_members = {}

    for stratum in np.unique(strata):

        group_ids = np.unique(
            groups[strata == stratum]
        )

        strata_members[stratum] = [
            np.flatnonzero(groups == group)
            for group in group_ids
        ]

    for _ in range(n_bootstrap):

        selected = []

        for members in strata_members.values():

            choices = rng.integers(
                0,
                len(members),
                size=len(members)
            )

            selected.extend(
                members[index]
                for index in choices
            )

        yield np.concatenate(selected)


def paired_cluster_bootstrap(
    groups,
    strata,
    statistic,
    n_bootstrap=10000,
    confidence=0.95,
    seed=2026,
    minimum_valid_fraction=0.95
):

    if not 0 < confidence < 1:

        raise ValueError("Invalid confidence level.")

    if not 0 < minimum_valid_fraction <= 1:

        raise ValueError("Invalid valid-replicate fraction.")

    groups = validate_vector(groups, "Groups")
    strata = validate_vector(strata, "Strata")

    point = float(
        statistic(np.arange(len(groups)))
    )

    values = []

    for indices in cluster_bootstrap_indices(
        groups,
        strata,
        n_bootstrap=n_bootstrap,
        seed=seed
    ):

        value = float(statistic(indices))

        if np.isfinite(value):

            values.append(value)

    values = np.asarray(values, dtype=float)

    valid_fraction = len(values) / n_bootstrap

    result = {
        "point_estimate": point,
        "requested_replicates": n_bootstrap,
        "valid_replicates": len(values),
        "undefined_replicates": n_bootstrap - len(values),
        "valid_fraction": valid_fraction,
        "ci_lower": np.nan,
        "ci_upper": np.nan,
        "interval_available": False
    }

    if (
        len(values) > 0
        and np.isfinite(point)
        and valid_fraction >= minimum_valid_fraction
    ):

        alpha = 1 - confidence

        lower, upper = np.quantile(
            values,
            [alpha / 2, 1 - alpha / 2]
        )

        result.update({
            "ci_lower": float(lower),
            "ci_upper": float(upper),
            "interval_available": True
        })

    return result, values


def paired_binary_metric_difference(
    y,
    baseline_scores,
    proposed_scores,
    groups,
    strata,
    metric="average_precision",
    **bootstrap_kwargs
):

    y = validate_binary(y)

    baseline = validate_scores(baseline_scores)
    proposed = validate_scores(proposed_scores)

    if not (
        len(y)
        == len(baseline)
        == len(proposed)
        == len(groups)
        == len(strata)
    ):

        raise ValueError("Paired input lengths differ.")

    metrics = {
        "average_precision": safe_ap,
        "auroc": safe_auroc,
        "brier": brier_score
    }

    if metric not in metrics:

        raise ValueError("Unknown metric.")

    metric_fn = metrics[metric]

    direction = -1 if metric == "brier" else 1

    def statistic(indices):

        baseline_value = metric_fn(
            y[indices],
            baseline[indices]
        )

        proposed_value = metric_fn(
            y[indices],
            proposed[indices]
        )

        return direction * (
            proposed_value - baseline_value
        )

    return paired_cluster_bootstrap(
        groups,
        strata,
        statistic,
        **bootstrap_kwargs
    )


def equal_component_mean(values, groups):

    values = validate_vector(
        values, "Values"
    ).astype(float)

    groups = validate_vector(groups, "Groups")

    if values.shape != groups.shape:

        raise ValueError("Shape mismatch.")

    if not np.isfinite(values).all():

        raise ValueError("Nonfinite values.")

    means = [
        values[groups == group].mean()
        for group in np.unique(groups)
    ]

    return float(np.mean(means))


def hierarchical_micro_f1(
    gold_parents,
    gold_children,
    predicted_parents,
    predicted_children,
    incidence
):

    gp = np.asarray(gold_parents)
    gc = np.asarray(gold_children)
    pp = np.asarray(predicted_parents)
    pc = np.asarray(predicted_children)

    incidence = np.asarray(incidence)

    for array in [gp, gc, pp, pc, incidence]:

        if array.ndim != 2:

            raise ValueError("Expected binary matrices.")

        if not np.isin(array, [0, 1]).all():

            raise ValueError("Invalid binary matrix.")

    if gp.shape != pp.shape or gc.shape != pc.shape:

        raise ValueError("Prediction shape mismatch.")

    if len(gp) != len(gc) or len(gp) == 0:

        raise ValueError("Invalid requirement dimensions.")

    if incidence.shape != (gp.shape[1], gc.shape[1]):

        raise ValueError("Invalid hierarchy dimensions.")

    if not np.all(incidence.sum(axis=0) == 1):

        raise ValueError("Each child must have one parent.")

    gp = np.maximum(
        gp,
        (gc @ incidence.T > 0).astype(int)
    )

    pp = np.maximum(
        pp,
        (pc @ incidence.T > 0).astype(int)
    )

    gold = np.concatenate([gp, gc], axis=1)

    predicted = np.concatenate([pp, pc], axis=1)

    return float(
        f1_score(
            gold,
            predicted,
            average="micro",
            zero_division=0
        )
    )


def holm_adjust(p_values):

    p_values = validate_vector(
        p_values, "P-values"
    ).astype(float)

    if not np.isfinite(p_values).all():

        raise ValueError("Undefined p-values.")

    if np.any(p_values < 0) or np.any(p_values > 1):

        raise ValueError("Invalid p-values.")

    count = len(p_values)

    order = np.argsort(
        p_values,
        kind="stable"
    )

    sorted_p = p_values[order]

    adjusted = np.maximum.accumulate(
        sorted_p * (
            count - np.arange(count)
        )
    )

    adjusted = np.minimum(adjusted, 1.0)

    result = np.empty(count, dtype=float)

    result[order] = adjusted

    return result


def fixed_budget_risk(
    losses,
    scores,
    eligible,
    ids,
    coverage
):

    losses = validate_scores(losses)
    scores = validate_scores(scores)
    eligible = validate_binary(eligible).astype(bool)
    ids = validate_vector(ids, "Identifiers").astype(str)

    n = len(losses)

    if not (
        n == len(scores) == len(eligible) == len(ids)
    ):

        raise ValueError("Input length mismatch.")

    if not 0 < coverage <= 1:

        raise ValueError("Invalid target coverage.")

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

    # IDs resolve score ties.
    # Repeated bootstrap records receive a stable
    # occurrence-level tie breaker.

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

    baseline_losses = validate_scores(baseline_losses)
    proposed_losses = validate_scores(proposed_losses)

    baseline_scores = validate_scores(baseline_scores)
    proposed_scores = validate_scores(proposed_scores)

    baseline_eligible = validate_binary(baseline_eligible)
    proposed_eligible = validate_binary(proposed_eligible)

    ids = validate_vector(ids, "Identifiers").astype(str)
    strata = validate_vector(strata, "Strata")

    if not (
        len(baseline_losses)
        == len(proposed_losses)
        == len(baseline_scores)
        == len(proposed_scores)
        == len(baseline_eligible)
        == len(proposed_eligible)
        == len(ids)
        == len(groups)
        == len(strata)
    ):

        raise ValueError("Paired input lengths differ.")

    if len(np.unique(ids)) != len(ids):

        raise ValueError("Input identifiers must be unique.")

    def statistic(indices):

        weighted_difference = 0.0
        retained_total = 0

        # Apply the coverage budget separately inside
        # each outer fold. Do not assume risk scores from
        # different fitted models have identical scales.

        for fold in np.unique(strata[indices]):

            selected = indices[
                strata[indices] == fold
            ]

            baseline = fixed_budget_risk(
                baseline_losses[selected],
                baseline_scores[selected],
                baseline_eligible[selected],
                ids[selected],
                coverage
            )

            proposed = fixed_budget_risk(
                proposed_losses[selected],
                proposed_scores[selected],
                proposed_eligible[selected],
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
