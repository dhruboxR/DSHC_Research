import numpy as np

from sklearn.metrics import (
    f1_score,
    matthews_corrcoef,
    average_precision_score,
    roc_auc_score
)


def validate_binary_matrix(values):

    array = np.asarray(values)

    if array.ndim != 2:
        raise ValueError("Expected a two-dimensional matrix.")

    if not np.isin(array, [0, 1]).all():
        raise ValueError("Nonbinary target values.")

    return array.astype(int)


def validate_probabilities(values):

    array = np.asarray(values, dtype=float)

    if not np.isfinite(array).all():
        raise ValueError("Nonfinite probabilities.")

    if np.any(array < 0) or np.any(array > 1):
        raise ValueError("Probabilities outside [0, 1].")

    return array


def safe_binary_metrics(y, p, threshold=0.5):

    y = np.asarray(y)
    p = validate_probabilities(p)

    if y.ndim != 1 or y.shape != p.shape:
        raise ValueError("Invalid binary target shape.")

    if not len(y):
        raise ValueError("Empty binary evaluation population.")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid binary targets.")

    predicted = (p >= threshold).astype(int)

    clipped = np.clip(
        p,
        1e-12,
        1 - 1e-12
    )

    both_classes = len(np.unique(y)) == 2

    return {
        "records": len(y),
        "positive_prevalence": float(y.mean()),

        "average_precision": (
            float(average_precision_score(y, p))
            if both_classes else np.nan
        ),

        "auroc": (
            float(roc_auc_score(y, p))
            if both_classes else np.nan
        ),

        "f1": float(
            f1_score(
                y,
                predicted,
                zero_division=0
            )
        ),

        "mcc": (
            float(matthews_corrcoef(y, predicted))
            if both_classes else np.nan
        ),

        "brier_score": float(
            np.mean((p - y) ** 2)
        ),

        "log_loss": float(
            -np.mean(
                y * np.log(clipped)
                + (1 - y) * np.log(1 - clipped)
            )
        )
    }


def multilabel_metrics(
    y,
    predicted,
    probabilities=None,
    training_supported=None
):

    y = validate_binary_matrix(y)

    predicted = validate_binary_matrix(predicted)

    if y.shape != predicted.shape:
        raise ValueError("Target shape mismatch.")

    if y.shape[0] == 0 or y.shape[1] == 0:
        raise ValueError("Empty evaluation matrix.")

    intersection = (
        (y == 1) & (predicted == 1)
    ).sum(axis=1)

    union = (
        (y == 1) | (predicted == 1)
    ).sum(axis=1)

    jaccard = np.divide(
        intersection,
        union,
        out=np.ones(len(y), dtype=float),
        where=union > 0
    )

    observed = y.sum(axis=0) > 0

    result = {
        "micro_f1": float(
            f1_score(
                y,
                predicted,
                average="micro",
                zero_division=0
            )
        ),

        "macro_f1_fixed_taxonomy": float(
            f1_score(
                y,
                predicted,
                average="macro",
                zero_division=0
            )
        ),

        "macro_f1_observed": (
            float(
                f1_score(
                    y[:, observed],
                    predicted[:, observed],
                    average="macro",
                    zero_division=0
                )
            )
            if observed.any() else np.nan
        ),

        "exact_match": float(
            np.all(y == predicted, axis=1).mean()
        ),

        "sample_jaccard": float(jaccard.mean()),

        "hamming_loss": float(
            np.mean(y != predicted)
        ),

        "micro_mcc": float(
            matthews_corrcoef(
                y.ravel(),
                predicted.ravel()
            )
        ),

        "empty_prediction_rate": float(
            (predicted.sum(axis=1) == 0).mean()
        ),

        "observed_label_count": int(observed.sum()),

        "taxonomy_dimensions": y.shape[1]
    }

    if training_supported is not None:

        mask = np.asarray(
            training_supported,
            dtype=bool
        )

        if mask.shape != (y.shape[1],):

            raise ValueError(
                "Training support mask shape mismatch."
            )

        result["macro_f1_training_supported"] = (
            float(
                f1_score(
                    y[:, mask],
                    predicted[:, mask],
                    average="macro",
                    zero_division=0
                )
            )
            if mask.any() else np.nan
        )

    if probabilities is not None:

        probabilities = validate_probabilities(
            probabilities
        )

        if probabilities.shape != y.shape:

            raise ValueError(
                "Probability matrix shape mismatch."
            )

        result["micro_brier"] = float(
            np.mean((probabilities - y) ** 2)
        )

        average_precisions = []

        for column in range(y.shape[1]):

            if len(np.unique(y[:, column])) == 2:

                average_precisions.append(
                    average_precision_score(
                        y[:, column],
                        probabilities[:, column]
                    )
                )

        result["macro_average_precision"] = (
            float(np.mean(average_precisions))
            if average_precisions else np.nan
        )

        result["ap_evaluable_label_count"] = len(
            average_precisions
        )

    return result


def ancestor_closure(
    parent_predictions,
    child_predictions,
    incidence
):

    parents = validate_binary_matrix(
        parent_predictions
    )

    children = validate_binary_matrix(
        child_predictions
    )

    incidence = np.asarray(incidence, dtype=int)

    ancestors = (
        children @ incidence.T > 0
    ).astype(int)

    if parents.shape != ancestors.shape:
        raise ValueError("Hierarchy dimensions differ.")

    return np.maximum(parents, ancestors)


def hierarchy_violation_rate(
    parent_predictions,
    child_predictions,
    incidence
):

    parents = validate_binary_matrix(
        parent_predictions
    )

    closed = ancestor_closure(
        parents,
        child_predictions,
        incidence
    )

    return float(
        np.any(parents != closed, axis=1).mean()
    )


def classification_error_targets(
    gold_parents,
    gold_children,
    predicted_parents,
    predicted_children,
    incidence
):

    gp = validate_binary_matrix(gold_parents)
    gc = validate_binary_matrix(gold_children)

    pp = validate_binary_matrix(predicted_parents)
    pc = validate_binary_matrix(predicted_children)

    if gp.shape != pp.shape or gc.shape != pc.shape:

        raise ValueError("Prediction shape mismatch.")

    gp_closed = ancestor_closure(
        gp, gc, incidence
    )

    pp_closed = ancestor_closure(
        pp, pc, incidence
    )

    intersection = (
        (gc == 1) & (pc == 1)
    ).sum(axis=1)

    union = (
        (gc == 1) | (pc == 1)
    ).sum(axis=1)

    jaccard = np.divide(
        intersection,
        union,
        out=np.ones(len(gc), dtype=float),
        where=union > 0
    )

    return {
        "child_exact_set_error": (
            np.any(gc != pc, axis=1).astype(int)
        ),

        "parent_exact_set_error": (
            np.any(gp != pp, axis=1).astype(int)
        ),

        "hierarchical_exact_set_error": (
            (
                np.any(gp_closed != pp_closed, axis=1)
                | np.any(gc != pc, axis=1)
            ).astype(int)
        ),

        "child_omission_error": (
            np.any(
                (gc == 1) & (pc == 0),
                axis=1
            ).astype(int)
        ),

        "child_commission_error": (
            np.any(
                (gc == 0) & (pc == 1),
                axis=1
            ).astype(int)
        ),

        "child_jaccard_loss": 1 - jaccard
    }


def nonredundant_prediction(
    predicted_labels,
    child_to_parent
):

    prediction = set(predicted_labels)

    ancestors = {
        child_to_parent[label]
        for label in prediction
        if label in child_to_parent
    }

    return prediction - ancestors


def hierarchical_decision_loss(
    gold_children,
    predicted_labels,
    child_to_parent,
    backoff_cost=0.5
):

    if not 0 < backoff_cost < 1:
        raise ValueError("Invalid back-off cost.")

    gold = set(gold_children)

    if not gold:
        raise ValueError("Gold child set cannot be empty.")

    child_universe = set(child_to_parent)
    parent_universe = set(child_to_parent.values())

    if not gold <= child_universe:
        raise ValueError("Unknown gold child label.")

    prediction = nonredundant_prediction(
        predicted_labels,
        child_to_parent
    )

    if not prediction <= (
        child_universe | parent_universe
    ):
        raise ValueError("Unknown predicted label.")

    predicted_children = (
        prediction & child_universe
    )

    predicted_parents = (
        prediction & parent_universe
    )

    exact_matches = gold & predicted_children

    remaining_gold = gold - exact_matches

    # A parent-only prediction receives partial credit
    # for at most one unmatched gold child.
    #
    # Predicting a parent must not satisfy every
    # omitted child within that branch.

    matched_backoffs = 0
    matched_parent_labels = set()

    for parent in sorted(predicted_parents):

        candidates = sorted(
            child for child in remaining_gold
            if child_to_parent[child] == parent
        )

        if candidates:

            remaining_gold.remove(candidates[0])

            matched_backoffs += 1
            matched_parent_labels.add(parent)

    missed_children = len(remaining_gold)

    false_predictions = len(
        predicted_children - gold
    ) + len(
        predicted_parents - matched_parent_labels
    )

    numerator = (
        missed_children
        + false_predictions
        + backoff_cost * matched_backoffs
    )

    denominator = (
        len(gold)
        + len(prediction)
        - len(exact_matches)
        - matched_backoffs
    )

    loss = numerator / denominator

    assert 0 <= loss <= 1

    return {
        "loss": float(loss),
        "exact_matches": len(exact_matches),
        "matched_backoffs": matched_backoffs,
        "missed_children": missed_children,
        "false_predictions": false_predictions
    }


def selective_metrics(
    gold_sets,
    predicted_sets,
    retained,
    child_to_parent,
    backoff_cost=0.5,
    review_cost=0.5
):

    retained = np.asarray(retained)

    if not np.isin(retained, [0, 1]).all():
        raise ValueError("Invalid retention indicators.")

    retained = retained.astype(bool)

    n = len(gold_sets)

    if n == 0:
        raise ValueError("Empty evaluation population.")

    if len(predicted_sets) != n or len(retained) != n:
        raise ValueError("Selective input length mismatch.")

    if not 0 <= review_cost <= 1:
        raise ValueError("Invalid review cost.")

    losses = []
    emitted_children = 0
    emitted_total = 0
    correct_children = 0
    backoff_records = 0

    child_universe = set(child_to_parent)
    total_gold_children = sum(
        len(set(labels)) for labels in gold_sets
    )

    for i in range(n):

        if not retained[i]:
            continue

        prediction = nonredundant_prediction(
            predicted_sets[i],
            child_to_parent
        )

        if not prediction:

            raise ValueError(
                "An empty selective output must be deferred."
            )

        result = hierarchical_decision_loss(
            gold_sets[i],
            prediction,
            child_to_parent,
            backoff_cost=backoff_cost
        )

        losses.append(result["loss"])

        children = prediction & child_universe

        emitted_children += len(children)
        emitted_total += len(prediction)

        correct_children += len(
            children & set(gold_sets[i])
        )

        backoff_records += int(
            bool(prediction - child_universe)
        )

    retained_count = int(retained.sum())
    deferred_count = n - retained_count

    return {
        "records": n,
        "retained_records": retained_count,
        "deferred_records": deferred_count,
        "coverage": retained_count / n,
        "review_rate": deferred_count / n,

        "selective_risk": (
            float(np.mean(losses))
            if losses else np.nan
        ),

        "specificity": (
            emitted_children / emitted_total
            if emitted_total else np.nan
        ),

        "correct_child_recall": (
            correct_children / total_gold_children
            if total_gold_children else np.nan
        ),

        "backoff_rate": (
            backoff_records / retained_count
            if retained_count else np.nan
        ),

        "overall_decision_cost": float(
            (
                sum(losses)
                + review_cost * deferred_count
            ) / n
        )
    }


def risk_coverage_curve(
    losses,
    risk_scores,
    requirement_ids
):

    losses = np.asarray(losses, dtype=float)
    scores = np.asarray(risk_scores, dtype=float)
    ids = np.asarray(requirement_ids, dtype=str)

    if not (
        losses.ndim == scores.ndim == ids.ndim == 1
    ):

        raise ValueError("Expected one-dimensional arrays.")

    if not len(losses):
        raise ValueError("Empty risk-coverage inputs.")

    if not len(losses) == len(scores) == len(ids):

        raise ValueError("Risk-coverage length mismatch.")

    if len(set(ids)) != len(ids):

        raise ValueError("Duplicate requirement identifiers.")

    if not np.isfinite(losses).all():

        raise ValueError("Invalid decision losses.")

    if not np.isfinite(scores).all():

        raise ValueError("Invalid risk scores.")

    if np.any(losses < 0) or np.any(losses > 1):

        raise ValueError("Loss outside [0, 1].")

    # Lower predicted risk is retained first.
    # Requirement ID provides deterministic tie-breaking.

    order = np.lexsort((ids, scores))

    sorted_losses = losses[order]

    counts = np.arange(
        1,
        len(losses) + 1
    )

    coverage = counts / len(losses)

    risks = np.cumsum(
        sorted_losses
    ) / counts

    return {
        "coverage": coverage,
        "risk": risks,
        "aurc": float(risks.mean()),
        "order": order
    }
