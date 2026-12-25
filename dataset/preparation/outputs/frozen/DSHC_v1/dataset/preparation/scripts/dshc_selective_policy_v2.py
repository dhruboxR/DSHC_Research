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
