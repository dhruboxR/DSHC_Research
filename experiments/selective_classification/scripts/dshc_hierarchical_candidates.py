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
