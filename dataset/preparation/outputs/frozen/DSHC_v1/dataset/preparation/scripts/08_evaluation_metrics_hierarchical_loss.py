from pathlib import Path
from datetime import datetime

import hashlib
import json
import importlib.util

import pandas as pd
import numpy as np

# ============================================================
# DSHC RESEARCH
# PHASE 3 | DATASET PREPARATION
# 08 | EVALUATION METRICS AND HIERARCHICAL LOSS
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

EXP = ROOT / "dataset/exploration/outputs"
PREP = ROOT / "dataset/preparation/outputs"

REPORT_DIR = PREP / "reports"
TABLE_DIR = PREP / "tables"
VALIDATED_DIR = PREP / "validated"

PROTOCOL_DIR = ROOT / "documentation/experimental_protocol"

SOURCE = EXP / "validated/Promise++_utf8_candidate.csv"

REPORT = []
SAVED = []

# Provisional evaluation parameters.

CLASSIFICATION_THRESHOLD = 0.50
DEFECT_THRESHOLD = 0.50

BACKOFF_COST = 0.50
REVIEW_COST = 0.50

COVERAGE_TARGETS = [
    0.60, 0.70, 0.80, 0.90, 1.00
]

RISK_TARGETS = [
    0.05, 0.10, 0.15, 0.20
]

COST_SENSITIVITY = [
    0.25, 0.50, 0.75
]


def log(message=""):
    print(message)
    REPORT.append(str(message))


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_csv(path):

    return pd.read_csv(
        path,
        encoding="utf-8",
        dtype=str,
        keep_default_na=False,
        na_filter=False
    )


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_csv(path, data):

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    data.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    SAVED.append(path)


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


log("=" * 80)
log("DSHC RESEARCH")
log("PHASE 3 | DATASET PREPARATION")
log("08 | EVALUATION METRICS AND HIERARCHICAL LOSS")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. INHERITED ARTIFACT INTEGRITY
# ============================================================

log("\n1. INHERITED ARTIFACT INTEGRITY")
log("-" * 80)

manifest_specs = [
    (
        "00_phase3_initialization_manifest.json",
        "source_inventory"
    ),
    (
        "02_research_population_manifest.json",
        "exported_artifacts"
    ),
    (
        "03_hierarchical_target_encoding_manifest.json",
        "exported_artifacts"
    ),
    (
        "04_duplicate_conflict_handling_manifest.json",
        "exported_artifacts"
    ),
    (
        "05_leakage_controlled_partition_manifest.json",
        "exported_artifacts"
    ),
    (
        "06_nested_validation_cross_fitting_manifest.json",
        "exported_artifacts"
    ),
    (
        "07_baseline_control_feature_manifest.json",
        "exported_artifacts"
    )
]

source_hash = sha256(SOURCE)

verified = set()

for filename, artifact_key in manifest_specs:

    manifest = read_json(
        VALIDATED_DIR / filename
    )

    assert manifest[
        "source_dataset_sha256"
    ] == source_hash

    for artifact in manifest[artifact_key]:

        path = ROOT / artifact["path"]

        if sha256(path) != artifact["sha256"]:

            raise ValueError(
                f"Inherited artifact changed: {path}"
            )

        verified.add(
            str(path.relative_to(ROOT))
        )

baseline = read_json(
    VALIDATED_DIR /
    "07_baseline_control_feature_manifest.json"
)

taxonomy = read_json(
    VALIDATED_DIR /
    "03_hierarchical_taxonomy.json"
)

assert baseline[
    "baseline_specification_constructed"
] is True

assert baseline[
    "control_features_constructed"
] is True

assert baseline[
    "model_training_performed"
] is False

log(f"Verified inherited artifacts: {len(verified)}")
log("Artifact integrity: PASS")
log("Dataset checksum: PASS")

# ============================================================
# 2. LOAD TAXONOMY AND GOLD TARGETS
# ============================================================

log("\n2. TAXONOMY AND TARGET VERIFICATION")
log("-" * 80)

PARENTS = taxonomy["parent_labels"]
CHILDREN = taxonomy["child_labels"]

PARENT_COLUMNS = taxonomy[
    "parent_target_columns"
]

CHILD_COLUMNS = taxonomy[
    "child_target_columns"
]

CHILD_TO_PARENT = taxonomy[
    "child_to_parent"
]

INCIDENCE = np.asarray(
    taxonomy["incidence_matrix"],
    dtype=int
)

targets = read_csv(
    VALIDATED_DIR /
    "03_primary_hierarchical_targets.csv"
)

defects = read_csv(
    VALIDATED_DIR /
    "03_primary_provisional_defect_targets.csv"
)

assert len(targets) == 1726
assert targets["requirementID"].is_unique

assert defects["requirementID"].is_unique

assert set(targets["requirementID"]) == set(
    defects["requirementID"]
)

assert len(PARENTS) == 9
assert len(CHILDREN) == 40

assert INCIDENCE.shape == (9, 40)

Y_PARENT = targets[
    PARENT_COLUMNS
].to_numpy(dtype=int)

Y_CHILD = targets[
    CHILD_COLUMNS
].to_numpy(dtype=int)

assert np.array_equal(
    Y_PARENT,
    (Y_CHILD @ INCIDENCE.T > 0).astype(int)
)

assert np.all(Y_CHILD.sum(axis=1) > 0)

log(f"Primary records: {len(targets)}")
log(f"Parent dimensions: {len(PARENTS)}")
log(f"Child dimensions: {len(CHILDREN)}")
log("Gold hierarchy consistency: PASS")

# ============================================================
# 3. EVALUATION METRIC REGISTER
# ============================================================

log("\n3. EVALUATION METRIC REGISTER")
log("-" * 80)

METRICS = []


def register_metric(
    task,
    name,
    priority,
    direction,
    definition
):

    METRICS.append({
        "task": task,
        "metric": name,
        "priority": priority,
        "preferred_direction": direction,
        "definition": definition
    })


for level in ["parent", "child"]:

    register_metric(
        level,
        "micro_f1",
        "PRIMARY",
        "HIGHER",
        "Pool TP, FP and FN across target dimensions."
    )

    register_metric(
        level,
        "macro_f1_fixed_taxonomy",
        "SECONDARY",
        "HIGHER",
        "Average label-wise F1 over all documented labels."
    )

    register_metric(
        level,
        "macro_f1_observed",
        "SECONDARY",
        "HIGHER",
        "Average F1 over labels with positive evaluation support."
    )

    register_metric(
        level,
        "macro_f1_training_supported",
        "DIAGNOSTIC",
        "HIGHER",
        "Restrict to labels having both classes in training."
    )

    register_metric(
        level,
        "exact_match",
        "SECONDARY",
        "HIGHER",
        "Fraction of requirements with completely correct label sets."
    )

    register_metric(
        level,
        "sample_jaccard",
        "SECONDARY",
        "HIGHER",
        "Mean intersection divided by union."
    )

    register_metric(
        level,
        "hamming_loss",
        "SECONDARY",
        "LOWER",
        "Incorrect binary decisions divided by all label decisions."
    )

    register_metric(
        level,
        "micro_mcc",
        "SECONDARY",
        "HIGHER",
        "Matthews correlation over flattened binary indicators."
    )

    register_metric(
        level,
        "micro_brier",
        "SECONDARY",
        "LOWER",
        "Mean squared probability error across all dimensions."
    )

    register_metric(
        level,
        "macro_average_precision",
        "SECONDARY",
        "HIGHER",
        "Average label-wise AP over evaluable binary targets."
    )

    register_metric(
        level,
        "empty_prediction_rate",
        "DIAGNOSTIC",
        "LOWER",
        "Fraction of records without predicted positive labels."
    )

register_metric(
    "hierarchical",
    "hierarchical_micro_f1",
    "PRIMARY",
    "HIGHER",
    "Micro-F1 over ancestor-closed parent and child label sets."
)

register_metric(
    "hierarchical",
    "hierarchy_violation_rate",
    "DIAGNOSTIC",
    "LOWER",
    "Fraction of requirements containing a child without its parent."
)

register_metric(
    "hierarchical",
    "hierarchical_decision_loss",
    "SECONDARY",
    "LOWER",
    "Omission-aware loss with partial credit for correct parent back-off."
)

for task in [
    "defect_prediction",
    "error_detection"
]:

    for name, priority, direction, definition in [
        (
            "average_precision",
            "PRIMARY",
            "HIGHER",
            "Precision-recall average precision."
        ),
        (
            "auroc",
            "SECONDARY",
            "HIGHER",
            "Area under the ROC curve."
        ),
        (
            "f1",
            "SECONDARY",
            "HIGHER",
            "Binary F1 at a prespecified decision threshold."
        ),
        (
            "brier_score",
            "SECONDARY",
            "LOWER",
            "Mean squared probability error."
        ),
        (
            "log_loss",
            "SECONDARY",
            "LOWER",
            "Binary negative log likelihood with numerical clipping."
        ),
        (
            "mcc",
            "SECONDARY",
            "HIGHER",
            "Binary Matthews correlation coefficient."
        ),
        (
            "positive_prevalence",
            "REFERENCE",
            "NONE",
            "Observed fraction of positive targets."
        )
    ]:

        register_metric(
            task,
            name,
            priority,
            direction,
            definition
        )

for name, priority, direction, definition in [
    (
        "selective_risk",
        "PRIMARY",
        "LOWER",
        "Mean hierarchical decision loss among retained requirements."
    ),
    (
        "coverage",
        "PRIMARY",
        "HIGHER",
        "Fraction of requirements receiving an automated decision."
    ),
    (
        "specificity",
        "PRIMARY",
        "HIGHER",
        "Fraction of emitted nonredundant labels at child level."
    ),
    (
        "correct_child_recall",
        "SECONDARY",
        "HIGHER",
        "Correctly emitted child labels divided by all gold child labels."
    ),
    (
        "aurc",
        "SECONDARY",
        "LOWER",
        "Mean risk across ordered retained-record prefixes."
    ),
    (
        "review_rate",
        "SECONDARY",
        "LOWER",
        "Fraction of requirements deferred for review."
    ),
    (
        "overall_decision_cost",
        "SECONDARY",
        "LOWER",
        "Retained decision loss plus explicit cost of deferred records."
    ),
    (
        "backoff_rate",
        "DIAGNOSTIC",
        "NONE",
        "Fraction of retained decisions containing parent-only predictions."
    )
]:

    register_metric(
        "selective_prediction",
        name,
        priority,
        direction,
        definition
    )

metrics_df = pd.DataFrame(METRICS)

log(
    metrics_df.groupby("task")
    .size()
    .to_string()
)

log(f"Registered metrics: {len(metrics_df)}")

# ============================================================
# 4. CLASSIFICATION ERROR DEFINITIONS
# ============================================================

log("\n4. CLASSIFICATION ERROR DEFINITIONS")
log("-" * 80)

ERROR_DEFINITIONS = [
    {
        "target": "child_exact_set_error",
        "definition": (
            "1 if predicted child-label set differs "
            "from the complete gold child-label set."
        ),
        "role": "PRIMARY"
    },
    {
        "target": "parent_exact_set_error",
        "definition": (
            "1 if predicted parent-label set differs "
            "from the complete gold parent-label set."
        ),
        "role": "SECONDARY"
    },
    {
        "target": "hierarchical_exact_set_error",
        "definition": (
            "1 if the ancestor-closed prediction "
            "differs from the ancestor-closed gold set."
        ),
        "role": "SECONDARY"
    },
    {
        "target": "child_omission_error",
        "definition": (
            "1 if at least one gold child label "
            "is missing from the prediction."
        ),
        "role": "DIAGNOSTIC"
    },
    {
        "target": "child_commission_error",
        "definition": (
            "1 if at least one predicted child label "
            "is absent from the gold set."
        ),
        "role": "DIAGNOSTIC"
    },
    {
        "target": "child_jaccard_loss",
        "definition": (
            "1 minus sample-level child Jaccard similarity."
        ),
        "role": "SECONDARY_CONTINUOUS"
    }
]

for item in ERROR_DEFINITIONS:

    log(
        f"{item['target']:35s} | "
        f"{item['role']}"
    )

log(
    "\nPrimary error-estimation target: "
    "child_exact_set_error"
)

log(
    "Missing true labels count as classification errors."
)

# ============================================================
# 5. REUSABLE EVALUATION IMPLEMENTATION
# ============================================================

log("\n5. CREATE REUSABLE EVALUATION MODULE")
log("-" * 80)

module_path = (
    ROOT /
    "dataset/preparation/scripts/"
    "dshc_evaluation_metrics.py"
)

module_code = r'''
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
'''

module_path.write_text(
    module_code.strip() + "\n",
    encoding="utf-8"
)

SAVED.append(module_path)

spec = importlib.util.spec_from_file_location(
    "dshc_evaluation_metrics",
    module_path
)

evaluation = importlib.util.module_from_spec(spec)

spec.loader.exec_module(evaluation)

log("Reusable evaluation module created.")
log(f"Module: {module_path.name}")

# ============================================================
# 6. HIERARCHICAL DECISION LOSS SPECIFICATION
# ============================================================

log("\n6. HIERARCHICAL DECISION LOSS")
log("-" * 80)

LOSS_POLICY = {
    "name": "Omission-aware hierarchical decision loss",

    "status": "PROVISIONAL_CUSTOM_METRIC",

    "exact_child_match_cost": 0.0,

    "correct_parent_backoff_cost": BACKOFF_COST,

    "unmatched_gold_child_cost": 1.0,

    "unmatched_prediction_cost": 1.0,

    "matching_policy": (
        "Match exact child labels first, then assign "
        "each nonredundant parent prediction to at most "
        "one unmatched gold child under that parent."
    ),

    "normalization": (
        "Number of gold children plus nonredundant "
        "predicted labels minus matched pairs."
    ),

    "redundant_ancestor_policy": (
        "Remove parent predictions when a predicted "
        "child already belongs to that parent."
    ),

    "empty_prediction_loss": 1.0,

    "root_prediction_allowed": False,

    "loss_range": [0.0, 1.0],

    "backoff_cost_sensitivity": COST_SENSITIVITY,

    "formal_metric_properties_established": False,

    "standard_hierarchical_f1_reported_separately": True
}

log("Exact child match cost: 0")
log(f"Correct parent back-off cost: {BACKOFF_COST}")
log("Omitted gold child cost: 1")
log("Unmatched prediction cost: 1")
log("Empty prediction loss: 1")
log("Root prediction: PROHIBITED")

# ============================================================
# 7. SYNTHETIC HIERARCHICAL LOSS TESTS
# ============================================================

log("\n7. SYNTHETIC HIERARCHICAL LOSS TESTS")
log("-" * 80)

# Use actual taxonomy labels.
# These are synthetic test cases, not model results.

siblings = None

for parent in PARENTS:

    children = taxonomy[
        "parent_to_children"
    ][parent]

    if len(children) >= 2:

        siblings = (
            parent,
            children[0],
            children[1]
        )

        break

assert siblings is not None

parent_a, child_a, child_b = siblings

child_c = next(
    child for child in CHILDREN
    if CHILD_TO_PARENT[child] != parent_a
)

parent_c = CHILD_TO_PARENT[child_c]

TEST_CASES = [
    (
        "perfect_child_prediction",
        {child_a},
        {child_a},
        0.0
    ),
    (
        "correct_parent_backoff",
        {child_a},
        {parent_a},
        0.5
    ),
    (
        "wrong_sibling",
        {child_a},
        {child_b},
        1.0
    ),
    (
        "wrong_branch",
        {child_a},
        {child_c},
        1.0
    ),
    (
        "empty_prediction",
        {child_a},
        set(),
        1.0
    ),
    (
        "omitted_second_child",
        {child_a, child_b},
        {child_a},
        0.5
    ),
    (
        "single_parent_multiple_gold_children",
        {child_a, child_b},
        {parent_a},
        0.75
    ),
    (
        "correct_child_plus_false_child",
        {child_a},
        {child_a, child_c},
        0.5
    ),
    (
        "redundant_correct_parent",
        {child_a},
        {parent_a, child_a},
        0.0
    ),
    (
        "mixed_exact_and_parent_backoff",
        {child_a, child_c},
        {child_a, parent_c},
        0.25
    ),
    (
        "redundant_parent_cannot_hide_omission",
        {child_a, child_b},
        {child_a, parent_a},
        0.5
    )
]

test_results = []

for name, gold, prediction, expected in TEST_CASES:

    result = evaluation.hierarchical_decision_loss(
        gold,
        prediction,
        CHILD_TO_PARENT,
        backoff_cost=BACKOFF_COST
    )

    passed = np.isclose(
        result["loss"],
        expected
    )

    test_results.append({
        "test": name,
        "gold": "; ".join(sorted(gold)),
        "prediction": "; ".join(sorted(prediction)),
        "expected_loss": expected,
        "actual_loss": result["loss"],
        "status": "PASS" if passed else "FAIL"
    })

    log(
        f"{name:45s} | "
        f"Loss={result['loss']:.4f} | "
        f"{'PASS' if passed else 'FAIL'}"
    )

    assert passed

log(
    f"\nHierarchical loss tests: "
    f"{len(TEST_CASES)}/{len(TEST_CASES)} PASS"
)

# ============================================================
# 8. STANDARD METRIC SANITY CHECKS
# ============================================================

log("\n8. STANDARD METRIC SANITY CHECKS")
log("-" * 80)

standard_tests = []


def check(name, condition):

    standard_tests.append({
        "test": name,
        "status": "PASS" if condition else "FAIL"
    })

    log(
        f"{name:45s}: "
        f"{'PASS' if condition else 'FAIL'}"
    )

    assert condition


perfect = evaluation.multilabel_metrics(
    Y_CHILD,
    Y_CHILD,
    probabilities=Y_CHILD.astype(float)
)

check(
    "Perfect prediction micro-F1",
    np.isclose(perfect["micro_f1"], 1.0)
)

check(
    "Perfect prediction observed macro-F1",
    np.isclose(
        perfect["macro_f1_observed"],
        1.0
    )
)

check(
    "Perfect prediction fixed-taxonomy macro-F1",
    np.isclose(
        perfect["macro_f1_fixed_taxonomy"],
        39 / 40
    )
)

check(
    "Perfect prediction exact match",
    np.isclose(perfect["exact_match"], 1.0)
)

check(
    "Perfect prediction Hamming loss",
    np.isclose(perfect["hamming_loss"], 0.0)
)

check(
    "Perfect prediction Brier score",
    np.isclose(perfect["micro_brier"], 0.0)
)

empty = evaluation.multilabel_metrics(
    Y_CHILD,
    np.zeros_like(Y_CHILD)
)

check(
    "Empty prediction micro-F1",
    np.isclose(empty["micro_f1"], 0.0)
)

check(
    "Empty prediction exact match",
    np.isclose(empty["exact_match"], 0.0)
)

check(
    "Empty prediction rate",
    np.isclose(empty["empty_prediction_rate"], 1.0)
)

check(
    "Gold hierarchy violation rate",
    np.isclose(
        evaluation.hierarchy_violation_rate(
            Y_PARENT,
            Y_CHILD,
            INCIDENCE
        ),
        0.0
    )
)

missing_parent = np.zeros_like(Y_PARENT)

check(
    "Missing parent violation detection",
    np.isclose(
        evaluation.hierarchy_violation_rate(
            missing_parent,
            Y_CHILD,
            INCIDENCE
        ),
        1.0
    )
)

repaired = evaluation.ancestor_closure(
    missing_parent,
    Y_CHILD,
    INCIDENCE
)

check(
    "Ancestor closure reconstruction",
    np.array_equal(
        repaired,
        Y_PARENT
    )
)

errors = evaluation.classification_error_targets(
    Y_PARENT,
    Y_CHILD,
    Y_PARENT,
    Y_CHILD,
    INCIDENCE
)

check(
    "Perfect prediction zero error targets",
    all(
        np.all(values == 0)
        for values in errors.values()
    )
)

errors = evaluation.classification_error_targets(
    Y_PARENT,
    Y_CHILD,
    np.zeros_like(Y_PARENT),
    np.zeros_like(Y_CHILD),
    INCIDENCE
)

check(
    "Empty prediction exact-set errors",
    np.all(
        errors["child_exact_set_error"] == 1
    )
)

check(
    "Empty prediction omission errors",
    np.all(
        errors["child_omission_error"] == 1
    )
)

binary_test = evaluation.safe_binary_metrics(
    np.array([0, 0, 1, 1]),
    np.array([0.0, 0.0, 1.0, 1.0])
)

check(
    "Perfect binary AUROC",
    np.isclose(binary_test["auroc"], 1.0)
)

check(
    "Perfect binary average precision",
    np.isclose(
        binary_test["average_precision"],
        1.0
    )
)

check(
    "Perfect binary Brier score",
    np.isclose(
        binary_test["brier_score"],
        0.0
    )
)

single_class = evaluation.safe_binary_metrics(
    np.array([0, 0, 0]),
    np.array([0.1, 0.2, 0.3])
)

check(
    "Undefined single-class AUROC",
    np.isnan(single_class["auroc"])
)

check(
    "Undefined single-class average precision",
    np.isnan(single_class["average_precision"])
)

# ============================================================
# 9. SELECTIVE PREDICTION SANITY CHECKS
# ============================================================

log("\n9. SELECTIVE PREDICTION SANITY CHECKS")
log("-" * 80)

gold_sets = [
    {child_a},
    {child_b},
    {child_c},
    {child_a}
]

prediction_sets = [
    {child_a},
    {parent_a},
    {child_c},
    {child_b}
]

all_retained = evaluation.selective_metrics(
    gold_sets,
    prediction_sets,
    [1, 1, 1, 1],
    CHILD_TO_PARENT,
    backoff_cost=BACKOFF_COST,
    review_cost=REVIEW_COST
)

check(
    "Full coverage",
    np.isclose(
        all_retained["coverage"], 1.0
    )
)

check(
    "Selective risk with mixed predictions",
    np.isclose(
        all_retained["selective_risk"],
        0.375
    )
)

check(
    "Specificity calculation",
    np.isclose(
        all_retained["specificity"], 0.75
    )
)

check(
    "Correct child recall",
    np.isclose(
        all_retained["correct_child_recall"],
        0.50
    )
)

partial = evaluation.selective_metrics(
    gold_sets,
    prediction_sets,
    [1, 1, 1, 0],
    CHILD_TO_PARENT,
    backoff_cost=BACKOFF_COST,
    review_cost=REVIEW_COST
)

check(
    "Partial coverage",
    np.isclose(partial["coverage"], 0.75)
)

check(
    "Partial review rate",
    np.isclose(partial["review_rate"], 0.25)
)

check(
    "Partial selective risk",
    np.isclose(
        partial["selective_risk"],
        0.5 / 3
    )
)

check(
    "Deferred review cost included",
    np.isclose(
        partial["overall_decision_cost"],
        0.25
    )
)

all_deferred = evaluation.selective_metrics(
    gold_sets,
    prediction_sets,
    [0, 0, 0, 0],
    CHILD_TO_PARENT,
    backoff_cost=BACKOFF_COST,
    review_cost=REVIEW_COST
)

check(
    "Full deferral has zero coverage",
    np.isclose(
        all_deferred["coverage"],
        0.0
    )
)

check(
    "Full deferral risk is undefined",
    np.isnan(
        all_deferred["selective_risk"]
    )
)

check(
    "Full deferral incurs review cost",
    np.isclose(
        all_deferred["overall_decision_cost"],
        REVIEW_COST
    )
)

curve = evaluation.risk_coverage_curve(
    [0.0, 0.5, 0.0, 1.0],
    [0.1, 0.4, 0.2, 0.9],
    ["1", "2", "3", "4"]
)

expected_risks = [
    0.0,
    0.0,
    0.5 / 3,
    1.5 / 4
]

check(
    "Risk-coverage ordering",
    np.allclose(
        curve["risk"],
        expected_risks
    )
)

check(
    "AURC prefix aggregation",
    np.isclose(
        curve["aurc"],
        np.mean(expected_risks)
    )
)

invalid_root_rejected = False

try:

    evaluation.hierarchical_decision_loss(
        {child_a},
        {"ROOT"},
        CHILD_TO_PARENT
    )

except ValueError:

    invalid_root_rejected = True

check(
    "Root prediction rejected",
    invalid_root_rejected
)

empty_retention_rejected = False

try:

    evaluation.selective_metrics(
        [{child_a}],
        [set()],
        [1],
        CHILD_TO_PARENT
    )

except ValueError:

    empty_retention_rejected = True

check(
    "Empty automated output rejected",
    empty_retention_rejected
)

# ============================================================
# 10. BACK-OFF COST SENSITIVITY
# ============================================================

log("\n10. BACK-OFF COST SENSITIVITY")
log("-" * 80)

cost_results = []

for cost in COST_SENSITIVITY:

    for name, gold, prediction, _ in TEST_CASES:

        result = evaluation.hierarchical_decision_loss(
            gold,
            prediction,
            CHILD_TO_PARENT,
            backoff_cost=cost
        )

        cost_results.append({
            "synthetic_case": name,
            "backoff_cost": cost,
            "hierarchical_loss": result["loss"]
        })

cost_df = pd.DataFrame(cost_results)

log(
    cost_df.loc[
        cost_df["synthetic_case"].isin([
            "correct_parent_backoff",
            "single_parent_multiple_gold_children",
            "mixed_exact_and_parent_backoff"
        ])
    ].to_string(index=False)
)

# ============================================================
# 11. SELECTIVE PREDICTION POLICY
# ============================================================

log("\n11. SELECTIVE PREDICTION POLICY")
log("-" * 80)

SELECTIVE_POLICY = {
    "available_actions": [
        "FINE_GRAINED_PREDICTION",
        "PARENT_BACKOFF",
        "MIXED_HIERARCHICAL_PREDICTION",
        "DEFER_FOR_REVIEW"
    ],

    "coverage_definition": (
        "Automated nonempty decisions divided "
        "by all evaluation requirements."
    ),

    "specificity_definition": (
        "Emitted child labels divided by all "
        "nonredundant emitted labels."
    ),

    "correct_child_recall_denominator": (
        "All gold child labels, including "
        "those on deferred requirements."
    ),

    "risk_definition": (
        "Mean omission-aware hierarchical loss "
        "among retained requirements."
    ),

    "review_cost": REVIEW_COST,

    "review_cost_sensitivity": COST_SENSITIVITY,

    "backoff_cost": BACKOFF_COST,

    "backoff_cost_sensitivity": COST_SENSITIVITY,

    "matched_coverage_targets": COVERAGE_TARGETS,

    "illustrative_risk_targets": RISK_TARGETS,

    "root_prediction_allowed": False,

    "empty_automated_predictions_allowed": False,

    "full_deferral_risk": "UNDEFINED",

    "fixed_budget_ranking_evaluation": (
        "Rank test predictions by frozen risk score "
        "without using test annotations; retain a "
        "prespecified number of records."
    ),

    "calibration_threshold_evaluation": (
        "Select thresholds on reserved calibration "
        "predictions, freeze them and report actual "
        "achieved coverage and risk on test data."
    ),

    "formal_risk_guarantees": False,

    "policy_selection_uses_test_labels": False,

    "action_selection_algorithm_finalized": False
}

log(f"Coverage targets: {COVERAGE_TARGETS}")

log(f"Illustrative risk targets: {RISK_TARGETS}")

log("Fixed-budget evaluation: PROPOSED")
log("Calibration-threshold evaluation: PROPOSED")
log("Formal risk guarantees: NOT ESTABLISHED")

# ============================================================
# 12. SELECTIVE COMPARISON REGISTER
# ============================================================

log("\n12. SELECTIVE COMPARISON REGISTER")
log("-" * 80)

SELECTIVE_COMPARATORS = [
    {
        "method_id": "S00",
        "method": "Nonselective fine-grained classifier",
        "risk_source": "NONE",
        "backoff_allowed": False,
        "role": "FULL_COVERAGE_REFERENCE"
    },
    {
        "method_id": "S01",
        "method": "Entropy-based abstention",
        "risk_source": "E00",
        "backoff_allowed": False,
        "role": "UNCERTAINTY_BASELINE"
    },
    {
        "method_id": "S02",
        "method": "Control-based abstention",
        "risk_source": "E03",
        "backoff_allowed": False,
        "role": "MATCHED_CONTROL"
    },
    {
        "method_id": "S03",
        "method": "Defect-informed abstention",
        "risk_source": "E04",
        "backoff_allowed": False,
        "role": "DEFECT_INCREMENT"
    },
    {
        "method_id": "S04",
        "method": "Control-based hierarchical back-off",
        "risk_source": "E03",
        "backoff_allowed": True,
        "role": "HIERARCHICAL_CONTROL"
    },
    {
        "method_id": "S05",
        "method": "Defect-informed hierarchical back-off",
        "risk_source": "E04",
        "backoff_allowed": True,
        "role": "DSHC_CANDIDATE"
    }
]

for item in SELECTIVE_COMPARATORS:

    log(
        f"{item['method_id']} | "
        f"{item['method']}"
    )

COMPARISON_POLICY = {
    "primary_error_detection_comparison": [
        "E03", "E04"
    ],

    "defect_effect_without_backoff": [
        "S02", "S03"
    ],

    "defect_effect_with_backoff": [
        "S04", "S05"
    ],

    "backoff_effect_with_defect_information": [
        "S03", "S05"
    ],

    "backoff_effect_without_defect_information": [
        "S02", "S04"
    ],

    "matched_requirements": [
        "Identical outer test identifiers",
        "Identical classifier",
        "Identical candidate predictions",
        "Identical coverage budgets",
        "Identical hierarchical loss",
        "Identical action costs",
        "Identical calibration opportunities"
    ]
}

# ============================================================
# 13. METRIC AGGREGATION POLICY
# ============================================================

log("\n13. METRIC AGGREGATION POLICY")
log("-" * 80)

AGGREGATION_POLICY = {
    "outer_fold_results": True,

    "pooled_out_of_fold_test_results": True,

    "pooled_test_records": 1726,

    "each_record_one_outer_test_prediction": True,

    "aggregate_by_project": True,

    "aggregate_by_leakage_component": True,

    "record_weighted_results": True,

    "component_weighted_sensitivity": True,

    "fold_macro_average": (
        "Secondary descriptive summary."
    ),

    "macro_f1_fixed_taxonomy_zero_division": 0,

    "unsupported_labels_reported": True,

    "observed_label_macro_f1": (
        "Secondary descriptive metric using positive "
        "evaluation support; not model selection."
    ),

    "training_supported_label_metrics": (
        "Diagnostic only; cannot replace full-taxonomy results."
    ),

    "undefined_binary_ranking_metrics": (
        "Report NaN when either binary class is absent."
    ),

    "single_class_metrics_silently_replaced": False,

    "primary_statistical_inference": (
        "Define paired cluster-aware inference in Script 09."
    ),

    "independent_record_assumption": False
}

log("Per-fold evaluation: REQUIRED")
log("Pooled outer test evaluation: REQUIRED")
log("Project and component summaries: REQUIRED")
log("Unsupported labels retained: YES")
log("Cluster-aware inference: PENDING")

# ============================================================
# 14. MODEL-SELECTION METRIC POLICY
# ============================================================

log("\n14. MODEL-SELECTION METRIC POLICY")
log("-" * 80)

MODEL_SELECTION = {
    "classification_selection_metric": (
        "Mean inner-validation child micro-F1"
    ),

    "classification_threshold": (
        CLASSIFICATION_THRESHOLD
    ),

    "defect_selection_metric": (
        "Mean inner-validation average precision"
    ),

    "defect_decision_threshold": DEFECT_THRESHOLD,

    "threshold_policy_status": "PROVISIONAL",

    "classification_hyperparameter_tie_break": (
        "Use first configuration in prespecified grid."
    ),

    "defect_hyperparameter_tie_break": (
        "Use first configuration in prespecified grid."
    ),

    "undefined_selection_metric_policy": (
        "Report infeasible configuration if "
        "required validation metric is undefined."
    ),

    "error_estimator_tuning": False,

    "primary_classifier_for_rq1_rq2": (
        "B03 candidate, subject to computational feasibility; "
        "B02 as prespecified traditional comparator."
    ),

    "calibration_for_base_model_selection": False,

    "outer_test_for_model_selection": False
}

log(
    "Classification selection: "
    "Inner-validation child micro-F1"
)

log(
    "Defect model selection: "
    "Inner-validation average precision"
)

log("Error-estimator tuning: NO")

# ============================================================
# 15. EVALUATION OUTPUT CONTRACT
# ============================================================

log("\n15. EVALUATION OUTPUT CONTRACT")
log("-" * 80)

OUTPUT_CONTRACT = [
    {
        "field": "requirementID",
        "role": "ALIGNMENT"
    },
    {
        "field": "projectID",
        "role": "GROUPED_EVALUATION"
    },
    {
        "field": "leakage_group",
        "role": "CLUSTER_AWARE_INFERENCE"
    },
    {
        "field": "outer_fold",
        "role": "EXPERIMENT_IDENTIFIER"
    },
    {
        "field": "model_id",
        "role": "EXPERIMENT_IDENTIFIER"
    },
    {
        "field": "seed",
        "role": "EXPERIMENT_IDENTIFIER"
    },
    {
        "field": "gold_parent_targets",
        "role": "EVALUATION_ONLY"
    },
    {
        "field": "gold_child_targets",
        "role": "EVALUATION_ONLY"
    },
    {
        "field": "predicted_parent_probabilities",
        "role": "PREDICTION"
    },
    {
        "field": "predicted_child_probabilities",
        "role": "PREDICTION"
    },
    {
        "field": "predicted_parent_labels",
        "role": "PREDICTION"
    },
    {
        "field": "predicted_child_labels",
        "role": "PREDICTION"
    },
    {
        "field": "training_support_mask",
        "role": "TRAINING_ONLY_METADATA"
    },
    {
        "field": "gold_defect_targets",
        "role": "SUPERVISION_AND_EVALUATION"
    },
    {
        "field": "predicted_defect_probabilities",
        "role": "OPERATIONAL_PREDICTION"
    },
    {
        "field": "child_exact_set_error",
        "role": "ERROR_ESTIMATION_TARGET"
    },
    {
        "field": "predicted_error_probability",
        "role": "ERROR_ESTIMATOR_OUTPUT"
    },
    {
        "field": "retained",
        "role": "SELECTIVE_DECISION"
    },
    {
        "field": "emitted_hierarchical_labels",
        "role": "SELECTIVE_DECISION"
    },
    {
        "field": "hierarchical_decision_loss",
        "role": "EVALUATION_ONLY"
    }
]

log(
    f"Registered prediction output fields: "
    f"{len(OUTPUT_CONTRACT)}"
)

# ============================================================
# 16. SAVE EVALUATION ARTIFACTS
# ============================================================

log("\n16. SAVE EVALUATION ARTIFACTS")
log("-" * 80)

tables = {
    "08_evaluation_metric_register.csv":
        metrics_df,

    "08_classification_error_definitions.csv":
        ERROR_DEFINITIONS,

    "08_hierarchical_loss_synthetic_tests.csv":
        test_results,

    "08_evaluation_metric_sanity_checks.csv":
        standard_tests,

    "08_backoff_cost_sensitivity.csv":
        cost_df,

    "08_selective_comparator_register.csv":
        SELECTIVE_COMPARATORS,

    "08_evaluation_output_contract.csv":
        OUTPUT_CONTRACT
}

for filename, data in tables.items():

    save_csv(
        TABLE_DIR / filename,
        data
    )

policies = {
    "08_hierarchical_loss_policy.json":
        LOSS_POLICY,

    "08_selective_prediction_policy.json":
        SELECTIVE_POLICY,

    "08_selective_comparison_policy.json":
        COMPARISON_POLICY,

    "08_metric_aggregation_policy.json":
        AGGREGATION_POLICY,

    "08_model_selection_metric_policy.json":
        MODEL_SELECTION
}

for filename, data in policies.items():

    save_json(
        VALIDATED_DIR / filename,
        data
    )

# ============================================================
# 17. SAVE EXPERIMENTAL PROTOCOL DOCUMENT
# ============================================================

protocol_path = (
    PROTOCOL_DIR /
    "08_evaluation_metrics_and_hierarchical_loss.md"
)

protocol_text = """# DSHC Research
## Evaluation Metrics and Hierarchical Loss

Status: Provisional

### Classification evaluation

Parent and child classification will be evaluated separately.

Child micro-F1 is the proposed primary classification metric.
Macro-F1, exact match, Jaccard similarity, Hamming loss,
MCC and probability metrics provide complementary evidence.

All documented target dimensions remain in the evaluation.
Training-absent labels must not be removed from gold targets.

### Error estimation

The primary error target is child exact-set error.

An error occurs whenever the predicted child-label set
differs from the complete gold child-label set.

Omissions and false-positive predictions both count as errors.

The primary error-detection metric is average precision.

The primary incremental comparison is E03 versus E04.

### Hierarchical decision loss

A correct fine-grained child prediction has zero cost.
A correct parent back-off has provisional cost 0.5.
An omitted child or unmatched prediction has unit cost.

Each parent-only prediction can match at most one
otherwise-unmatched gold child.

Redundant ancestors are removed before loss calculation.

The proposed loss is a custom evaluation measure,
not an established standardized metric.
Standard hierarchical F1 is reported separately.

### Selective prediction

Evaluate fine-grained predictions, parent back-off,
mixed hierarchical predictions and deferred decisions.

Report selective risk, coverage, specificity,
correct child recall and review rate together.

Do not interpret full abstention as zero risk.

Compare methods at matched coverage budgets.
Report actual held-out coverage when using
thresholds selected on reserved calibration data.

### Sensitivity analysis

Evaluate back-off and review costs of 0.25, 0.50 and 0.75.

These costs represent hypothetical evaluation preferences,
not empirically measured practitioner costs.

### Statistical evaluation

Use paired comparisons on shared outer test requirements.
Account for leakage-component dependence.

The statistical inference procedure is defined in Script 09.

### Restrictions

No model configuration is selected using outer test outcomes.
Gold annotations are not operational prediction inputs.
Calibration and test groups remain protected.
Formal statistical power and risk guarantees are not established.

No model training has been performed.
"""

protocol_path.write_text(
    protocol_text,
    encoding="utf-8"
)

SAVED.append(protocol_path)

assert sha256(SOURCE) == source_hash

log("Source dataset preservation: PASS")

# ============================================================
# 18. SAVE EVALUATION MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",
    "phase": 3,
    "script": "08",

    "created_at": datetime.now().isoformat(),

    "source_dataset_sha256": source_hash,

    "primary_records": len(targets),

    "parent_dimensions": len(PARENTS),
    "child_dimensions": len(CHILDREN),

    "registered_metric_count": len(METRICS),

    "classification_error_definition_count": len(
        ERROR_DEFINITIONS
    ),

    "primary_classification_metric": "child_micro_f1",

    "primary_error_target": "child_exact_set_error",

    "primary_error_detection_metric": "average_precision",

    "primary_error_estimator_comparison": [
        "E03", "E04"
    ],

    "selective_comparator_count": len(
        SELECTIVE_COMPARATORS
    ),

    "hierarchical_loss_tests": len(
        test_results
    ),

    "standard_and_selective_sanity_checks": len(
        standard_tests
    ),

    "all_metric_tests_passed": True,

    "hierarchical_loss_policy": LOSS_POLICY,

    "selective_prediction_policy": SELECTIVE_POLICY,

    "model_selection_policy": MODEL_SELECTION,

    "evaluation_implementation_created": True,

    "evaluation_metrics_specified": True,

    "classification_errors_specified": True,

    "hierarchical_loss_specified": True,

    "evaluation_metrics_finalized": False,

    "hierarchical_loss_finalized": False,

    "selective_action_algorithm_finalized": False,

    "calibration_policy_finalized": False,

    "statistical_inference_finalized": False,

    "formal_risk_guarantee_established": False,

    "binary_polarities_approved": baseline[
        "binary_polarities_approved"
    ],

    "experimental_protocol_finalized": False,

    "dataset_frozen": False,

    "modeling_approved": False,

    "actual_model_predictions_evaluated": False,

    "model_training_performed": False,

    "records_removed": 0,

    "labels_modified": 0,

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
    "08_evaluation_metrics_hierarchical_loss_manifest.json"
)

save_json(
    manifest_path,
    manifest
)

# ============================================================
# 19. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("08 | FINAL EVALUATION SPECIFICATION SUMMARY")
log("=" * 80)

log(f"Primary requirements        : {len(targets)}")

log(f"Registered metrics          : {len(METRICS)}")

log(
    "Error target definitions    : "
    f"{len(ERROR_DEFINITIONS)}"
)

log(
    "Selective comparators       : "
    f"{len(SELECTIVE_COMPARATORS)}"
)

log(
    "Hierarchical loss tests     : "
    f"{len(test_results)}"
)

log(
    "Additional metric tests     : "
    f"{len(standard_tests)}"
)

log("All synthetic metric tests   : PASS")

log("\nPRIMARY EVALUATION DEFINITIONS")

log("Classification metric : Child micro-F1")
log("Error target          : Child exact-set error")
log("Error detection       : Average precision")
log("Primary comparison    : E03 vs E04")
log("Hierarchical loss     : Omission-aware")
log(f"Back-off cost         : {BACKOFF_COST}")
log(f"Review cost           : {REVIEW_COST}")

log("\nRESEARCH STATUS")

log("Evaluation implementation        : COMPLETED")
log("Classification error definitions : COMPLETED")
log("Hierarchical loss tests          : PASS")
log("Selective metric tests           : PASS")
log("Metric approval                 : PENDING")
log("Selective action algorithm      : PENDING")
log("Calibration policy              : PENDING")
log("Statistical inference           : PENDING")
log("Binary polarity approval        : PENDING")
log("Dataset freeze                  : PENDING")
log("Modeling approval               : PENDING")
log("Model training                  : NO")
log("Actual model evaluation         : NO")
log("Records removed                 : 0")
log("Labels modified                 : 0")

log("\nMETHODOLOGICAL RESTRICTIONS")

log(
    "Synthetic metric tests establish implementation "
    "behavior, not research effectiveness."
)

log(
    "The hierarchical loss is a proposed custom loss "
    "and must be reported with standard metrics."
)

log(
    "Back-off and review costs are provisional "
    "evaluation assumptions."
)

log(
    "Matched-coverage risk and calibration-threshold "
    "risk must be reported separately."
)

log(
    "High specificity alone does not establish "
    "correct fine-grained classification."
)

log(
    "No formal risk guarantee or statistical "
    "significance has been established."
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED:

    log(str(path.relative_to(ROOT)))

report_path = (
    REPORT_DIR /
    "08_evaluation_metrics_hierarchical_loss_report.txt"
)

log(str(report_path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("08 | EVALUATION METRICS AND LOSS SPECIFICATION COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
