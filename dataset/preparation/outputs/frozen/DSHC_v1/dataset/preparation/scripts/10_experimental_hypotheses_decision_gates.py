from pathlib import Path
from datetime import datetime
import hashlib
import json

import pandas as pd
import numpy as np

from dshc_evaluation_metrics import (
    hierarchical_decision_loss,
    selective_metrics
)

from dshc_statistical_inference import (
    fixed_budget_risk
)

# ============================================================
# DSHC RESEARCH
# PHASE 3 | DATASET PREPARATION
# 10 | EXPERIMENTAL HYPOTHESES AND RESEARCH DECISION GATES
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

EXP = ROOT / "dataset/exploration/outputs"
PREP = ROOT / "dataset/preparation/outputs"

REPORT_DIR = PREP / "reports"
TABLE_DIR = PREP / "tables"
VALIDATED_DIR = PREP / "validated"
SCRIPT_DIR = ROOT / "dataset/preparation/scripts"

PROTOCOL_DIR = ROOT / "documentation/experimental_protocol"

SOURCE = EXP / "validated/Promise++_utf8_candidate.csv"

REPORT = []
SAVED = []
TESTS = []

# ============================================================
# PROVISIONAL PRACTICAL EFFECT THRESHOLDS
# ============================================================

MINIMUM_ASSOCIATION_RD = 0.03
MINIMUM_AP_IMPROVEMENT = 0.03
MINIMUM_RISK_REDUCTION = 0.02

MAXIMUM_SPECIFICITY_LOSS = 0.05
MAXIMUM_CHILD_RECALL_LOSS = 0.02

PRIMARY_COVERAGE = 0.80

ALPHA = 0.05
PRIMARY_FAMILY_SIZE = 3

ADJUSTED_CONFIDENCE = (
    1 - ALPHA / PRIMARY_FAMILY_SIZE
)

BACKOFF_COST = 0.50
REVIEW_COST = 0.50


def log(message=""):
    print(message)
    REPORT.append(str(message))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def read_csv(path):

    return pd.read_csv(
        path,
        encoding="utf-8",
        dtype=str,
        keep_default_na=False,
        na_filter=False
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


def check(name, condition):

    status = "PASS" if condition else "FAIL"

    TESTS.append({
        "test": name,
        "status": status
    })

    log(f"{name:55s}: {status}")

    assert condition, name


log("=" * 80)
log("DSHC RESEARCH")
log("PHASE 3 | DATASET PREPARATION")
log("10 | EXPERIMENTAL HYPOTHESES AND DECISION GATES")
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
    ),
    (
        "08_evaluation_metrics_hierarchical_loss_manifest.json",
        "exported_artifacts"
    ),
    (
        "09_statistical_evaluation_protocol_manifest.json",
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

annotation = read_json(
    VALIDATED_DIR /
    "01_annotation_semantics_version_manifest.json"
)

baseline = read_json(
    VALIDATED_DIR /
    "07_baseline_control_feature_manifest.json"
)

evaluation = read_json(
    VALIDATED_DIR /
    "08_evaluation_metrics_hierarchical_loss_manifest.json"
)

statistics = read_json(
    VALIDATED_DIR /
    "09_statistical_evaluation_protocol_manifest.json"
)

taxonomy = read_json(
    VALIDATED_DIR /
    "03_hierarchical_taxonomy.json"
)

assert annotation["dataset_sha256"] == source_hash

assert evaluation["all_metric_tests_passed"] is True

assert statistics[
    "all_statistical_tests_passed"
] is True

assert statistics[
    "empirical_effect_sizes_estimated"
] is False

assert statistics[
    "model_training_performed"
] is False

log(f"Verified inherited artifacts: {len(verified)}")
log("Artifact integrity: PASS")
log("Dataset checksum: PASS")

# ============================================================
# 2. RESEARCH QUESTION REGISTER
# ============================================================

log("\n2. RESEARCH QUESTION REGISTER")
log("-" * 80)

RESEARCH_QUESTIONS = [
    {
        "rq": "RQ1",
        "question": (
            "How are specification quality defects "
            "associated with hierarchical requirements "
            "classification errors across unseen projects?"
        ),
        "role": "PRIMARY"
    },
    {
        "rq": "RQ2",
        "question": (
            "Do predicted specification defect signals "
            "improve classification error detection beyond "
            "conventional uncertainty measures?"
        ),
        "role": "PRIMARY"
    },
    {
        "rq": "RQ3",
        "question": (
            "Can defect-informed selective hierarchical "
            "prediction reduce classification risk while "
            "preserving coverage and specificity?"
        ),
        "role": "PRIMARY_CONDITIONAL"
    },
    {
        "rq": "RQ4",
        "question": (
            "Does joint learning of requirement "
            "classification and quality assessment improve "
            "performance compared with independent learning?"
        ),
        "role": "EXPLORATORY"
    }
]

for item in RESEARCH_QUESTIONS:

    log(f"\n{item['rq']} | {item['role']}")
    log(item["question"])

# ============================================================
# 3. EXPERIMENTAL HYPOTHESES
# ============================================================

log("\n3. EXPERIMENTAL HYPOTHESES")
log("-" * 80)

HYPOTHESES = [
    {
        "hypothesis": "H1",
        "rq": "RQ1",
        "estimand_id": "ST01",
        "null_hypothesis": (
            "The adjusted marginal risk difference "
            "associated with non-conformance equals zero."
        ),
        "alternative_hypothesis": (
            "The adjusted marginal risk difference "
            "associated with non-conformance differs from zero."
        ),
        "expected_direction": "POSITIVE",
        "effect_definition": (
            "Standardized error probability with "
            "non-conformance minus without non-conformance"
        ),
        "minimum_practical_effect": MINIMUM_ASSOCIATION_RD,
        "priority": "PRIMARY"
    },
    {
        "hypothesis": "H2",
        "rq": "RQ2",
        "estimand_id": "ST04",
        "null_hypothesis": (
            "The average precision difference "
            "between E04 and E03 equals zero."
        ),
        "alternative_hypothesis": (
            "The average precision difference "
            "between E04 and E03 differs from zero."
        ),
        "expected_direction": "POSITIVE",
        "effect_definition": "AP(E04) - AP(E03)",
        "minimum_practical_effect": MINIMUM_AP_IMPROVEMENT,
        "priority": "PRIMARY"
    },
    {
        "hypothesis": "H3",
        "rq": "RQ3",
        "estimand_id": "ST07",
        "null_hypothesis": (
            "The hierarchical risk difference "
            "between S04 and S05 equals zero "
            "at matched 80% coverage."
        ),
        "alternative_hypothesis": (
            "The hierarchical risk difference "
            "between S04 and S05 differs from zero "
            "at matched 80% coverage."
        ),
        "expected_direction": "POSITIVE",
        "effect_definition": (
            "Risk(S04) - Risk(S05)"
        ),
        "minimum_practical_effect": MINIMUM_RISK_REDUCTION,
        "priority": "PRIMARY_CONDITIONAL"
    },
    {
        "hypothesis": "H4",
        "rq": "RQ4",
        "estimand_id": "ST10",
        "null_hypothesis": (
            "No classification performance difference "
            "between joint and independent learning."
        ),
        "alternative_hypothesis": (
            "Joint learning changes classification performance."
        ),
        "expected_direction": "POSITIVE",
        "effect_definition": (
            "Child micro-F1(joint) "
            "- Child micro-F1(independent)"
        ),
        "minimum_practical_effect": None,
        "priority": "EXPLORATORY"
    }
]

for item in HYPOTHESES:

    log(f"\n{item['hypothesis']} | {item['rq']}")
    log(f"Null: {item['null_hypothesis']}")
    log(f"Alternative: {item['alternative_hypothesis']}")
    log(f"Effect: {item['effect_definition']}")
    log(f"Minimum practical effect: "
        f"{item['minimum_practical_effect']}")

# Verify correspondence with Script 09.

estimands = read_csv(
    TABLE_DIR / "09_statistical_estimand_register.csv"
)

assert set(
    item["estimand_id"] for item in HYPOTHESES
).issubset(
    estimands["id"]
)

log("\nHypothesis-estimand alignment: PASS")

# ============================================================
# 4. PRACTICAL IMPROVEMENT CRITERIA
# ============================================================

log("\n4. PRACTICAL IMPROVEMENT CRITERIA")
log("-" * 80)

PRACTICAL_CRITERIA = {
    "H1_minimum_adjusted_risk_difference": (
        MINIMUM_ASSOCIATION_RD
    ),

    "H2_minimum_average_precision_gain": (
        MINIMUM_AP_IMPROVEMENT
    ),

    "H3_minimum_hierarchical_risk_reduction": (
        MINIMUM_RISK_REDUCTION
    ),

    "H3_maximum_specificity_loss": (
        MAXIMUM_SPECIFICITY_LOSS
    ),

    "H3_maximum_correct_child_recall_loss": (
        MAXIMUM_CHILD_RECALL_LOSS
    ),

    "H3_primary_coverage": PRIMARY_COVERAGE,

    "ordinary_confidence_level": 0.95,

    "multiplicity_adjusted_confidence_level": (
        ADJUSTED_CONFIDENCE
    ),

    "threshold_units": "ABSOLUTE_DIFFERENCE",

    "threshold_source": (
        "Proposed research planning criteria; "
        "not practitioner-validated thresholds"
    ),

    "thresholds_approved": False,

    "change_after_test_evaluation_allowed": False
}

log("Minimum H1 association: 3 percentage points")
log("Minimum H2 AP improvement: 0.03")
log("Minimum H3 risk reduction: 0.02")
log("Maximum H3 specificity loss: 5 percentage points")
log("Maximum H3 correct child recall loss: 2 percentage points")
log("Primary matched coverage: 80%")
log(f"Adjusted confidence level: {ADJUSTED_CONFIDENCE:.4%}")

# ============================================================
# 5. SELECTIVE ACTION DESIGN
# ============================================================

log("\n5. SELECTIVE HIERARCHICAL ACTION DESIGN")
log("-" * 80)

# Use the audited taxonomy, not inferred label names.

CHILD_TO_PARENT = taxonomy["child_to_parent"]

PARENT_UNIVERSE = set(
    taxonomy["parent_labels"]
)

CHILD_UNIVERSE = set(
    taxonomy["child_labels"]
)

assert len(PARENT_UNIVERSE) == 9
assert len(CHILD_UNIVERSE) == 40

ACTION_POLICY = {
    "action_candidates": [
        "FINE",
        "PARENT",
        "REVIEW"
    ],

    "fine_candidate": (
        "Thresholded child predictions and "
        "any additional independently predicted parents"
    ),

    "parent_candidate": (
        "Replace all predicted children with their "
        "parent categories, retaining additional parents"
    ),

    "mixed_candidate_status": (
        "DEFERRED_EXTENSION"
    ),

    "classification_threshold": 0.50,

    "candidate_generation_uses_gold_labels": False,

    "candidate_generation_identical_across_methods": True,

    "empty_candidate_policy": (
        "Action unavailable; defer if no automated "
        "candidate remains"
    ),

    "unsupported_label_probability_policy": (
        "Inherit training-only fallback probabilities"
    ),

    "root_prediction_allowed": False,

    "automated_action_selection": (
        "Select available automated action with "
        "lowest predicted hierarchical decision loss"
    ),

    "action_score_tie_break": (
        "Prefer fine-grained prediction"
    ),

    "record_ranking_score": (
        "Predicted loss of the selected automated action"
    ),

    "fixed_budget_review_policy": (
        "Retain lowest-risk eligible requirements "
        "until the prespecified within-fold budget is met"
    ),

    "review_cost": REVIEW_COST,

    "backoff_cost": BACKOFF_COST,

    "formal_risk_guarantee": False,

    "policy_finalized": False
}

log("Available actions: Fine-grained, parent back-off, review")
log("Mixed branch-specific back-off: Deferred extension")
log("Action selection: Lowest estimated hierarchical loss")
log("Candidate generation: Identical across S04 and S05")

# ============================================================
# 6. ACTION-SPECIFIC RISK ESTIMATION
# ============================================================

log("\n6. ACTION-SPECIFIC RISK ESTIMATION")
log("-" * 80)

# Exact-set error probability is not equivalent
# to expected hierarchical decision loss.
#
# Train separate risk estimators for each action
# using development OOF predictions and action losses.

feature_sets = read_json(
    VALIDATED_DIR /
    "07_error_estimator_feature_sets.json"
)

assert set(feature_sets["E04"]) - set(
    feature_sets["E03"]
) == {
    "predicted_non_conformance_probability"
}

ACTION_RISK_ESTIMATORS = [
    {
        "estimator_id": "AR01",
        "action": "FINE",
        "feature_set": "E03",
        "feature_count": len(feature_sets["E03"]),
        "target": "fine_hierarchical_loss",
        "method": "CONTROL"
    },
    {
        "estimator_id": "AR02",
        "action": "PARENT",
        "feature_set": "E03",
        "feature_count": len(feature_sets["E03"]),
        "target": "parent_hierarchical_loss",
        "method": "CONTROL"
    },
    {
        "estimator_id": "AR03",
        "action": "FINE",
        "feature_set": "E04",
        "feature_count": len(feature_sets["E04"]),
        "target": "fine_hierarchical_loss",
        "method": "DEFECT_INFORMED"
    },
    {
        "estimator_id": "AR04",
        "action": "PARENT",
        "feature_set": "E04",
        "feature_count": len(feature_sets["E04"]),
        "target": "parent_hierarchical_loss",
        "method": "DEFECT_INFORMED"
    }
]

ACTION_RISK_CONFIG = {
    "estimator": "Ridge regression",

    "regularization_alpha": 1.0,

    "fit_intercept": True,

    "feature_scaling": "StandardScaler",

    "scaling_fit_scope": (
        "Eligible development OOF rows for the "
        "corresponding action"
    ),

    "training_target": (
        "Observed hierarchical loss of the "
        "candidate action on development OOF predictions"
    ),

    "training_scope": "Outer development OOF only",

    "unavailable_actions_in_training": (
        "Exclude from corresponding action fitting"
    ),

    "prediction_range": [0.0, 1.0],

    "prediction_clipping": True,

    "hyperparameter_tuning": False,

    "constant_loss_target_policy": (
        "Return training-only mean loss; "
        "report lack of target variation"
    ),

    "minimum_eligible_training_records": 50,

    "minimum_eligible_training_components": 10,

    "insufficient_support_policy": (
        "Mark action estimator unavailable; "
        "use the same available action set for both methods"
    ),

    "minimum_support_thresholds_empirically_validated": False,

    "primary_action_score_recalibration": False,

    "gold_defects_operational_inputs": False,

    "calibration_used_for_action_model_fitting": False,

    "test_used_for_action_model_fitting": False,

    "estimator_fitted": False
}

for item in ACTION_RISK_ESTIMATORS:

    log(
        f"{item['estimator_id']} | "
        f"{item['action']:8s} | "
        f"{item['method']:16s} | "
        f"Features={item['feature_count']}"
    )

log("\nAction estimator: Ridge regression")
log("Regularization alpha: 1.0")
log("Fitting: Development OOF features only")
log("Action loss target: Continuous, bounded in [0, 1]")

# ============================================================
# 7. CREATE SELECTIVE ACTION UTILITY MODULE
# ============================================================

log("\n7. CREATE SELECTIVE ACTION MODULE")
log("-" * 80)

module_path = (
    SCRIPT_DIR / "dshc_selective_policy.py"
)

module_code = r'''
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
'''

module_path.write_text(
    module_code.strip() + "\n",
    encoding="utf-8"
)

SAVED.append(module_path)

from dshc_selective_policy import (
    construct_action_candidates,
    construct_action_losses,
    choose_automated_action,
    fixed_budget_retention,
    select_empirical_risk_threshold,
    classify_evidence
)

log(f"Created module: {module_path.name}")

# ============================================================
# 8. SYNTHETIC ACTION POLICY VALIDATION
# ============================================================

log("\n8. SYNTHETIC ACTION POLICY VALIDATION")
log("-" * 80)

child_a = taxonomy["child_labels"][0]

parent_a = CHILD_TO_PARENT[child_a]

child_b = next(
    child
    for child in taxonomy["child_labels"]
    if CHILD_TO_PARENT[child] != parent_a
)

parent_b = CHILD_TO_PARENT[child_b]

candidates = construct_action_candidates(
    [parent_a],
    [child_a],
    CHILD_TO_PARENT
)

check(
    "Fine candidate removes redundant ancestors",
    candidates["FINE"] == {child_a}
)

check(
    "Parent candidate replaces child with ancestor",
    candidates["PARENT"] == {parent_a}
)

losses = construct_action_losses(
    {child_a},
    candidates,
    CHILD_TO_PARENT
)

check(
    "Correct fine action has zero loss",
    np.isclose(losses["FINE"], 0.0)
)

check(
    "Correct parent action has partial loss",
    np.isclose(losses["PARENT"], 0.5)
)

selected = choose_automated_action(
    candidates,
    {
        "FINE": 0.15,
        "PARENT": 0.45
    }
)

check(
    "Lower fine risk selects fine action",
    selected["action"] == "FINE"
)

selected = choose_automated_action(
    candidates,
    {
        "FINE": 0.85,
        "PARENT": 0.50
    }
)

check(
    "Lower parent risk selects back-off",
    selected["action"] == "PARENT"
)

selected = choose_automated_action(
    candidates,
    {
        "FINE": 0.50,
        "PARENT": 0.50
    }
)

check(
    "Tied action risks prefer fine prediction",
    selected["action"] == "FINE"
)

empty = construct_action_candidates(
    [],
    [],
    CHILD_TO_PARENT
)

selected = choose_automated_action(
    empty,
    {
        "FINE": np.nan,
        "PARENT": np.nan
    }
)

check(
    "Empty action candidates require review",
    selected["action"] == "REVIEW"
    and not selected["eligible"]
)

multiple = construct_action_candidates(
    [parent_a, parent_b],
    [child_a, child_b],
    CHILD_TO_PARENT
)

check(
    "Multiple child branches preserved",
    multiple["FINE"] == {
        child_a, child_b
    }
)

check(
    "Multiple parent branches preserved",
    multiple["PARENT"] == {
        parent_a, parent_b
    }
)

selected = choose_automated_action(
    candidates,
    {
        "FINE": 0.8,
        "PARENT": 0.1
    },
    allowed_actions=("FINE",)
)

check(
    "Unavailable parent action cannot be selected",
    selected["action"] == "FINE"
)

# ============================================================
# 9. MATCHED COVERAGE VALIDATION
# ============================================================

log("\n9. MATCHED COVERAGE VALIDATION")
log("-" * 80)

budget = fixed_budget_retention(
    scores=[0.1, 0.4, 0.2, 0.9],
    eligible=[1, 1, 1, 1],
    requirement_ids=["1", "2", "3", "4"],
    coverage=0.75
)

check(
    "Fixed-budget retention is feasible",
    budget["feasible"]
)

check(
    "Fixed-budget retains requested records",
    budget["retained"].sum() == 3
)

check(
    "Highest-risk record deferred",
    not budget["retained"][3]
)

impossible = fixed_budget_retention(
    scores=[0.1, 0.4, 0.2, 0.9],
    eligible=[1, 0, 1, 0],
    requirement_ids=["1", "2", "3", "4"],
    coverage=0.75
)

check(
    "Insufficient eligible records reported",
    not impossible["feasible"]
)

tied = fixed_budget_retention(
    scores=[0.5, 0.5, 0.5],
    eligible=[1, 1, 1],
    requirement_ids=["3", "1", "2"],
    coverage=1 / 3
)

check(
    "Deterministic identifier tie-breaking",
    np.array_equal(
        tied["retained"],
        [False, True, False]
    )
)

# Reconcile the retention implementation
# with Script 09 statistical evaluation.

synthetic_losses = np.array([
    0.0, 0.5, 0.0, 1.0
])

synthetic_risk = fixed_budget_risk(
    losses=synthetic_losses,
    scores=[0.1, 0.4, 0.2, 0.9],
    eligible=[1, 1, 1, 1],
    ids=["1", "2", "3", "4"],
    coverage=0.75
)

check(
    "Retention and inference utilities agree",
    np.isclose(
        synthetic_losses[
            budget["retained"]
        ].mean(),
        synthetic_risk["risk"]
    )
)

# ============================================================
# 10. EMPIRICAL CALIBRATION THRESHOLD POLICY
# ============================================================

log("\n10. CALIBRATION THRESHOLD POLICY")
log("-" * 80)

CALIBRATION_POLICY = {
    "primary_fixed_budget_analysis": (
        "Frozen action estimators and within-fold "
        "ranking at matched 80% coverage"
    ),

    "secondary_threshold_analysis": (
        "Threshold selected exclusively using "
        "reserved calibration predictions and losses"
    ),

    "candidate_thresholds": (
        "Unique eligible calibration action-risk scores"
    ),

    "selection_objective": (
        "Maximum calibration coverage satisfying "
        "the requested empirical risk target"
    ),

    "minimum_retained_calibration_records": 30,

    "risk_targets": [
        0.05, 0.10, 0.15, 0.20
    ],

    "no_feasible_threshold_policy": (
        "Defer all; report empirical risk undefined"
    ),

    "score_ties": (
        "Retain all eligible records at or below "
        "the selected threshold"
    ),

    "calibration_risk_is_independent_validation": False,

    "formal_risk_guarantee": False,

    "error_probability_recalibration": (
        "Optional sigmoid recalibration for E03/E04 "
        "using reserved calibration data; report "
        "uncalibrated results separately"
    ),

    "action_risk_primary_recalibration": False,

    "selection_uses_outer_test_labels": False
}

threshold = select_empirical_risk_threshold(
    scores=[0.1, 0.2, 0.3, 0.4],
    observed_losses=[0.0, 0.0, 0.5, 1.0],
    eligible=[1, 1, 1, 1],
    target_risk=0.20,
    minimum_retained=2
)

check(
    "Calibration selects maximum feasible coverage",
    threshold["feasible"]
    and threshold["records"] == 3
)

check(
    "Calibration threshold respects empirical target",
    threshold["empirical_risk"] <= 0.20
)

check(
    "Calibration threshold value",
    np.isclose(
        threshold["threshold"], 0.30
    )
)

unavailable = select_empirical_risk_threshold(
    scores=[0.1, 0.2, 0.3],
    observed_losses=[1.0, 1.0, 1.0],
    eligible=[1, 1, 1],
    target_risk=0.20,
    minimum_retained=2
)

check(
    "Unachievable calibration risk reported",
    not unavailable["feasible"]
    and unavailable["threshold"] is None
)

log("Calibration targets represent empirical objectives.")
log("Formal risk guarantees: NOT ESTABLISHED")

# ============================================================
# 11. EXPERIMENTAL COMPARISON POLICY
# ============================================================

log("\n11. EXPERIMENTAL COMPARISON POLICY")
log("-" * 80)

SELECTIVE_METHODS = [
    {
        "method_id": "S00",
        "action_policy": "FINE_CHILD_ONLY",
        "ranking": "NONE",
        "estimators": []
    },
    {
        "method_id": "S01",
        "action_policy": "FINE_CHILD_ONLY_OR_REVIEW",
        "ranking": "E00",
        "estimators": ["E00"]
    },
    {
        "method_id": "S02",
        "action_policy": "FINE_CHILD_ONLY_OR_REVIEW",
        "ranking": "E03",
        "estimators": ["E03"]
    },
    {
        "method_id": "S03",
        "action_policy": "FINE_CHILD_ONLY_OR_REVIEW",
        "ranking": "E04",
        "estimators": ["E04"]
    },
    {
        "method_id": "S04",
        "action_policy": "FINE_PARENT_OR_REVIEW",
        "ranking": "SELECTED_ACTION_RISK",
        "estimators": ["AR01", "AR02"]
    },
    {
        "method_id": "S05",
        "action_policy": "FINE_PARENT_OR_REVIEW",
        "ranking": "SELECTED_ACTION_RISK",
        "estimators": ["AR03", "AR04"]
    }
]

for item in SELECTIVE_METHODS:

    log(
        f"{item['method_id']} | "
        f"{item['action_policy']} | "
        f"{item['ranking']}"
    )

COMPARISON_POLICY = {
    "primary_error_detection_comparison": [
        "E03", "E04"
    ],

    "primary_selective_comparison": [
        "S04", "S05"
    ],

    "primary_selective_estimators": {
        "S04": ["AR01", "AR02"],
        "S05": ["AR03", "AR04"]
    },

    "primary_changed_information": (
        "Predicted non-conformance probability"
    ),

    "action_candidates_matched": True,

    "available_action_sets_matched": True,

    "estimator_family_matched": True,

    "regularization_matched": True,

    "coverage_matched_within_fold": True,

    "cost_assumptions_matched": True,

    "child_only_comparators": (
        "Use the same thresholded child set without "
        "additional parent-only predictions"
    ),

    "nonselective_empty_predictions": (
        "Count as classification errors with unit loss; "
        "do not misreport them as valid automated coverage"
    ),

    "backoff_comparisons": (
        "S03 versus S05 and S02 versus S04 compare "
        "complete policies rather than isolating a pure "
        "back-off effect because ranking models also differ"
    ),

    "additional_backoff_ablation": (
        "Use AR01 or AR03 alone with FINE action "
        "and compare with the corresponding two-action policy"
    )
}

# ============================================================
# 12. EVIDENCE CLASSIFICATION VALIDATION
# ============================================================

log("\n12. EVIDENCE CLASSIFICATION VALIDATION")
log("-" * 80)

check(
    "Practical effect supported by interval",
    classify_evidence(
        0.06, 0.04, 0.08, 0.03
    ) == "PRACTICAL_EFFECT_SUPPORTED"
)

check(
    "Positive effect with practical point estimate",
    classify_evidence(
        0.04, 0.01, 0.07, 0.03
    ) == "POSITIVE_EFFECT_PRACTICAL_POINT_ESTIMATE"
)

check(
    "Small effect below practical target",
    classify_evidence(
        0.01, 0.002, 0.02, 0.03
    ) == "PRACTICAL_EFFECT_NOT_SUPPORTED"
)

check(
    "Uncertain effect remains inconclusive",
    classify_evidence(
        0.02, -0.01, 0.06, 0.03
    ) == "INCONCLUSIVE"
)

check(
    "Negative effect detected",
    classify_evidence(
        -0.04, -0.08, -0.01, 0.03
    ) == "EVIDENCE_OF_NEGATIVE_EFFECT"
)

check(
    "Undefined effect remains not estimable",
    classify_evidence(
        np.nan, np.nan, np.nan, 0.03
    ) == "NOT_ESTIMABLE"
)

# ============================================================
# 13. RESEARCH DECISION GATES
# ============================================================

log("\n13. RESEARCH DECISION GATES")
log("-" * 80)

GATES = [
    {
        "gate": "G01",
        "name": "Dataset and protocol suitability",
        "required_evidence": (
            "Validated dataset, approved annotation semantics, "
            "documented annotation-version policy, frozen "
            "partitions and approved experimental protocol"
        ),
        "failure_action": (
            "Do not begin empirical model training"
        ),
        "current_status": "CONDITIONAL_PENDING"
    },
    {
        "gate": "G02",
        "name": "Defect-error association",
        "required_evidence": (
            "Estimable adjusted association; positive "
            "expected effect and sensitivity assessment"
        ),
        "practical_effect_candidate": (
            MINIMUM_ASSOCIATION_RD
        ),
        "failure_action": (
            "Report weak, negative or inconclusive association; "
            "RQ2 may still be evaluated because predictive "
            "value does not require marginal association"
        ),
        "current_status": "NOT_TESTED"
    },
    {
        "gate": "G03",
        "name": "Incremental defect prediction value",
        "required_evidence": (
            "Matched E04 versus E03 comparison; "
            "AP improvement, uncertainty interval and "
            "annotation sensitivity results"
        ),
        "practical_effect_candidate": (
            MINIMUM_AP_IMPROVEMENT
        ),
        "failure_action": (
            "Do not claim improved error detection. "
            "RQ3 may be assessed separately using "
            "action-specific risk estimators."
        ),
        "current_status": "NOT_TESTED"
    },
    {
        "gate": "G04",
        "name": "Selective hierarchical benefit",
        "required_evidence": (
            "Matched S05 versus S04 risk reduction at "
            "80% coverage with acceptable specificity "
            "and correct child recall"
        ),
        "practical_effect_candidate": (
            MINIMUM_RISK_REDUCTION
        ),
        "failure_action": (
            "Do not claim effective defect-informed "
            "selective hierarchical prediction"
        ),
        "current_status": "NOT_TESTED"
    },
    {
        "gate": "G05",
        "name": "Generalization and robustness",
        "required_evidence": (
            "Consistent interpretation across held-out folds, "
            "annotation sensitivity analyses, component "
            "weighting and additional seeds where feasible"
        ),
        "failure_action": (
            "Restrict claims to supported experimental "
            "conditions and report instability"
        ),
        "current_status": "NOT_TESTED"
    }
]

for item in GATES:

    log(
        f"{item['gate']} | "
        f"{item['name']} | "
        f"{item['current_status']}"
    )

# ============================================================
# 14. EXPERIMENTAL SUCCESS AND FAILURE POLICY
# ============================================================

log("\n14. EXPERIMENTAL OUTCOME POLICY")
log("-" * 80)

OUTCOME_POLICY = {
    "primary_hypothesis_family": [
        "H1", "H2", "H3"
    ],

    "primary_family_size": 3,

    "adjusted_confidence_level": (
        ADJUSTED_CONFIDENCE
    ),

    "positive_direction_evidence": (
        "Multiplicity-adjusted interval entirely above zero"
    ),

    "practical_point_estimate": (
        "Point estimate reaches prespecified "
        "minimum practical effect"
    ),

    "strong_practical_effect_evidence": (
        "Adjusted lower interval bound reaches "
        "minimum practical effect"
    ),

    "primary_selective_success_requires": [
        "Feasible 80% matched coverage in every outer fold",

        "Positive hierarchical risk reduction",

        "Risk reduction reaches practical target",

        "Multiplicity-adjusted risk interval above zero",

        "Specificity point-estimate loss no greater than 0.05",

        "Correct child recall point-estimate loss "
        "no greater than 0.02"
    ],

    "specificity_and_recall_inference": (
        "Report paired uncertainty intervals separately; "
        "passing point-estimate tolerances does not "
        "establish formal statistical noninferiority"
    ),

    "null_results": (
        "Report transparently; do not replace primary "
        "comparisons with favorable exploratory results"
    ),

    "inconclusive_results": (
        "Distinguish lack of evidence from evidence "
        "that the effect is practically negligible"
    ),

    "negative_results": (
        "Retain as valid empirical findings"
    ),

    "architecture_revision_policy": (
        "Document any post-evaluation changes as "
        "exploratory; independent validation is required "
        "for renewed confirmatory claims"
    ),

    "joint_learning_policy": (
        "Optional extension after independent-learning "
        "pipeline validation"
    ),

    "external_validation_required_for_cross_corpus_claims": True,

    "publication_requires_positive_results": False
}

log("Positive results are not assumed.")
log("Null and negative findings remain valid research outcomes.")
log("Post-test changes must be reported as exploratory.")

# ============================================================
# 15. COMPUTATIONAL EXECUTION GATES
# ============================================================

log("\n15. COMPUTATIONAL EXECUTION GATES")
log("-" * 80)

COMPUTATIONAL_POLICY = {
    "full_transformer_budget_per_seed": baseline[
        "single_seed_transformer_job_budget"
    ],

    "execution_order": [
        "Environment and hardware validation",
        "Traditional baseline implementation",
        "Traditional pipeline correctness tests",
        "Development-only transformer pilot",
        "Transformer resource feasibility assessment",
        "Approve or revise computational budget",
        "Complete grouped baseline evaluation",
        "Generate development OOF predictions",
        "Fit error and action-risk estimators",
        "Reserved calibration evaluation",
        "Frozen outer test evaluation"
    ],

    "pilot_data_scope": (
        "Development partitions only"
    ),

    "outer_test_performance_for_budget_selection": False,

    "primary_classifier_candidate": "B03",

    "resource_limited_fallback": "B02",

    "fallback_decision_timing": (
        "Before examining any outer test performance"
    ),

    "additional_seed_policy": (
        "Use prespecified seed list and report all "
        "completed seeds without selecting the best seed"
    ),

    "model_downloaded": False,

    "hardware_feasibility_verified": False,

    "full_transformer_budget_approved": False
}

log(
    "Full transformer planning budget: "
    f"{COMPUTATIONAL_POLICY['full_transformer_budget_per_seed']}"
)

log("Traditional baselines precede transformer experiments.")
log("No outer test results used for resource decisions.")

# ============================================================
# 16. PRETRAINING APPROVAL REQUIREMENTS
# ============================================================

log("\n16. PRETRAINING APPROVAL REQUIREMENTS")
log("-" * 80)

APPROVAL_REQUIREMENTS = [
    (
        "AP01",
        "Source dataset structural integrity",
        "PASS"
    ),
    (
        "AP02",
        "Binary annotation polarity approval",
        "PENDING"
    ),
    (
        "AP03",
        "Annotation-version limitation acceptance",
        "PENDING"
    ),
    (
        "AP04",
        "Primary population approval",
        "PENDING"
    ),
    (
        "AP05",
        "Taxonomy and target encoding approval",
        "PENDING"
    ),
    (
        "AP06",
        "Duplicate handling policy approval",
        "PENDING"
    ),
    (
        "AP07",
        "Outer and nested partition approval",
        "PENDING"
    ),
    (
        "AP08",
        "Baseline configuration approval",
        "PENDING"
    ),
    (
        "AP09",
        "Evaluation metric and loss approval",
        "PENDING"
    ),
    (
        "AP10",
        "Statistical inference protocol approval",
        "PENDING"
    ),
    (
        "AP11",
        "Hypotheses and practical effect approval",
        "PENDING"
    ),
    (
        "AP12",
        "Selective action and calibration policy approval",
        "PENDING"
    ),
    (
        "AP13",
        "Dataset and protocol freeze",
        "PENDING"
    )
]

approval_df = pd.DataFrame(
    APPROVAL_REQUIREMENTS,
    columns=[
        "approval_id",
        "requirement",
        "status"
    ]
)

log(approval_df.to_string(index=False))

# ============================================================
# 17. SAVE EXPERIMENTAL SPECIFICATION
# ============================================================

log("\n17. SAVE EXPERIMENTAL SPECIFICATION")
log("-" * 80)

tables = {
    "10_research_question_register.csv":
        RESEARCH_QUESTIONS,

    "10_experimental_hypotheses.csv":
        HYPOTHESES,

    "10_action_risk_estimator_register.csv":
        ACTION_RISK_ESTIMATORS,

    "10_selective_method_register.csv":
        SELECTIVE_METHODS,

    "10_research_decision_gates.csv":
        GATES,

    "10_pretraining_approval_requirements.csv":
        approval_df,

    "10_experimental_policy_validation_tests.csv":
        TESTS
}

for filename, data in tables.items():

    save_csv(
        TABLE_DIR / filename,
        data
    )

policies = {
    "10_practical_effect_criteria.json":
        PRACTICAL_CRITERIA,

    "10_selective_action_policy.json":
        ACTION_POLICY,

    "10_action_risk_estimator_configuration.json":
        ACTION_RISK_CONFIG,

    "10_calibration_threshold_policy.json":
        CALIBRATION_POLICY,

    "10_matched_comparison_policy.json":
        COMPARISON_POLICY,

    "10_experimental_outcome_policy.json":
        OUTCOME_POLICY,

    "10_computational_execution_policy.json":
        COMPUTATIONAL_POLICY
}

for filename, data in policies.items():

    save_json(
        VALIDATED_DIR / filename,
        data
    )

# ============================================================
# 18. EXPERIMENTAL PROTOCOL DOCUMENT
# ============================================================

protocol_path = (
    PROTOCOL_DIR /
    "10_experimental_hypotheses_and_decision_gates.md"
)

protocol_text = """# DSHC Research
## Experimental Hypotheses and Research Decision Gates

Status: Provisional

### Primary hypotheses

H1 investigates adjusted associations between
non-conformance and hierarchical classification errors.

H2 investigates the incremental error-detection value
of predicted non-conformance through E04 versus E03.

H3 investigates defect-informed selective hierarchical
prediction through S05 versus S04 at matched 80% coverage.

H4 investigates joint learning and remains exploratory.

### Proposed practical effect criteria

- Adjusted risk difference: at least 0.03.
- Average precision improvement: at least 0.03.
- Hierarchical risk reduction: at least 0.02.
- Maximum specificity loss: 0.05.
- Maximum correct child recall loss: 0.02.

These are proposed planning thresholds and are not
validated practitioner preferences.

### Action-specific risk estimation

Exact-set error probability is insufficient for
estimating the expected loss of parent back-off.

Separate Ridge regression estimators will predict
fine-grained and parent-level action losses.

The control models use E03 features.

The defect-informed models use E04 features.

Candidate predictions, model configuration and
evaluation conditions must remain matched.

The initial policy permits fine-grained predictions,
whole-prediction parent back-off and review.

Branch-specific mixed back-off is deferred.

### Statistical evidence

Report ordinary 95% confidence intervals and
Bonferroni-adjusted intervals for the three primary
hypothesis estimands.

Distinguish statistical evidence of a positive effect
from evidence of practically meaningful improvement.

Specificity and recall tolerances are descriptive
success criteria rather than established statistical
noninferiority guarantees.

### Decision gates

G01: Dataset and protocol suitability.

G02: Defect-error association.

G03: Incremental defect prediction value.

G04: Selective hierarchical benefit.

G05: Generalization and robustness.

Negative and inconclusive results must be reported.
No proposed method is assumed to be effective.

### Computational feasibility

Traditional baselines are implemented before the
complete transformer experiment.

Transformer feasibility must be assessed using
development-only experiments before outer test access.

### Current approval status

Dataset freeze, annotation approval and final
experimental protocol approval remain pending.

No predictive model training has been performed.
"""

protocol_path.write_text(
    protocol_text,
    encoding="utf-8"
)

SAVED.append(protocol_path)

assert sha256(SOURCE) == source_hash

log("Source dataset preservation: PASS")

# ============================================================
# 19. EXPERIMENTAL HYPOTHESES MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",
    "phase": 3,
    "script": "10",

    "created_at": datetime.now().isoformat(),

    "source_dataset_sha256": source_hash,

    "research_question_count": len(
        RESEARCH_QUESTIONS
    ),

    "hypothesis_count": len(HYPOTHESES),

    "primary_hypothesis_count": 3,

    "exploratory_hypothesis_count": 1,

    "action_risk_estimator_count": len(
        ACTION_RISK_ESTIMATORS
    ),

    "research_decision_gate_count": len(GATES),

    "pretraining_approval_requirement_count": len(
        APPROVAL_REQUIREMENTS
    ),

    "validation_test_count": len(TESTS),

    "all_policy_tests_passed": all(
        item["status"] == "PASS"
        for item in TESTS
    ),

    "practical_effect_criteria": PRACTICAL_CRITERIA,

    "hypotheses": HYPOTHESES,

    "research_decision_gates": GATES,

    "action_policy": ACTION_POLICY,

    "action_risk_configuration": ACTION_RISK_CONFIG,

    "experimental_outcome_policy": OUTCOME_POLICY,

    "calibration_policy": CALIBRATION_POLICY,

    "hypotheses_constructed": True,

    "practical_criteria_constructed": True,

    "selective_action_utility_created": True,

    "selective_action_utility_validated": True,

    "calibration_threshold_utility_validated": True,

    "action_risk_estimator_fitting_implemented": False,

    "action_risk_models_fitted": False,

    "adjusted_association_estimator_implemented": False,

    "hypotheses_finalized": False,

    "practical_criteria_approved": False,

    "selective_action_algorithm_finalized": False,

    "calibration_policy_finalized": False,

    "binary_polarities_approved": annotation[
        "all_binary_polarities_approved"
    ],

    "annotation_version_policy_finalized": annotation[
        "annotation_version_policy_finalized"
    ],

    "experimental_protocol_finalized": False,

    "formal_statistical_power_established": False,

    "formal_risk_guarantee_established": False,

    "dataset_frozen": False,

    "modeling_approved": False,

    "model_training_performed": False,

    "empirical_hypotheses_tested": False,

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
    "10_experimental_hypotheses_decision_gates_manifest.json"
)

save_json(
    manifest_path,
    manifest
)

# ============================================================
# 20. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("10 | FINAL EXPERIMENTAL HYPOTHESES SUMMARY")
log("=" * 80)

log(f"Research questions          : {len(RESEARCH_QUESTIONS)}")
log(f"Experimental hypotheses     : {len(HYPOTHESES)}")
log("Primary hypotheses          : 3")
log("Exploratory hypotheses      : 1")

log(
    f"Action-risk estimators      : "
    f"{len(ACTION_RISK_ESTIMATORS)}"
)

log(
    f"Research decision gates     : "
    f"{len(GATES)}"
)

log(
    f"Pretraining approvals       : "
    f"{len(APPROVAL_REQUIREMENTS)}"
)

log(
    f"Policy validation tests     : "
    f"{len(TESTS)}/{len(TESTS)} PASS"
)

log("\nPRIMARY PRACTICAL EFFECT CRITERIA")

log(f"H1 minimum risk difference  : {MINIMUM_ASSOCIATION_RD}")
log(f"H2 minimum AP improvement   : {MINIMUM_AP_IMPROVEMENT}")
log(f"H3 minimum risk reduction   : {MINIMUM_RISK_REDUCTION}")
log(f"Maximum specificity loss    : {MAXIMUM_SPECIFICITY_LOSS}")
log(f"Maximum child recall loss   : {MAXIMUM_CHILD_RECALL_LOSS}")
log(f"Primary matched coverage    : {PRIMARY_COVERAGE:.0%}")

log("\nRESEARCH STATUS")

log("Experimental hypotheses constructed : COMPLETED")
log("Research decision gates constructed : COMPLETED")
log("Selective action utility validation  : PASS")
log("Calibration threshold validation     : PASS")
log("Practical effect criteria approval   : PENDING")
log("Action-risk estimator fitting        : PENDING")
log("Adjusted association implementation  : PENDING")
log("Binary polarity approval             : PENDING")
log("Annotation-version policy approval   : PENDING")
log("Experimental protocol approval       : PENDING")
log("Dataset freeze                       : PENDING")
log("Modeling approval                    : PENDING")
log("Empirical hypotheses tested          : NO")
log("Model training                       : NO")
log("Records removed                      : 0")
log("Labels modified                      : 0")

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED:

    log(str(path.relative_to(ROOT)))

report_path = (
    REPORT_DIR /
    "10_experimental_hypotheses_decision_gates_report.txt"
)

log(str(report_path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("10 | EXPERIMENTAL HYPOTHESES SPECIFICATION COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
