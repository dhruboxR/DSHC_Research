from pathlib import Path
import hashlib
import importlib.util
import json
import math
import sys

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss
)


ROOT = Path.cwd()

WORK = ROOT / "experiments/independent_evaluation"

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

CONFIG = WORK / "configs"
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"

for directory in [CONFIG, TABLES, VALIDATED]:
    directory.mkdir(parents=True, exist_ok=True)


SEED = 2026
SYNTHETIC_REPLICATES = 1000
FINAL_REPLICATES = 10000

CHECKS = []
SAVED = []


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
print("08A | EQUAL-COMPONENT WEIGHTING AND DECISION GATES")
print("=" * 72)


# ----------------------------------------------------------
# 1. Validation utilities
# ----------------------------------------------------------

def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed
    })

    if not passed:
        raise RuntimeError(name)


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def find_frozen(name):

    matches = list(FREEZE.rglob(name))

    check(
        f"Unique frozen source: {name}",
        len(matches) == 1
    )

    return matches[0]


def read_json(path):

    return json.loads(path.read_text())


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ) + "\n"
    )

    SAVED.append(path)


def save_csv(path, frame):

    frame.to_csv(path, index=False)

    SAVED.append(path)


# ----------------------------------------------------------
# 2. Verify frozen release
# ----------------------------------------------------------

release_path = FREEZE / "DSHC_v1_release_manifest.json"

check(
    "Frozen release manifest checksum",
    sha256(release_path) ==
    "a109f60d8e1aec0cf51440acf0724379ab0724a81796bf8dbb37790d8d81511b"
)

release = read_json(release_path)

inventory = release["artifacts"]

check(
    "Frozen artifact inventory size",
    len(inventory) == 422
)

for item in inventory:

    path = FREEZE / item["path"]

    check(
        f"Frozen artifact exists: {item['path']}",
        path.is_file()
    )

    check(
        f"Frozen checksum: {item['path']}",
        sha256(path) == item["sha256"]
    )


# ----------------------------------------------------------
# 3. Recover scientific decision policy
# ----------------------------------------------------------

outcome_path = find_frozen(
    "10_experimental_outcome_policy.json"
)

criteria_path = find_frozen(
    "10_practical_effect_criteria.json"
)

outcome_policy = read_json(outcome_path)
criteria = read_json(criteria_path)

MINIMUM_EFFECTS = {
    "H1": criteria["H1_minimum_adjusted_risk_difference"],
    "H2": criteria["H2_minimum_average_precision_gain"],
    "H3": criteria["H3_minimum_hierarchical_risk_reduction"]
}

MAX_SPECIFICITY_LOSS = criteria[
    "H3_maximum_specificity_loss"
]

MAX_RECALL_LOSS = criteria[
    "H3_maximum_correct_child_recall_loss"
]

PRIMARY_COVERAGE = criteria[
    "H3_primary_coverage"
]

CONFIDENCE = criteria[
    "ordinary_confidence_level"
]

ADJUSTED_CONFIDENCE = criteria[
    "multiplicity_adjusted_confidence_level"
]

check(
    "Frozen practical effect criteria",
    MINIMUM_EFFECTS == {
        "H1": 0.03,
        "H2": 0.03,
        "H3": 0.02
    }
)

check(
    "Frozen selective constraints",
    MAX_SPECIFICITY_LOSS == 0.05
    and MAX_RECALL_LOSS == 0.02
    and PRIMARY_COVERAGE == 0.8
)

check(
    "Bonferroni confidence level",
    np.isclose(
        ADJUSTED_CONFIDENCE,
        1 - 0.05 / 3
    )
)

check(
    "Primary hypothesis family",
    outcome_policy["primary_hypothesis_family"]
    == ["H1", "H2", "H3"]
)

check(
    "Negative findings permitted",
    outcome_policy[
        "publication_requires_positive_results"
    ] is False
)


# ----------------------------------------------------------
# 4. Recover frozen inference utilities
# ----------------------------------------------------------

def load_module(name, path):

    sys.path.insert(0, str(path.parent))

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module


statistical = load_module(
    "dshc_statistical_inference",
    find_frozen("dshc_statistical_inference.py")
)

statistical_v2 = load_module(
    "dshc_statistical_inference_v2",
    find_frozen("dshc_statistical_inference_v2.py")
)

selective = load_module(
    "dshc_selective_policy",
    find_frozen("dshc_selective_policy.py")
)

classify_evidence = selective.classify_evidence

paired_cluster_bootstrap = (
    statistical.paired_cluster_bootstrap
)

check(
    "Frozen evidence classification callable",
    callable(classify_evidence)
)

check(
    "Frozen bootstrap callable",
    callable(paired_cluster_bootstrap)
)


# ----------------------------------------------------------
# 5. Equal-component weighting
# ----------------------------------------------------------

def component_weights(groups, strata):

    groups = np.asarray(groups, dtype=str)
    strata = np.asarray(strata, dtype=str)

    if (
        groups.ndim != 1
        or strata.ndim != 1
        or len(groups) != len(strata)
        or len(groups) == 0
    ):
        raise ValueError("Invalid component metadata")

    metadata = pd.DataFrame({
        "group": groups,
        "stratum": strata
    })

    sizes = metadata.groupby(
        ["stratum", "group"]
    )["group"].transform("size")

    weights = 1.0 / sizes.to_numpy(dtype=float)

    if not np.isfinite(weights).all():
        raise RuntimeError("Nonfinite component weights")

    return weights


def weighted_mean(values, weights):

    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if values.shape != weights.shape:
        raise ValueError("Weight shape mismatch")

    if (
        len(values) == 0
        or not np.isfinite(values).all()
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
    ):
        return np.nan

    return float(
        np.average(values, weights=weights)
    )


def occurrence_weights(original_weights, indices):

    # Each complete sampled occurrence retains one
    # unit of component mass. Do not recompute sizes
    # after duplicated bootstrap draws.

    return original_weights[
        np.asarray(indices, dtype=int)
    ]


# ----------------------------------------------------------
# 6. Weighted error detection metrics
# ----------------------------------------------------------

def weighted_error_metrics(y, scores, weights):

    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if not (
        y.shape == scores.shape == weights.shape
    ):
        raise ValueError("Metric input mismatch")

    if len(y) == 0:
        raise ValueError("Empty evaluation population")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Nonbinary outcome")

    if not (
        np.isfinite(scores).all()
        and np.isfinite(weights).all()
        and np.all(weights > 0)
        and np.all((scores >= 0) & (scores <= 1))
    ):
        raise ValueError("Invalid scores or weights")

    both_classes = len(np.unique(y)) == 2

    return {
        "average_precision": float(
            average_precision_score(
                y,
                scores,
                sample_weight=weights
            )
        ) if both_classes else np.nan,

        "auroc": float(
            roc_auc_score(
                y,
                scores,
                sample_weight=weights
            )
        ) if both_classes else np.nan,

        "brier": float(
            brier_score_loss(
                y,
                scores,
                sample_weight=weights
            )
        )
    }


# ----------------------------------------------------------
# 7. Weighted selective risk
# ----------------------------------------------------------

def weighted_fixed_budget(
    losses,
    scores,
    eligible,
    ids,
    weights,
    coverage
):

    losses = np.asarray(losses, dtype=float)
    scores = np.asarray(scores, dtype=float)
    eligible = np.asarray(eligible)
    ids = np.asarray(ids, dtype=str)
    weights = np.asarray(weights, dtype=float)

    n = len(ids)

    if not (
        losses.shape
        == scores.shape
        == eligible.shape
        == weights.shape
        == ids.shape
        == (n,)
    ):
        raise ValueError("Selective input mismatch")

    if eligible.dtype != bool:
        raise ValueError("Invalid eligibility mask")

    if not 0 < coverage <= 1:
        raise ValueError("Invalid coverage")

    if n == 0:
        raise ValueError("Empty population")

    if (
        not np.isfinite(weights).all()
        or np.any(weights <= 0)
    ):
        raise ValueError("Invalid weights")

    # Reuse frozen eligibility and value validation.

    reference = statistical_v2.fixed_budget_risk(
        losses,
        scores,
        eligible,
        ids,
        coverage
    )

    required = math.ceil(n * coverage)

    available = np.flatnonzero(eligible)

    if len(available) < required:

        return {
            "feasible": False,
            "risk": np.nan,
            "unweighted_risk": np.nan,
            "coverage": np.nan,
            "weighted_coverage": np.nan,
            "retained_weight": np.nan,
            "retained_records": 0
        }

    # Match frozen deterministic ranking.
    # Position resolves repeated bootstrap IDs.

    order = np.lexsort((
        available,
        ids[available],
        scores[available]
    ))

    selected = available[order[:required]]

    risk = weighted_mean(
        losses[selected],
        weights[selected]
    )

    unweighted_risk = float(
        losses[selected].mean()
    )

    if not np.isclose(
        unweighted_risk,
        reference["risk"]
    ):
        raise RuntimeError(
            "Frozen ranking reproduction failed"
        )

    return {
        "feasible": True,
        "risk": risk,
        "unweighted_risk": unweighted_risk,
        "coverage": required / n,
        "weighted_coverage": float(
            weights[selected].sum()
            / weights.sum()
        ),
        "retained_weight": float(
            weights[selected].sum()
        ),
        "retained_records": required
    }


# ----------------------------------------------------------
# 8. Scientific decision gates
# ----------------------------------------------------------

def scientific_decision(
    hypothesis,
    estimate,
    lower,
    upper,
    feasible_all_folds=True,
    specificity_loss=None,
    recall_loss=None
):

    if hypothesis not in MINIMUM_EFFECTS:
        raise ValueError("Unknown hypothesis")

    minimum = MINIMUM_EFFECTS[hypothesis]

    if hypothesis == "H3" and not feasible_all_folds:

        return {
            "hypothesis": hypothesis,
            "evidence": "NOT_ESTIMABLE",
            "success": False,
            "gate": "INFEASIBLE_PRIMARY_COVERAGE"
        }

    evidence = classify_evidence(
        estimate,
        lower,
        upper,
        minimum
    )

    finite = np.isfinite([
        estimate,
        lower,
        upper
    ]).all()

    positive_direction = bool(
        finite and lower > 0
    )

    practical_point = bool(
        finite and estimate >= minimum
    )

    strong_practical = bool(
        finite and lower >= minimum
    )

    gate = "PASS"

    success = (
        positive_direction
        and practical_point
    )

    if not finite:

        gate = "NOT_ESTIMABLE"

    elif hypothesis == "H3":

        constraints_available = (
            specificity_loss is not None
            and recall_loss is not None
            and np.isfinite([
                specificity_loss,
                recall_loss
            ]).all()
        )

        if not constraints_available:

            success = False
            gate = "MISSING_SECONDARY_CONSTRAINTS"

        elif (
            specificity_loss > MAX_SPECIFICITY_LOSS
            or recall_loss > MAX_RECALL_LOSS
        ):

            success = False
            gate = "SELECTIVE_CONSTRAINT_FAILED"

    if gate == "PASS" and not success:
        gate = "PRIMARY_EFFECT_CRITERIA_NOT_MET"

    return {
        "hypothesis": hypothesis,
        "evidence": evidence,
        "positive_direction": positive_direction,
        "practical_point_estimate": practical_point,
        "strong_practical_evidence": strong_practical,
        "success": bool(success),
        "gate": gate
    }


# ----------------------------------------------------------
# 9. Synthetic component population
# ----------------------------------------------------------

rng = np.random.default_rng(SEED)

rows = []

for fold in [1, 2, 3]:

    for component, size in enumerate(
        [2, 4, 6, 8, 10],
        start=1
    ):

        for record in range(size):

            rows.append({
                "outer_fold": fold,
                "component": f"{fold}_{component}",
                "requirementID":
                    f"{fold}_{component}_{record}"
            })

frame = pd.DataFrame(rows)

groups = frame["component"].to_numpy()
strata = frame["outer_fold"].to_numpy()
ids = frame["requirementID"].to_numpy()

n = len(frame)

weights = component_weights(
    groups,
    strata
)

frame["component_weight"] = weights

component_profiles = frame.groupby(
    ["outer_fold", "component"],
    as_index=False
).agg(
    records=("requirementID", "size"),
    total_weight=("component_weight", "sum")
)

check(
    "Equal total component weight",
    np.allclose(
        component_profiles["total_weight"],
        1.0
    )
)

check(
    "Total mass equals component count",
    np.isclose(
        weights.sum(),
        len(component_profiles)
    )
)

check(
    "Unequal record weights",
    len(np.unique(weights)) > 1
)


# ----------------------------------------------------------
# 10. Repeated component occurrence validation
# ----------------------------------------------------------

first_component = np.flatnonzero(
    groups == groups[0]
)

second_component = np.flatnonzero(
    groups == groups[
        len(first_component)
    ]
)

repeated = np.concatenate([
    first_component,
    first_component,
    second_component
])

repeated_weights = occurrence_weights(
    weights,
    repeated
)

check(
    "Repeated component occurrences preserved",
    np.isclose(
        repeated_weights.sum(),
        3.0
    )
)

check(
    "Repeated identifiers retained",
    len(np.unique(repeated))
    < len(repeated)
)

check(
    "Controlled component mean",
    np.isclose(
        weighted_mean(
            np.array([0.0, 1.0, 1.0]),
            np.array([1.0, 0.5, 0.5])
        ),
        0.5
    )
)


# ----------------------------------------------------------
# 11. Synthetic weighted error inference
# ----------------------------------------------------------

y = rng.integers(0, 2, n)

e03 = np.clip(
    0.45 + 0.10 * y
    + rng.normal(0, 0.20, n),
    0,
    1
)

e04 = np.clip(
    0.30 + 0.40 * y
    + rng.normal(0, 0.15, n),
    0,
    1
)

metric_rows = []

for weighting, current_weights in [
    ("REQUIREMENT", np.ones(n)),
    ("EQUAL_COMPONENT", weights)
]:

    for estimator, scores in [
        ("E03", e03),
        ("E04", e04)
    ]:

        metrics = weighted_error_metrics(
            y,
            scores,
            current_weights
        )

        metric_rows.append({
            "weighting": weighting,
            "estimator": estimator,
            **metrics
        })


def weighted_h2(indices):

    w = occurrence_weights(
        weights,
        indices
    )

    first = weighted_error_metrics(
        y[indices],
        e03[indices],
        w
    )

    second = weighted_error_metrics(
        y[indices],
        e04[indices],
        w
    )

    return (
        second["average_precision"]
        - first["average_precision"]
    )


h2_result, h2_values = paired_cluster_bootstrap(
    groups,
    strata,
    weighted_h2,
    n_bootstrap=SYNTHETIC_REPLICATES,
    confidence=CONFIDENCE,
    seed=SEED,
    minimum_valid_fraction=0.95
)

check(
    "Weighted H2 point estimate reproduced",
    np.isclose(
        h2_result["point_estimate"],
        weighted_h2(np.arange(n))
    )
)

check(
    "Weighted H2 bootstrap interval available",
    h2_result["interval_available"]
)

check(
    "Weighted H2 replicate count",
    len(h2_values)
    == h2_result["valid_replicates"]
)


# ----------------------------------------------------------
# 12. Synthetic weighted selective inference
# ----------------------------------------------------------

baseline_losses = np.full(n, 0.50)
proposed_losses = np.full(n, 0.25)

baseline_scores = rng.uniform(0, 1, n)
proposed_scores = rng.uniform(0, 1, n)

eligible = np.ones(n, dtype=bool)

selective_profiles = []

for fold in [1, 2, 3]:

    ix = np.flatnonzero(
        strata == fold
    )

    for policy, losses, scores in [
        ("S04", baseline_losses, baseline_scores),
        ("S05", proposed_losses, proposed_scores)
    ]:

        result = weighted_fixed_budget(
            losses[ix],
            scores[ix],
            eligible[ix],
            ids[ix],
            weights[ix],
            PRIMARY_COVERAGE
        )

        check(
            f"{policy}/{fold}: primary coverage feasible",
            result["feasible"]
        )

        selective_profiles.append({
            "outer_fold": fold,
            "policy": policy,
            **result
        })


def weighted_h3(indices):

    weighted_loss = {
        "S04": 0.0,
        "S05": 0.0
    }

    retained_mass = {
        "S04": 0.0,
        "S05": 0.0
    }

    for fold in np.unique(strata[indices]):

        ix = indices[
            strata[indices] == fold
        ]

        w = occurrence_weights(
            weights,
            ix
        )

        for policy, losses, scores in [
            ("S04", baseline_losses, baseline_scores),
            ("S05", proposed_losses, proposed_scores)
        ]:

            result = weighted_fixed_budget(
                losses[ix],
                scores[ix],
                eligible[ix],
                ids[ix],
                w,
                PRIMARY_COVERAGE
            )

            if not result["feasible"]:
                return np.nan

            mass = result["retained_weight"]

            weighted_loss[policy] += (
                mass * result["risk"]
            )

            retained_mass[policy] += mass

    return (
        weighted_loss["S04"]
        / retained_mass["S04"]
        -
        weighted_loss["S05"]
        / retained_mass["S05"]
    )


h3_result, h3_values = paired_cluster_bootstrap(
    groups,
    strata,
    weighted_h3,
    n_bootstrap=SYNTHETIC_REPLICATES,
    confidence=CONFIDENCE,
    seed=SEED,
    minimum_valid_fraction=0.95
)

check(
    "Controlled H3 weighted reduction",
    np.isclose(
        h3_result["point_estimate"],
        0.25
    )
)

check(
    "Controlled H3 weighted interval",
    np.isclose(h3_result["ci_lower"], 0.25)
    and np.isclose(h3_result["ci_upper"], 0.25)
)

check(
    "Weighted H3 valid replicates",
    len(h3_values) == SYNTHETIC_REPLICATES
)


# Infeasible coverage fixture.

limited = eligible.copy()
limited[n // 2:] = False

limited_losses = baseline_losses.copy()
limited_scores = baseline_scores.copy()

limited_losses[~limited] = np.nan
limited_scores[~limited] = np.nan

infeasible = weighted_fixed_budget(
    limited_losses,
    limited_scores,
    limited,
    ids,
    weights,
    PRIMARY_COVERAGE
)

check(
    "Undefined risk under infeasible coverage",
    not infeasible["feasible"]
    and np.isnan(infeasible["risk"])
)


# ----------------------------------------------------------
# 13. Scientific evidence validation
# ----------------------------------------------------------

decision_cases = [
    (
        "STRONG_PRACTICAL",
        0.08, 0.04, 0.12,
        "PRACTICAL_EFFECT_SUPPORTED"
    ),
    (
        "POSITIVE_PRACTICAL_POINT",
        0.05, 0.01, 0.09,
        "POSITIVE_EFFECT_PRACTICAL_POINT_ESTIMATE"
    ),
    (
        "BELOW_PRACTICAL_TARGET",
        0.01, -0.01, 0.02,
        "PRACTICAL_EFFECT_NOT_SUPPORTED"
    ),
    (
        "POSITIVE_SMALL_POINT",
        0.02, 0.01, 0.05,
        "POSITIVE_EFFECT_BELOW_PRACTICAL_TARGET"
    ),
    (
        "NEGATIVE_EFFECT",
        -0.05, -0.09, -0.01,
        "EVIDENCE_OF_NEGATIVE_EFFECT"
    ),
    (
        "INCONCLUSIVE",
        0.02, -0.03, 0.08,
        "INCONCLUSIVE"
    ),
    (
        "NOT_ESTIMABLE",
        np.nan, np.nan, np.nan,
        "NOT_ESTIMABLE"
    )
]

decision_profiles = []

for case, estimate, lower, upper, expected in decision_cases:

    result = scientific_decision(
        "H2",
        estimate,
        lower,
        upper
    )

    check(
        f"Frozen evidence rule: {case}",
        result["evidence"] == expected
    )

    decision_profiles.append({
        "case": case,
        "estimate": estimate,
        "adjusted_lower": lower,
        "adjusted_upper": upper,
        **result
    })


# H3 additional success requirements.

h3_cases = [
    ("ALL_CONSTRAINTS_PASS", True, 0.03, 0.01, True),
    ("SPECIFICITY_FAIL", True, 0.06, 0.01, False),
    ("RECALL_FAIL", True, 0.03, 0.03, False),
    ("COVERAGE_FAIL", False, 0.03, 0.01, False),
    ("MISSING_METRICS", True, None, None, False),
    ("BOUNDARY_PASS", True, 0.05, 0.02, True)
]

for case, feasible, spec_loss, recall_loss, expected in h3_cases:

    result = scientific_decision(
        "H3",
        estimate=0.05,
        lower=0.01,
        upper=0.09,
        feasible_all_folds=feasible,
        specificity_loss=spec_loss,
        recall_loss=recall_loss
    )

    check(
        f"H3 decision constraint: {case}",
        result["success"] == expected
    )

    decision_profiles.append({
        "case": case,
        "estimate": 0.05,
        "adjusted_lower": 0.01,
        "adjusted_upper": 0.09,
        **result
    })


# ----------------------------------------------------------
# 14. Save sensitivity contract
# ----------------------------------------------------------

contract = {
    "research_name": "DSHC",
    "phase": 9,
    "script": "08A",

    "primary_weighting": "REQUIREMENT",
    "secondary_weighting": "EQUAL_COMPONENT",

    "component_weight_definition":
        "One divided by the original fold-specific component size",

    "bootstrap_weight_policy":
        "Preserve unit weight for each sampled component occurrence",

    "primary_estimands_changed": False,

    "weighted_H2": {
        "average_precision": "SYNTHETIC_VALIDATED",
        "auroc": "SYNTHETIC_VALIDATED",
        "brier": "SYNTHETIC_VALIDATED"
    },

    "weighted_H3": {
        "status": "SYNTHETIC_VALIDATED",
        "coverage_budget": "ORIGINAL_REQUIREMENT_COUNT",
        "risk": "WEIGHTED_MEAN_OF_RETAINED_LOSSES",
        "weighted_coverage_reported_separately": True,
        "sensitivity_convention_requires_approval": True
    },

    "weighted_H1_association_refitting":
        "PENDING_IMPLEMENTATION",

    "decision_policy_source":
        str(outcome_path.relative_to(ROOT)),

    "decision_policy_sha256":
        sha256(outcome_path),

    "minimum_effects": MINIMUM_EFFECTS,

    "maximum_specificity_loss":
        MAX_SPECIFICITY_LOSS,

    "maximum_recall_loss":
        MAX_RECALL_LOSS,

    "primary_coverage":
        PRIMARY_COVERAGE,

    "ordinary_confidence":
        CONFIDENCE,

    "adjusted_confidence":
        ADJUSTED_CONFIDENCE,

    "registered_final_replicates":
        FINAL_REPLICATES,

    "specificity_recall_noninferiority_established":
        False,

    "empirical_evaluation_performed":
        False,

    "primary_hypotheses_tested":
        False,

    "reserved_calibration_access":
        False,

    "outer_test_access":
        False,

    "frozen_artifacts_modified":
        False
}

save_json(
    CONFIG /
    "08A_equal_component_decision_contract.json",
    contract
)

save_csv(
    TABLES /
    "08A_synthetic_component_weights.csv",
    component_profiles
)

save_csv(
    TABLES /
    "08A_synthetic_weighted_error_metrics.csv",
    pd.DataFrame(metric_rows)
)

save_csv(
    TABLES /
    "08A_synthetic_weighted_selective_metrics.csv",
    pd.DataFrame(selective_profiles)
)

save_csv(
    TABLES /
    "08A_synthetic_decision_gates.csv",
    pd.DataFrame(decision_profiles)
)

bootstrap_profiles = pd.DataFrame([
    {
        "hypothesis": "H2",
        **h2_result
    },
    {
        "hypothesis": "H3",
        **h3_result
    }
])

save_csv(
    TABLES /
    "08A_synthetic_weighted_bootstrap.csv",
    bootstrap_profiles
)


# ----------------------------------------------------------
# 15. Final frozen integrity verification
# ----------------------------------------------------------

for item in inventory:

    check(
        f"Final frozen checksum: {item['path']}",
        sha256(FREEZE / item["path"])
        == item["sha256"]
    )

check(
    "Final frozen manifest integrity",
    sha256(release_path) ==
    "a109f60d8e1aec0cf51440acf0724379ab0724a81796bf8dbb37790d8d81511b"
)

save_csv(
    VALIDATED /
    "08A_equal_component_validation_checks.csv",
    pd.DataFrame(CHECKS)
)

manifest = {
    "phase": 9,
    "script": "08A",
    "validation_checks": len(CHECKS),
    "failed_checks": 0,
    "frozen_artifacts_verified": len(inventory),

    "exported_artifacts": [
        {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path)
        }
        for path in SAVED
    ],

    "empirical_evaluation_performed": False,
    "primary_hypotheses_tested": False,
    "reserved_calibration_access": False,
    "outer_test_access": False
}

save_json(
    VALIDATED /
    "08A_equal_component_decision_manifest.json",
    manifest
)


# ----------------------------------------------------------
# 16. Final summary
# ----------------------------------------------------------

print("\n" + "=" * 72)
print("08A | FINAL EQUAL-COMPONENT AND DECISION SUMMARY")
print("=" * 72)

print(
    f"Frozen artifacts verified    : {len(inventory)}"
)

print(
    f"Synthetic records            : {n}"
)

print(
    f"Synthetic components         : {len(component_profiles)}"
)

print(
    f"Weighted metric profiles     : {len(metric_rows)}"
)

print(
    f"Weighted selective profiles  : {len(selective_profiles)}"
)

print(
    f"Decision gate cases          : {len(decision_profiles)}"
)

print(
    f"Validation checks            : {len(CHECKS)}"
)

print("Failed validation checks     : 0")

print("\nSYNTHETIC WEIGHTED INFERENCE")

print(
    bootstrap_profiles[[
        "hypothesis",
        "point_estimate",
        "valid_replicates",
        "ci_lower",
        "ci_upper"
    ]].to_string(index=False)
)

print("\nRESEARCH STATUS")

for name, status in [
    ("Equal-component weights", "VALIDATED"),
    ("Repeated bootstrap occurrences", "VALIDATED"),
    ("Weighted H2 inference", "SYNTHETIC VALIDATED"),
    ("Weighted H3 inference", "SYNTHETIC VALIDATED"),
    ("Weighted H1 refitting", "PENDING"),
    ("Sensitivity convention approval", "PENDING"),
    ("Frozen scientific decisions", "INTEGRATED"),
    ("H3 selective constraints", "VALIDATED"),
    ("Primary weighting", "PRESERVED"),
    ("Primary hypotheses H1/H2/H3", "UNTESTED"),
    ("Empirical inference", "NOT PERFORMED"),
    ("Reserved calibration access", "BLOCKED"),
    ("Outer test access", "BLOCKED"),
    ("Frozen artifacts modified", "NO")
]:

    print(f"{name:33s}: {status}")

print("\n" + "=" * 72)
print("08A | SYNTHETIC WEIGHTING VALIDATION COMPLETED")
print("=" * 72)
