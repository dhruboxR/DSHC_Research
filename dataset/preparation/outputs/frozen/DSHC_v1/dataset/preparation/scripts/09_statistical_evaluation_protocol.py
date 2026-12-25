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
# 09 | STATISTICAL EVALUATION AND INFERENCE PROTOCOL
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

EXP = ROOT / "dataset/exploration/outputs"
PREP = ROOT / "dataset/preparation/outputs"

REPORT_DIR = PREP / "reports"
TABLE_DIR = PREP / "tables"
VALIDATED_DIR = PREP / "validated"
SPLIT_DIR = PREP / "splits"
SCRIPT_DIR = ROOT / "dataset/preparation/scripts"

PROTOCOL_DIR = ROOT / "documentation/experimental_protocol"

SOURCE = EXP / "validated/Promise++_utf8_candidate.csv"

BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 2026
CONFIDENCE_LEVEL = 0.95
ALPHA = 0.05
MINIMUM_VALID_BOOTSTRAP_FRACTION = 0.95

REPORT = []
SAVED = []
TESTS = []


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
log("09 | STATISTICAL EVALUATION AND INFERENCE")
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

evaluation = read_json(
    VALIDATED_DIR /
    "08_evaluation_metrics_hierarchical_loss_manifest.json"
)

assert evaluation["all_metric_tests_passed"] is True

assert evaluation[
    "actual_model_predictions_evaluated"
] is False

log(f"Verified inherited artifacts: {len(verified)}")
log("Artifact integrity: PASS")
log("Dataset checksum: PASS")

# ============================================================
# 2. STATISTICAL EVALUATION POPULATION
# ============================================================

log("\n2. STATISTICAL EVALUATION POPULATION")
log("-" * 80)

primary = read_csv(
    VALIDATED_DIR /
    "04_primary_population_retained.csv"
)

outer = read_csv(
    SPLIT_DIR /
    "05_outer_partition_assignments.csv"
)

targets = read_csv(
    VALIDATED_DIR /
    "03_primary_hierarchical_targets.csv"
)

defects = read_csv(
    VALIDATED_DIR /
    "03_primary_provisional_defect_targets.csv"
)

taxonomy = read_json(
    VALIDATED_DIR /
    "03_hierarchical_taxonomy.json"
)

test = outer.loc[
    outer["partition"].eq("test")
    & outer["requirementID"].isin(
        primary["requirementID"]
    )
].copy()

assert len(test) == 1726
assert test["requirementID"].is_unique

assert test["projectID"].nunique() == 82
assert test["leakage_group"].nunique() == 75

assert set(test["requirementID"]) == set(
    primary["requirementID"]
)

assert test.groupby(
    "leakage_group"
)["fold"].nunique().max() == 1

test = test.rename(
    columns={"fold": "outer_fold"}
)

test["outer_fold"] = pd.to_numeric(
    test["outer_fold"]
).astype(int)

log(f"Pooled test requirements: {len(test)}")
log(f"Projects: {test['projectID'].nunique()}")
log(f"Leakage components: {test['leakage_group'].nunique()}")
log("Every requirement has one outer test assignment.")

# ============================================================
# 3. COMPONENT SUPPORT AND CONCENTRATION
# ============================================================

log("\n3. COMPONENT SUPPORT AND CONCENTRATION")
log("-" * 80)

component_profiles = []

for (fold, group_id), group in test.groupby(
    ["outer_fold", "leakage_group"]
):

    component_profiles.append({
        "outer_fold": int(fold),
        "leakage_group": group_id,
        "records": len(group),
        "projects": group["projectID"].nunique()
    })

component_df = pd.DataFrame(
    component_profiles
)

component_summary = []

scopes = {
    "pooled": test
}

for fold in [1, 2, 3]:

    scopes[f"fold_{fold}"] = test.loc[
        test["outer_fold"].eq(fold)
    ]

for name, subset in scopes.items():

    sizes = subset[
        "leakage_group"
    ].value_counts().to_numpy()

    shares = sizes / sizes.sum()

    result = {
        "scope": name,
        "records": len(subset),
        "projects": subset["projectID"].nunique(),
        "components": len(sizes),
        "minimum_component_size": int(sizes.min()),
        "maximum_component_size": int(sizes.max()),
        "median_component_size": float(np.median(sizes)),
        "largest_component_pct": float(
            100 * shares.max()
        ),
        "size_concentration_effective_components": float(
            1 / np.sum(shares ** 2)
        )
    }

    component_summary.append(result)

log(
    pd.DataFrame(component_summary)
    .round(4)
    .to_string(index=False)
)

log(
    "\nSize-based effective components describe concentration."
)

log(
    "They do not establish statistical independence "
    "or formal effective sample size."
)

# ============================================================
# 4. STATISTICAL ESTIMAND REGISTER
# ============================================================

log("\n4. STATISTICAL ESTIMAND REGISTER")
log("-" * 80)

ESTIMANDS = [
    {
        "id": "ST01",
        "rq": "RQ1",
        "comparison": (
            "Non-conformance versus child exact-set error"
        ),
        "estimand": "Adjusted marginal risk difference",
        "positive_effect_means": (
            "Higher classification error probability "
            "associated with non-conformance"
        ),
        "priority": "PRIMARY_CANDIDATE"
    },
    {
        "id": "ST02",
        "rq": "RQ1",
        "comparison": (
            "Non-singularity versus child exact-set error"
        ),
        "estimand": "Adjusted marginal risk difference",
        "positive_effect_means": (
            "Higher error probability associated "
            "with non-singularity"
        ),
        "priority": "SECONDARY"
    },
    {
        "id": "ST03",
        "rq": "RQ1",
        "comparison": (
            "Ambiguity cue versus child exact-set error"
        ),
        "estimand": "Adjusted marginal risk difference",
        "positive_effect_means": (
            "Higher error probability associated "
            "with ambiguity cues"
        ),
        "priority": "EXPLORATORY"
    },
    {
        "id": "ST04",
        "rq": "RQ2",
        "comparison": "E04 versus E03",
        "estimand": "Average precision difference",
        "positive_effect_means": (
            "Improved error detection using "
            "predicted non-conformance"
        ),
        "priority": "PRIMARY_CANDIDATE"
    },
    {
        "id": "ST05",
        "rq": "RQ2",
        "comparison": "E04 versus E03",
        "estimand": "AUROC difference",
        "positive_effect_means": "Improved discrimination",
        "priority": "SECONDARY"
    },
    {
        "id": "ST06",
        "rq": "RQ2",
        "comparison": "E04 versus E03",
        "estimand": "Brier score reduction",
        "positive_effect_means": (
            "Lower probabilistic prediction error"
        ),
        "priority": "SECONDARY"
    },
    {
        "id": "ST07",
        "rq": "RQ3",
        "comparison": "S05 versus S04",
        "estimand": (
            "Hierarchical risk reduction at 80% coverage"
        ),
        "positive_effect_means": (
            "Lower risk attributable to defect information "
            "under matched back-off opportunities"
        ),
        "priority": "PRIMARY_CANDIDATE"
    },
    {
        "id": "ST08",
        "rq": "RQ3",
        "comparison": "S03 versus S02",
        "estimand": (
            "Risk reduction at 80% coverage without back-off"
        ),
        "positive_effect_means": (
            "Improved abstention ranking"
        ),
        "priority": "SECONDARY"
    },
    {
        "id": "ST09",
        "rq": "RQ3",
        "comparison": "S05 versus S04",
        "estimand": "AURC reduction over shared feasible coverage",
        "positive_effect_means": "Lower selective risk",
        "priority": "SECONDARY"
    },
    {
        "id": "ST10",
        "rq": "RQ4",
        "comparison": "Joint versus independent learning",
        "estimand": "Child micro-F1 difference",
        "positive_effect_means": (
            "Improved classification under joint learning"
        ),
        "priority": "EXPLORATORY"
    }
]

for item in ESTIMANDS:

    log(
        f"{item['id']} | "
        f"{item['rq']} | "
        f"{item['estimand']} | "
        f"{item['priority']}"
    )

# ============================================================
# 5. ASSOCIATION ANALYSIS POLICY
# ============================================================

log("\n5. DEFECT-ERROR ASSOCIATION ANALYSIS")
log("-" * 80)

ASSOCIATION_MODELS = [
    {
        "model_id": "A01",
        "description": "Unadjusted association",
        "covariates": [
            "gold_non_conformance"
        ]
    },
    {
        "model_id": "A02",
        "description": "Primary adjusted association",
        "covariates": [
            "gold_non_conformance",
            "log1p_word_count",
            "gold_child_cardinality",
            "gold_child_mean_training_prevalence",
            "gold_child_contains_training_absent_label",
            "outer_fold_indicators"
        ]
    },
    {
        "model_id": "A03",
        "description": "Additional linguistic adjustment",
        "covariates": [
            "gold_non_conformance",
            "log1p_word_count",
            "gold_child_cardinality",
            "gold_child_mean_training_prevalence",
            "gold_child_contains_training_absent_label",
            "contains_mandatory_modal",
            "contains_and",
            "contains_weak_modal",
            "outer_fold_indicators"
        ]
    }
]

ASSOCIATION_POLICY = {
    "outcome": "child_exact_set_error",

    "primary_exposure": "gold_non_conformance",

    "secondary_exposure": "gold_non_singularity",

    "exploratory_exposure": "gold_ambiguity_cue_present",

    "primary_adjustment_model": "A02",

    "model_family": "Logistic regression",

    "primary_effect_size": (
        "Standardized marginal risk difference"
    ),

    "secondary_effect_sizes": [
        "Unadjusted risk difference",
        "Odds ratio",
        "Risk ratio"
    ],

    "standardization_population": (
        "Pooled held-out evaluation requirements"
    ),

    "cluster_resampling_unit": "leakage_group",

    "training_prevalence_source": (
        "Corresponding outer development partition only"
    ),

    "gold_covariates_allowed_for_diagnostic_analysis": True,

    "gold_covariates_allowed_for_operational_prediction": False,

    "linguistic_adjustment_interpretation": (
        "Sensitivity analysis because some linguistic "
        "features may form part of the annotation definition"
    ),

    "separation_policy": (
        "Report nonconvergence or separation; "
        "do not silently replace the primary model"
    ),

    "penalized_regression_sensitivity": (
        "Permitted only as a separately reported analysis"
    ),

    "sparse_error_support_policy": (
        "Report descriptive associations if adjusted "
        "estimation is not adequately supported"
    ),

    "causal_interpretation_allowed": False,

    "association_estimator_implementation": "PENDING"
}

for item in ASSOCIATION_MODELS:

    log(f"\n{item['model_id']} | {item['description']}")

    for feature in item["covariates"]:

        log(f"  {feature}")

log(
    "\nGold classification and defect annotations may be "
    "used for RQ1 diagnostic association analysis."
)

log(
    "They remain prohibited as operational "
    "error-estimator inputs."
)

# ============================================================
# 6. BOOTSTRAP INFERENCE POLICY
# ============================================================

log("\n6. BOOTSTRAP INFERENCE POLICY")
log("-" * 80)

BOOTSTRAP_POLICY = {
    "method": "Paired fold-stratified cluster bootstrap",

    "resampling_unit": "leakage_group",

    "stratification_variable": "outer_fold",

    "replicates": BOOTSTRAP_REPLICATES,

    "seed": BOOTSTRAP_SEED,

    "confidence_level": CONFIDENCE_LEVEL,

    "interval_method": "Percentile",

    "minimum_valid_replicate_fraction": (
        MINIMUM_VALID_BOOTSTRAP_FRACTION
    ),

    "resample_components_with_replacement": True,

    "retain_all_records_within_sampled_component": True,

    "same_resample_for_both_methods": True,

    "recompute_nonlinear_metrics_per_replicate": True,

    "undefined_replicates": (
        "Record and exclude undefined statistics; "
        "report their frequency"
    ),

    "primary_weighting": "Requirement weighted",

    "secondary_weighting": "Equal leakage-component weight",

    "models_refitted_per_bootstrap": False,

    "association_regression_refitted_per_bootstrap": True,

    "interpretation": (
        "Conditional uncertainty for held-out predictions "
        "under the observed fold-specific fitted models"
    ),

    "limitations": (
        "Shared cross-validation training data creates "
        "dependence across fitted models; prediction-only "
        "bootstrap intervals do not capture complete "
        "retraining or model-selection variability"
    ),

    "formal_population_coverage_guaranteed": False
}

log(f"Replicates: {BOOTSTRAP_REPLICATES}")
log(f"Confidence level: {CONFIDENCE_LEVEL:.0%}")
log(f"Seed: {BOOTSTRAP_SEED}")
log("Resampling unit: Leakage component")
log("Stratification: Outer fold")
log("Paired resampling: REQUIRED")

# ============================================================
# 7. CREATE REUSABLE STATISTICAL MODULE
# ============================================================

log("\n7. CREATE REUSABLE STATISTICAL MODULE")
log("-" * 80)

module_path = (
    SCRIPT_DIR /
    "dshc_statistical_inference.py"
)

module_code = r'''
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
'''

module_path.write_text(
    module_code.strip() + "\n",
    encoding="utf-8"
)

SAVED.append(module_path)

spec = importlib.util.spec_from_file_location(
    "dshc_statistical_inference",
    module_path
)

statistics = importlib.util.module_from_spec(spec)

spec.loader.exec_module(statistics)

log(f"Created module: {module_path.name}")

# ============================================================
# 8. SYNTHETIC STATISTICAL VALIDATION
# ============================================================

log("\n8. SYNTHETIC STATISTICAL VALIDATION")
log("-" * 80)

# Synthetic values only.
# These do not represent trained model predictions.

y = np.array([
    0, 1, 0, 1,
    0, 1, 0, 1,
    0, 1, 0, 1
])

groups = np.repeat(
    ["A", "B", "C", "D", "E", "F"],
    2
)

strata = np.repeat(
    [1, 2, 3],
    4
)

baseline = np.full(
    len(y),
    0.5
)

perfect = y.astype(float)

check(
    "Perfect average precision",
    np.isclose(
        statistics.safe_ap(y, perfect),
        1.0
    )
)

check(
    "Constant score average precision",
    np.isclose(
        statistics.safe_ap(y, baseline),
        0.5
    )
)

check(
    "Perfect AUROC",
    np.isclose(
        statistics.safe_auroc(y, perfect),
        1.0
    )
)

check(
    "Perfect Brier score",
    np.isclose(
        statistics.brier_score(y, perfect),
        0.0
    )
)

check(
    "Single-class AP is undefined",
    np.isnan(
        statistics.safe_ap(
            [0, 0],
            [0.1, 0.2]
        )
    )
)

# ------------------------------------------------------------
# Paired AP comparison
# ------------------------------------------------------------

result, samples = (
    statistics.paired_binary_metric_difference(
        y,
        baseline,
        perfect,
        groups,
        strata,
        metric="average_precision",
        n_bootstrap=300
    )
)

check(
    "Paired AP improvement",
    np.isclose(
        result["point_estimate"],
        0.5
    )
)

check(
    "Paired AP bootstrap interval",
    np.isclose(result["ci_lower"], 0.5)
    and np.isclose(result["ci_upper"], 0.5)
)

check(
    "All synthetic bootstrap replicates valid",
    result["valid_replicates"] == 300
)

# ------------------------------------------------------------
# Identical predictions
# ------------------------------------------------------------

identical, _ = (
    statistics.paired_binary_metric_difference(
        y,
        perfect,
        perfect,
        groups,
        strata,
        n_bootstrap=300
    )
)

check(
    "Identical methods have zero effect",
    np.isclose(
        identical["point_estimate"],
        0.0
    )
)

check(
    "Identical methods have zero-width interval",
    np.isclose(identical["ci_lower"], 0)
    and np.isclose(identical["ci_upper"], 0)
)

# ------------------------------------------------------------
# Direction of Brier improvement
# ------------------------------------------------------------

brier, _ = (
    statistics.paired_binary_metric_difference(
        y,
        baseline,
        perfect,
        groups,
        strata,
        metric="brier",
        n_bootstrap=300
    )
)

check(
    "Positive Brier reduction means improvement",
    np.isclose(
        brier["point_estimate"],
        0.25
    )
)

# ------------------------------------------------------------
# Bootstrap reproducibility and grouping
# ------------------------------------------------------------

indices_a = list(
    statistics.cluster_bootstrap_indices(
        groups,
        strata,
        n_bootstrap=20,
        seed=2026
    )
)

indices_b = list(
    statistics.cluster_bootstrap_indices(
        groups,
        strata,
        n_bootstrap=20,
        seed=2026
    )
)

check(
    "Bootstrap seed reproducibility",
    all(
        np.array_equal(a, b)
        for a, b in zip(indices_a, indices_b)
    )
)

complete_components = True

for indices in indices_a:

    counts = np.bincount(
        indices,
        minlength=len(groups)
    )

    for group in np.unique(groups):

        group_counts = counts[groups == group]

        if len(np.unique(group_counts)) != 1:

            complete_components = False

check(
    "Complete component resampling",
    complete_components
)

check(
    "Outer fold stratification preserved",
    all(
        all(
            np.sum(strata[indices] == fold) == 4
            for fold in [1, 2, 3]
        )
        for indices in indices_a
    )
)

cross_stratum_rejected = False

try:

    list(
        statistics.cluster_bootstrap_indices(
            ["A", "A", "B", "B"],
            [1, 2, 1, 2],
            n_bootstrap=1
        )
    )

except ValueError:

    cross_stratum_rejected = True

check(
    "Cross-stratum leakage component rejected",
    cross_stratum_rejected
)

# ------------------------------------------------------------
# Unequal component weighting
# ------------------------------------------------------------

weighted_mean = statistics.equal_component_mean(
    [0, 0, 0, 1],
    ["A", "A", "A", "B"]
)

check(
    "Equal component weighting",
    np.isclose(weighted_mean, 0.5)
)

check(
    "Unadjusted risk difference",
    np.isclose(
        statistics.marginal_risk_difference(
            [0, 0, 1, 1],
            [0, 1, 1, 1]
        ),
        0.5
    )
)

# ------------------------------------------------------------
# Holm adjustment
# ------------------------------------------------------------

adjusted = statistics.holm_adjust(
    [0.01, 0.04, 0.03]
)

check(
    "Holm multiple-comparison adjustment",
    np.allclose(
        adjusted,
        [0.03, 0.06, 0.06]
    )
)

# ------------------------------------------------------------
# Matched coverage evaluation
# ------------------------------------------------------------

budget_result = statistics.fixed_budget_risk(
    losses=[0.0, 0.5, 0.0, 1.0],
    scores=[0.1, 0.4, 0.2, 0.9],
    eligible=[1, 1, 1, 1],
    ids=["1", "2", "3", "4"],
    coverage=0.75
)

check(
    "Fixed-budget coverage",
    np.isclose(
        budget_result["actual_coverage"],
        0.75
    )
)

check(
    "Fixed-budget hierarchical risk",
    np.isclose(
        budget_result["risk"],
        0.5 / 3
    )
)

infeasible = statistics.fixed_budget_risk(
    losses=[0.0, 0.5, 0.0, 1.0],
    scores=[0.1, 0.4, 0.2, 0.9],
    eligible=[1, 0, 1, 0],
    ids=["1", "2", "3", "4"],
    coverage=0.75
)

check(
    "Infeasible coverage detected",
    not infeasible["feasible"]
    and np.isnan(infeasible["risk"])
)

risk_result, _ = (
    statistics.paired_fixed_budget_risk_difference(
        baseline_losses=np.full(12, 0.5),
        proposed_losses=np.full(12, 0.25),
        baseline_scores=baseline,
        proposed_scores=perfect,
        baseline_eligible=np.ones(12),
        proposed_eligible=np.ones(12),
        ids=[str(i) for i in range(12)],
        groups=groups,
        strata=strata,
        coverage=0.75,
        n_bootstrap=300
    )
)

check(
    "Positive selective risk reduction",
    np.isclose(
        risk_result["point_estimate"],
        0.25
    )
)

check(
    "Paired selective bootstrap interval",
    np.isclose(risk_result["ci_lower"], 0.25)
    and np.isclose(risk_result["ci_upper"], 0.25)
)

# ------------------------------------------------------------
# Hierarchical F1 implementation
# ------------------------------------------------------------

gp = targets[
    taxonomy["parent_target_columns"]
].to_numpy(dtype=int)

gc = targets[
    taxonomy["child_target_columns"]
].to_numpy(dtype=int)

incidence = np.asarray(
    taxonomy["incidence_matrix"],
    dtype=int
)

check(
    "Perfect hierarchical micro-F1",
    np.isclose(
        statistics.hierarchical_micro_f1(
            gp, gc, gp, gc, incidence
        ),
        1.0
    )
)

check(
    "Empty hierarchical prediction micro-F1",
    np.isclose(
        statistics.hierarchical_micro_f1(
            gp,
            gc,
            np.zeros_like(gp),
            np.zeros_like(gc),
            incidence
        ),
        0.0
    )
)

check(
    "Hierarchical ancestor closure",
    np.isclose(
        statistics.hierarchical_micro_f1(
            gp,
            gc,
            np.zeros_like(gp),
            gc,
            incidence
        ),
        1.0
    )
)

log(
    f"\nStatistical validation tests: "
    f"{len(TESTS)}/{len(TESTS)} PASS"
)

# ============================================================
# 9. EMPIRICAL RESAMPLING DESIGN VALIDATION
# ============================================================

log("\n9. EMPIRICAL RESAMPLING DESIGN VALIDATION")
log("-" * 80)

actual_groups = test[
    "leakage_group"
].to_numpy()

actual_strata = test[
    "outer_fold"
].to_numpy()

# Validate actual grouping structure without
# generating artificial prediction outcomes.

resample_profiles = []

for replicate, indices in enumerate(
    statistics.cluster_bootstrap_indices(
        actual_groups,
        actual_strata,
        n_bootstrap=200,
        seed=BOOTSTRAP_SEED
    ),
    start=1
):

    sampled = test.iloc[indices]

    counts = np.bincount(
        indices,
        minlength=len(test)
    )

    for group in np.unique(actual_groups):

        assert len(
            np.unique(
                counts[actual_groups == group]
            )
        ) == 1

    resample_profiles.append({
        "replicate": replicate,
        "sampled_records": len(sampled),
        "unique_requirements": sampled[
            "requirementID"
        ].nunique(),
        "unique_components": sampled[
            "leakage_group"
        ].nunique(),
        "represented_outer_folds": sampled[
            "outer_fold"
        ].nunique()
    })

resample_df = pd.DataFrame(
    resample_profiles
)

assert resample_df[
    "represented_outer_folds"
].eq(3).all()

log(
    resample_df[
        [
            "sampled_records",
            "unique_requirements",
            "unique_components"
        ]
    ].describe().round(3).to_string()
)

log("Actual leakage-component resampling: PASS")

log(
    "Bootstrap record counts vary because "
    "components have unequal sizes."
)

# ============================================================
# 10. DEFECT EXPOSURE SUPPORT
# ============================================================

log("\n10. DEFECT EXPOSURE SUPPORT")
log("-" * 80)

aligned = test.merge(
    defects,
    on=["requirementID", "projectID"],
    validate="one_to_one"
)

assert len(aligned) == 1726

DEFECT_COLUMNS = [
    "non_conformance",
    "non_singularity",
    "ambiguity_cue_present"
]

exposure_support = []

for scope, subset in {
    "pooled": aligned,
    **{
        f"fold_{fold}": aligned.loc[
            aligned["outer_fold"].eq(fold)
        ]
        for fold in [1, 2, 3]
    }
}.items():

    for defect in DEFECT_COLUMNS:

        positive = subset[defect].eq("1")
        negative = subset[defect].eq("0")

        mixed_components = (
            subset.groupby("leakage_group")[defect]
            .nunique().gt(1).sum()
        )

        exposure_support.append({
            "scope": scope,
            "defect": defect,
            "records": len(subset),
            "positive_records": int(positive.sum()),
            "negative_records": int(negative.sum()),
            "positive_components": subset.loc[
                positive, "leakage_group"
            ].nunique(),
            "negative_components": subset.loc[
                negative, "leakage_group"
            ].nunique(),
            "mixed_components": int(mixed_components)
        })

exposure_df = pd.DataFrame(
    exposure_support
)

log(exposure_df.to_string(index=False))

log(
    "\nActual error-event support remains unknown "
    "until classifier predictions are available."
)

# ============================================================
# 11. MULTIPLE-COMPARISON POLICY
# ============================================================

log("\n11. MULTIPLE-COMPARISON POLICY")
log("-" * 80)

MULTIPLICITY_POLICY = {
    "nominal_alpha": ALPHA,

    "primary_candidate_estimands": [
        "ST01",
        "ST04",
        "ST07"
    ],

    "primary_family_size": 3,

    "ordinary_confidence_level": 0.95,

    "simultaneous_interval_method": (
        "Bonferroni-adjusted marginal bootstrap intervals"
    ),

    "adjusted_confidence_level": (
        1 - ALPHA / 3
    ),

    "holm_adjustment_available": True,

    "holm_usage": (
        "Apply only to valid prespecified "
        "inferential p-values"
    ),

    "bootstrap_tail_fraction_used_as_p_value": False,

    "exploratory_comparison_policy": (
        "Clearly label exploratory effects and intervals; "
        "do not promote favorable secondary results "
        "to primary findings"
    ),

    "unavailable_primary_estimand_policy": (
        "Keep the original planned family size; "
        "report the unavailable estimand explicitly"
    ),

    "formal_hypothesis_tests_finalized": False
}

log("Primary candidate comparisons: 3")

log(
    "Proposed adjusted interval confidence: "
    f"{MULTIPLICITY_POLICY['adjusted_confidence_level']:.4%}"
)

log("Holm implementation: AVAILABLE")

log(
    "No p-values or significance claims generated."
)

# ============================================================
# 12. SELECTIVE PREDICTION STATISTICAL POLICY
# ============================================================

log("\n12. SELECTIVE PREDICTION STATISTICAL POLICY")
log("-" * 80)

SELECTIVE_INFERENCE = {
    "primary_comparison": ["S04", "S05"],

    "primary_coverage_candidate": 0.80,

    "secondary_coverage_targets": [
        0.60, 0.70, 0.90, 1.00
    ],

    "primary_effect": (
        "S04 hierarchical risk minus S05 hierarchical risk"
    ),

    "coverage_matching_scope": "Within each outer fold",

    "coverage_rounding": "Ceiling of requested retained count",

    "fold_aggregation": (
        "Weight fold risk by retained record count"
    ),

    "bootstrap_policy": (
        "Recompute matched-budget ranking within "
        "each resampled outer fold"
    ),

    "eligible_predictions": (
        "Nonempty automated predictions permitted "
        "by the frozen decision policy"
    ),

    "infeasible_coverage_policy": (
        "Report unavailable result; do not count "
        "empty automated predictions as valid coverage"
    ),

    "specificity_reported": True,

    "correct_child_recall_reported": True,

    "review_rate_reported": True,

    "overall_decision_cost_reported": True,

    "aurc_comparison_policy": (
        "Use a common feasible coverage range and "
        "prespecified aggregation; report the range"
    ),

    "calibration_threshold_evaluation": (
        "Freeze thresholds using reserved calibration; "
        "evaluate achieved coverage on test separately"
    ),

    "backoff_action_specific_risk": (
        "Must be separately defined; exact-set error "
        "probability is not an estimate of back-off loss"
    ),

    "formal_risk_guarantee": False
}

log("Primary coverage candidate: 80%")
log("Primary comparison: S04 vs S05")
log("Coverage matching: Within outer folds")
log("Infeasible coverage: Report explicitly")
log("Action-specific risk policy: PENDING")

# ============================================================
# 13. CALIBRATION EVALUATION POLICY
# ============================================================

log("\n13. CALIBRATION EVALUATION POLICY")
log("-" * 80)

CALIBRATION_POLICY = {
    "calibration_population": (
        "Reserved calibration groups from Script 05"
    ),

    "base_model_fitting_allowed": False,

    "underlying_error_estimator_fitting_allowed": False,

    "candidate_probability_calibration": [
        "Uncalibrated reference",
        "Prespecified sigmoid recalibration"
    ],

    "calibration_metrics": [
        "Brier score",
        "Binary log loss",
        "Reliability diagram",
        "Calibration intercept",
        "Calibration slope"
    ],

    "reliability_diagram_bins": 5,

    "binning_policy": (
        "Fixed equal-width probability bins; "
        "report bin support and empty bins"
    ),

    "small_calibration_population_policy": (
        "Prefer low-complexity calibration mappings"
    ),

    "single_class_calibration_policy": (
        "Report infeasible recalibration and retain "
        "the prespecified uncalibrated reference"
    ),

    "threshold_selection_data": "Reserved calibration only",

    "threshold_selection_and_recalibration": (
        "Using the same calibration data may overfit "
        "threshold selection; calibration performance "
        "must not be presented as independent evidence"
    ),

    "risk_targets": [
        0.05, 0.10, 0.15, 0.20
    ],

    "risk_targets_are_guarantees": False,

    "calibration_mapping_finalized": False,

    "formal_risk_control_established": False
}

log("Reserved calibration only: REQUIRED")
log("Reliability diagram bins: 5")
log("Probability calibration: PROVISIONAL")
log("Formal risk control: NOT ESTABLISHED")

# ============================================================
# 14. SENSITIVITY ANALYSIS REGISTER
# ============================================================

log("\n14. SENSITIVITY ANALYSIS REGISTER")
log("-" * 80)

SENSITIVITY_ANALYSES = [
    {
        "id": "SA01",
        "analysis": "Unchanged historical requirement text",
        "purpose": "Text-version sensitivity",
        "partition_policy": "Inherit existing partitions"
    },
    {
        "id": "SA02",
        "analysis": "Original consensus-preserved annotations",
        "purpose": "Annotation-version sensitivity",
        "partition_policy": "Inherit existing partitions"
    },
    {
        "id": "SA03",
        "analysis": "Exclude detected duplicate records",
        "purpose": "Duplicate weighting sensitivity",
        "partition_policy": "Inherit existing partitions"
    },
    {
        "id": "SA04",
        "analysis": "Exclude task-specific conflicts",
        "purpose": "Annotation conflict sensitivity",
        "partition_policy": "Inherit existing partitions"
    },
    {
        "id": "SA05",
        "analysis": "Pilot-inclusive population",
        "purpose": "Pilot annotation sensitivity",
        "partition_policy": "Inherit existing partitions"
    },
    {
        "id": "SA06",
        "analysis": "Equal component weighting",
        "purpose": "Large-component influence",
        "partition_policy": "Unchanged"
    },
    {
        "id": "SA07",
        "analysis": "Leave-one-component-out evaluation",
        "purpose": "Influential component diagnostics",
        "partition_policy": "Evaluation-only omission"
    },
    {
        "id": "SA08",
        "analysis": "Training-supported label performance",
        "purpose": "Rare and unseen category diagnostics",
        "partition_policy": "Unchanged"
    },
    {
        "id": "SA09",
        "analysis": "Alternative defect training population",
        "purpose": "Auxiliary training data sensitivity",
        "partition_policy": "Shared group boundaries"
    },
    {
        "id": "SA10",
        "analysis": "Back-off and review cost sensitivity",
        "purpose": "Evaluation preference robustness",
        "partition_policy": "Unchanged"
    },
    {
        "id": "SA11",
        "analysis": "Additional model seeds",
        "purpose": "Training stochasticity",
        "partition_policy": "Identical partitions"
    },
    {
        "id": "SA12",
        "analysis": "Alternative defect variables",
        "purpose": "Defect-specific contribution",
        "partition_policy": "Identical partitions"
    }
]

for item in SENSITIVITY_ANALYSES:

    log(
        f"{item['id']} | "
        f"{item['analysis']}"
    )

log(
    "\nSensitivity analyses must distinguish "
    "evaluation-only filtering from complete retraining."
)

# ============================================================
# 15. INFERENCE LIMITATION REGISTER
# ============================================================

log("\n15. INFERENCE LIMITATION REGISTER")
log("-" * 80)

LIMITATIONS = [
    {
        "id": "SL01",
        "limitation": "Cross-validation training dependence",
        "restriction": (
            "Bootstrap intervals are conditional "
            "on observed held-out predictions"
        )
    },
    {
        "id": "SL02",
        "limitation": "Unequal leakage-component sizes",
        "restriction": (
            "Report record-weighted and component-weighted "
            "results separately"
        )
    },
    {
        "id": "SL03",
        "limitation": "Only three outer folds",
        "restriction": (
            "Do not treat folds as three independent "
            "replications for a conventional t-test"
        )
    },
    {
        "id": "SL04",
        "limitation": "Unknown classification error prevalence",
        "restriction": (
            "Assess regression and error-estimator "
            "feasibility after OOF prediction generation"
        )
    },
    {
        "id": "SL05",
        "limitation": "Rare fine-grained categories",
        "restriction": (
            "Report label support and uncertainty; "
            "do not claim reliable rare-label improvement "
            "from small counts"
        )
    },
    {
        "id": "SL06",
        "limitation": "Full-dataset exploratory analysis",
        "restriction": (
            "Treat protocol as prospectively fixed "
            "after dataset exploration rather than "
            "independently preregistered confirmation"
        )
    },
    {
        "id": "SL07",
        "limitation": "Annotation-version discrepancies",
        "restriction": (
            "Preserve released labels and report "
            "annotation sensitivity"
        )
    },
    {
        "id": "SL08",
        "limitation": "Limited calibration components",
        "restriction": (
            "Report empirical risk rather than "
            "distribution-free guarantees"
        )
    },
    {
        "id": "SL09",
        "limitation": "No external dataset evaluation",
        "restriction": (
            "Restrict claims to unseen projects "
            "within the investigated corpus"
        )
    }
]

for item in LIMITATIONS:

    log(
        f"{item['id']} | "
        f"{item['limitation']}"
    )

# ============================================================
# 16. SAVE STATISTICAL ARTIFACTS
# ============================================================

log("\n16. SAVE STATISTICAL ARTIFACTS")
log("-" * 80)

tables = {
    "09_test_component_profiles.csv":
        component_df,

    "09_statistical_population_summary.csv":
        component_summary,

    "09_statistical_estimand_register.csv":
        ESTIMANDS,

    "09_association_model_register.csv":
        ASSOCIATION_MODELS,

    "09_statistical_validation_tests.csv":
        TESTS,

    "09_bootstrap_design_profiles.csv":
        resample_df,

    "09_defect_exposure_support.csv":
        exposure_df,

    "09_sensitivity_analysis_register.csv":
        SENSITIVITY_ANALYSES,

    "09_statistical_limitation_register.csv":
        LIMITATIONS
}

for filename, records in tables.items():

    save_csv(
        TABLE_DIR / filename,
        records
    )

policies = {
    "09_bootstrap_inference_policy.json":
        BOOTSTRAP_POLICY,

    "09_association_analysis_policy.json":
        ASSOCIATION_POLICY,

    "09_multiple_comparison_policy.json":
        MULTIPLICITY_POLICY,

    "09_selective_inference_policy.json":
        SELECTIVE_INFERENCE,

    "09_calibration_evaluation_policy.json":
        CALIBRATION_POLICY
}

for filename, data in policies.items():

    save_json(
        VALIDATED_DIR / filename,
        data
    )

# ============================================================
# 17. EXPERIMENTAL PROTOCOL DOCUMENT
# ============================================================

protocol_path = (
    PROTOCOL_DIR /
    "09_statistical_evaluation_protocol.md"
)

protocol_text = """# DSHC Research
## Statistical Evaluation and Inference Protocol

Status: Provisional

### Evaluation population

The candidate population contains 1,726 requirements,
82 projects and 75 represented leakage components.

Each requirement receives exactly one held-out
outer test prediction across three outer folds.

### RQ1: Defect-error association

Investigate associations between released specification
defect labels and held-out child exact-set errors.

Report unadjusted associations and adjusted marginal
risk differences using logistic regression.

Control for text length, gold label multiplicity,
training-only label prevalence, training-absent labels
and outer fold differences.

Gold annotations are diagnostic covariates only.
The analysis does not establish causal effects.

### RQ2: Incremental defect information

The primary comparison is E04 versus E03.

Report the paired average precision difference,
AUROC difference and Brier score reduction.

Both estimators must use identical held-out requirements
and classification error outcomes.

### RQ3: Selective hierarchical prediction

The primary candidate comparison is S05 versus S04
at 80% matched coverage.

Apply the coverage constraint inside each outer fold.
Aggregate risk using retained record counts.

Report hierarchical risk, specificity, correct child
recall, coverage and review cost together.

Calibration-threshold experiments remain separate from
fixed-budget ranking experiments.

### RQ4: Joint learning

Joint learning comparisons remain exploratory
until independent-learning feasibility is established.

### Statistical uncertainty

Use paired, fold-stratified leakage-component bootstrap
resampling with 10,000 proposed replicates.

Recompute nonlinear metrics for each resample.

Report point estimates, confidence intervals,
valid replicate counts and undefined replicate counts.

Prediction-only bootstrap intervals are conditional on
the observed fitted models and cannot fully capture
cross-validation training dependence.

### Multiple comparisons

The three primary candidate estimands are ST01,
ST04 and ST07.

Report ordinary 95% intervals and proposed
Bonferroni-adjusted marginal intervals.

Holm adjustment is available for valid prespecified
p-values. Bootstrap tail fractions are not
automatically treated as hypothesis-test p-values.

### Sensitivity analysis

Evaluate annotation versions, duplicate conflicts,
component weighting, rare-label support, auxiliary
defect training, model seeds and evaluation costs.

Distinguish evaluation-only filtering from retraining.

### Limitations

Formal statistical power is not established.
Formal risk-control guarantees are not established.
External generalization is not established.

This protocol follows complete-corpus dataset exploration
and must not be described as independent preregistration.

No empirical statistical results have been generated.
"""

protocol_path.write_text(
    protocol_text,
    encoding="utf-8"
)

SAVED.append(protocol_path)

assert sha256(SOURCE) == source_hash

log("Source dataset preservation: PASS")

# ============================================================
# 18. STATISTICAL PROTOCOL MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",
    "phase": 3,
    "script": "09",

    "created_at": datetime.now().isoformat(),

    "source_dataset_sha256": source_hash,

    "primary_records": len(test),

    "primary_projects": int(
        test["projectID"].nunique()
    ),

    "primary_leakage_components": int(
        test["leakage_group"].nunique()
    ),

    "outer_folds": 3,

    "statistical_estimands": len(ESTIMANDS),

    "association_model_candidates": len(
        ASSOCIATION_MODELS
    ),

    "bootstrap_replicates": BOOTSTRAP_REPLICATES,

    "bootstrap_seed": BOOTSTRAP_SEED,

    "confidence_level": CONFIDENCE_LEVEL,

    "validation_tests": len(TESTS),

    "all_statistical_tests_passed": all(
        item["status"] == "PASS"
        for item in TESTS
    ),

    "empirical_grouping_resampling_validated": True,

    "hierarchical_micro_f1_implemented": True,

    "paired_bootstrap_implemented": True,

    "fixed_budget_risk_comparison_implemented": True,

    "holm_adjustment_implemented": True,

    "adjusted_association_estimator_implemented": False,

    "statistical_protocol_constructed": True,

    "statistical_protocol_finalized": False,

    "bootstrap_policy": BOOTSTRAP_POLICY,

    "association_policy": ASSOCIATION_POLICY,

    "multiplicity_policy": MULTIPLICITY_POLICY,

    "selective_inference_policy": SELECTIVE_INFERENCE,

    "calibration_policy": CALIBRATION_POLICY,

    "sensitivity_analyses": len(
        SENSITIVITY_ANALYSES
    ),

    "empirical_classification_errors_available": False,

    "empirical_effect_sizes_estimated": False,

    "statistical_significance_established": False,

    "formal_statistical_power_established": False,

    "formal_risk_guarantee_established": False,

    "binary_polarities_approved": evaluation[
        "binary_polarities_approved"
    ],

    "experimental_hypotheses_finalized": False,

    "selective_action_algorithm_finalized": False,

    "experimental_protocol_finalized": False,

    "dataset_frozen": False,

    "modeling_approved": False,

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
    "09_statistical_evaluation_protocol_manifest.json"
)

save_json(
    manifest_path,
    manifest
)

# ============================================================
# 19. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("09 | FINAL STATISTICAL PROTOCOL SUMMARY")
log("=" * 80)

log(f"Primary requirements          : {len(test)}")

log(
    "Primary projects              : "
    f"{test['projectID'].nunique()}"
)

log(
    "Primary leakage components    : "
    f"{test['leakage_group'].nunique()}"
)

log(f"Statistical estimands         : {len(ESTIMANDS)}")

log(
    "Association model candidates  : "
    f"{len(ASSOCIATION_MODELS)}"
)

log(f"Bootstrap replicates proposed : {BOOTSTRAP_REPLICATES}")

log(
    "Sensitivity analyses          : "
    f"{len(SENSITIVITY_ANALYSES)}"
)

log(f"Statistical validation tests  : {len(TESTS)}")

log("\nPRIMARY STATISTICAL COMPARISONS")

log("RQ1: Adjusted defect-error risk difference")
log("RQ2: E04 minus E03 average precision")
log("RQ3: S04 minus S05 risk at 80% coverage")

log("\nRESEARCH STATUS")

log("Statistical protocol construction : COMPLETED")
log("Paired bootstrap implementation   : COMPLETED")
log("Bootstrap grouping validation     : PASS")
log("Hierarchical micro-F1 validation  : PASS")
log("Matched-budget risk validation    : PASS")
log("Multiple-comparison adjustment    : IMPLEMENTED")
log("Association regression fitting    : PENDING")
log("Experimental hypotheses           : PENDING")
log("Selective action algorithm        : PENDING")
log("Calibration policy approval       : PENDING")
log("Binary polarity approval          : PENDING")
log("Formal statistical power          : NOT ESTABLISHED")
log("Formal risk guarantees            : NOT ESTABLISHED")
log("Statistical significance          : NOT TESTED")
log("Dataset freeze                    : PENDING")
log("Modeling approval                 : PENDING")
log("Model training                    : NO")
log("Empirical predictions evaluated   : NO")
log("Records removed                   : 0")
log("Labels modified                   : 0")

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED:

    log(str(path.relative_to(ROOT)))

report_path = (
    REPORT_DIR /
    "09_statistical_evaluation_protocol_report.txt"
)

log(str(report_path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("09 | STATISTICAL EVALUATION PROTOCOL COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
