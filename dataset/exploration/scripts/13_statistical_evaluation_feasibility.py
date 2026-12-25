from pathlib import Path
from datetime import datetime
import hashlib
import json
import math

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.stats import norm

# ============================================================
# 13 | STATISTICAL SUPPORT AND EVALUATION FEASIBILITY
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
OUTPUT = ROOT / "dataset/exploration/outputs"

DATASET = OUTPUT / "validated/Promise++_utf8_candidate.csv"
MANIFEST = OUTPUT / "validated/01C_dataset_provenance_manifest.json"

TABLE_DIR = OUTPUT / "tables"
REPORT_DIR = OUTPUT / "reports"
FIGURE_DIR = OUTPUT / "figures"

for directory in [TABLE_DIR, REPORT_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

ASSIGNMENTS = TABLE_DIR / "12_candidate_partition_assignments.csv"
LABEL_SUPPORT = TABLE_DIR / "12_partition_label_support.csv"
DEFECT_SUPPORT = TABLE_DIR / "12_partition_defect_support.csv"
PARTITION_SUPPORT = TABLE_DIR / "12_partition_population_support.csv"
REFERENCE_GROUPS = TABLE_DIR / "12_reference_leakage_groups.csv"

TARGET_POPULATION = "product_quality_nonpilot"

# Hypothetical sensitivity parameters.
# These are not estimated model properties.

ICC_VALUES = [0.00, 0.01, 0.05, 0.10, 0.20]

ERROR_RATES = [0.10, 0.20, 0.30, 0.40]

DISCORDANCE_RATES = [0.10, 0.20, 0.30, 0.40]

RISK_TARGETS = [0.05, 0.10, 0.15, 0.20]

REVIEW_BUDGETS = [0.10, 0.20, 0.30, 0.40]

ALPHA = 0.05
TARGET_POWER = 0.80

REPORT = []
SAVED = []

EFFECTIVE_SIZE_RESULTS = []
PRECISION_RESULTS = []
POWER_RESULTS = []
EVENT_RESULTS = []
CALIBRATION_RESULTS = []
LABEL_RESULTS = []
DEFECT_RESULTS = []
REVIEW_RESULTS = []
REFERENCE_RESULTS = []


def log(message=""):
    print(message)
    REPORT.append(str(message))


def read_csv(path):

    return pd.read_csv(
        path,
        dtype=str,
        encoding="utf-8",
        keep_default_na=False,
        na_filter=False
    )


def save_table(filename, data):

    path = TABLE_DIR / filename

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    data.to_csv(path, index=False, encoding="utf-8")

    SAVED.append(path)


def save_figure(fig, filename):

    path = FIGURE_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    SAVED.append(path)


def effective_sample_size(cluster_sizes, icc):

    sizes = np.asarray(cluster_sizes, dtype=float)

    n = sizes.sum()

    if n == 0:
        return np.nan, np.nan

    # Unequal-cluster-size design effect.
    # Assumes common within-cluster correlation.

    weighted_cluster_size = (
        np.sum(sizes ** 2) / n
    )

    design_effect = (
        1 + icc * (weighted_cluster_size - 1)
    )

    effective_n = n / design_effect

    return effective_n, design_effect


def wilson_interval(p, n, alpha=0.05):

    if n <= 0 or not np.isfinite(n):
        return np.nan, np.nan

    z = norm.ppf(1 - alpha / 2)

    denominator = 1 + z ** 2 / n

    center = (
        p + z ** 2 / (2 * n)
    ) / denominator

    half_width = (
        z
        * np.sqrt(
            p * (1 - p) / n
            + z ** 2 / (4 * n ** 2)
        )
        / denominator
    )

    return (
        max(0, center - half_width),
        min(1, center + half_width)
    )


def zero_event_upper_bound(n, alpha=0.05):

    if n <= 0:
        return np.nan

    return 1 - alpha ** (1 / n)


def approximate_paired_mde(n, discordance):

    if n <= 0:
        return np.nan

    z_alpha = norm.ppf(1 - ALPHA / 2)
    z_power = norm.ppf(TARGET_POWER)

    # Local-alternative normal approximation for
    # paired binary differences.
    #
    # Not a formal clustered power calculation.

    return (
        (z_alpha + z_power)
        * np.sqrt(discordance / n)
    )


log("=" * 80)
log("13 | STATISTICAL SUPPORT AND EVALUATION FEASIBILITY")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. DATASET PROVENANCE
# ============================================================

manifest = json.loads(
    MANIFEST.read_text(encoding="utf-8")
)

actual_hash = hashlib.sha256(
    DATASET.read_bytes()
).hexdigest()

if actual_hash != manifest["candidate_sha256"]:
    raise ValueError("Dataset checksum verification failed.")

df = read_csv(DATASET)

assignments = read_csv(ASSIGNMENTS)
label_support = read_csv(LABEL_SUPPORT)
defect_support = read_csv(DEFECT_SUPPORT)
partition_support = read_csv(PARTITION_SUPPORT)
reference_groups = read_csv(REFERENCE_GROUPS)

assert len(df) == 3650
assert df["requirementID"].is_unique
assert df["projectID"].nunique() == 88

assert len(assignments) == 146000

log("\n1. DATASET PROVENANCE")
log("-" * 80)

log(f"Dataset records: {len(df)}")
log(f"Projects       : {df['projectID'].nunique()}")
log(f"Assignments    : {len(assignments)}")
log("Checksum verification: PASS")

# ============================================================
# 2. TARGET POPULATION
# ============================================================

quality_columns = [
    "isConforming",
    "isAtomic",
    "isAmbiguous"
]

df["quality_assessed"] = df[quality_columns].isin(
    ["0", "1"]
).all(axis=1)

df["product_quality"] = (
    df["subCharacteristic"].str.strip().ne("")
)

df["pilot"] = df["pilotFlag"].eq("1")

target = df.loc[
    df["quality_assessed"]
    & df["product_quality"]
    & ~df["pilot"]
].copy()

assert len(target) == 1726
assert target["projectID"].nunique() == 82

target_ids = set(target["requirementID"])

target_assignments = assignments.loc[
    assignments["requirementID"].isin(target_ids)
].copy()

target_assignments["outer_folds"] = pd.to_numeric(
    target_assignments["outer_folds"]
)

target_assignments["fold"] = pd.to_numeric(
    target_assignments["fold"]
)

log("\n2. TARGET POPULATION")
log("-" * 80)

log(f"Population: {TARGET_POPULATION}")
log(f"Requirements: {len(target)}")
log(f"Projects    : {target['projectID'].nunique()}")

# ============================================================
# 3. REFERENCE LEAKAGE GROUP COMPATIBILITY
# ============================================================

log("\n3. REFERENCE LEAKAGE GROUP COMPATIBILITY")
log("-" * 80)

reference_groups = reference_groups.rename(
    columns={
        "RequirementID": "requirementID",
        "ProjectID": "reference_projectID",
        "leakage_group": "reference_leakage_group"
    }
)

assert reference_groups["requirementID"].is_unique

reference_ids = set(reference_groups["requirementID"])

log(f"Reference records: {len(reference_groups)}")
log(f"Matched IDs      : {len(reference_ids & set(df['requirementID']))}")

if reference_ids != set(df["requirementID"]):

    raise ValueError(
        "Reference leakage group IDs differ from dataset."
    )

reference_check = df[
    ["requirementID", "projectID"]
].merge(
    reference_groups[
        [
            "requirementID",
            "reference_projectID",
            "reference_leakage_group"
        ]
    ],
    on="requirementID",
    validate="one_to_one"
)

assert reference_check["projectID"].eq(
    reference_check["reference_projectID"]
).all()

assert reference_check[
    "reference_leakage_group"
].str.strip().ne("").all()

log(
    "Authors' reference leakage groups: "
    f"{reference_check['reference_leakage_group'].nunique()}"
)

reference_map = reference_check.set_index(
    "requirementID"
)["reference_leakage_group"]

reference_assignments = assignments.copy()

reference_assignments["reference_leakage_group"] = (
    reference_assignments["requirementID"].map(
        reference_map
    )
)

assert reference_assignments[
    "reference_leakage_group"
].notna().all()

for keys, group in reference_assignments.groupby(
    ["scenario", "outer_folds", "fold"]
):

    scenario, folds, fold = keys

    partition_counts = group.groupby(
        "reference_leakage_group"
    )["partition"].nunique()

    violations = int(partition_counts.gt(1).sum())

    REFERENCE_RESULTS.append({
        "scenario": scenario,
        "outer_folds": int(folds),
        "fold": int(fold),
        "reference_group_violations": violations
    })

reference_df = pd.DataFrame(REFERENCE_RESULTS)

log(
    reference_df.groupby(
        ["scenario", "outer_folds"]
    )["reference_group_violations"]
    .sum()
    .reset_index()
    .to_string(index=False)
)

log(
    "\nReference compatibility checks group separation, "
    "not complete partition equivalence."
)

# ============================================================
# 4. EFFECTIVE SAMPLE SIZE SENSITIVITY
# ============================================================

log("\n4. EFFECTIVE SAMPLE SIZE SENSITIVITY")
log("-" * 80)

grouping_columns = [
    "scenario",
    "outer_folds",
    "fold",
    "partition"
]

for keys, group in target_assignments.groupby(
    grouping_columns
):

    scenario, folds, fold, partition = keys

    sizes = group[
        "leakage_group"
    ].value_counts().to_numpy()

    n = len(group)
    components = len(sizes)

    for icc in ICC_VALUES:

        effective_n, design_effect = (
            effective_sample_size(sizes, icc)
        )

        EFFECTIVE_SIZE_RESULTS.append({
            "scenario": scenario,
            "outer_folds": folds,
            "fold": fold,
            "partition": partition,
            "records": n,
            "projects": group["projectID"].nunique(),
            "components": components,
            "largest_component": int(sizes.max()),
            "assumed_icc": icc,
            "design_effect": design_effect,
            "effective_n": effective_n,
            "effective_sample_fraction": effective_n / n
        })

effective_df = pd.DataFrame(
    EFFECTIVE_SIZE_RESULTS
)

effective_summary = (
    effective_df.loc[
        effective_df["partition"].eq("test")
    ]
    .groupby([
        "scenario",
        "outer_folds",
        "assumed_icc"
    ])
    .agg(
        min_test_records=("records", "min"),
        min_effective_n=("effective_n", "min"),
        mean_effective_n=("effective_n", "mean"),
        max_design_effect=("design_effect", "max")
    )
    .reset_index()
)

log(
    effective_summary.loc[
        effective_summary["assumed_icc"].isin(
            [0.00, 0.05, 0.10]
        )
    ].round(3).to_string(index=False)
)

log(
    "\nICC values are hypothetical. Actual dependence "
    "must be estimated from experimental outcomes."
)

# ============================================================
# 5. HYPOTHETICAL ERROR-RATE PRECISION
# ============================================================

log("\n5. ERROR-RATE PRECISION SENSITIVITY")
log("-" * 80)

test_effective = effective_df.loc[
    effective_df["partition"].eq("test")
]

for _, row in test_effective.iterrows():

    for error_rate in ERROR_RATES:

        lower, upper = wilson_interval(
            error_rate,
            row["effective_n"]
        )

        PRECISION_RESULTS.append({
            "scenario": row["scenario"],
            "outer_folds": row["outer_folds"],
            "fold": row["fold"],
            "records": row["records"],
            "assumed_icc": row["assumed_icc"],
            "effective_n": row["effective_n"],
            "assumed_error_rate": error_rate,
            "approx_ci_lower": lower,
            "approx_ci_upper": upper,
            "approx_ci_width_pp": (
                100 * (upper - lower)
            )
        })

precision_df = pd.DataFrame(PRECISION_RESULTS)

precision_summary = (
    precision_df.loc[
        precision_df["assumed_error_rate"].eq(0.20)
        & precision_df["assumed_icc"].isin(
            [0.00, 0.05, 0.10]
        )
    ]
    .groupby([
        "scenario",
        "outer_folds",
        "assumed_icc"
    ])
    ["approx_ci_width_pp"]
    .max()
    .reset_index()
)

log(
    precision_summary.round(3).to_string(index=False)
)

log(
    "\nEffective-N Wilson intervals are illustrative "
    "precision approximations, not validated confidence "
    "intervals under project clustering."
)

# ============================================================
# 6. PAIRED COMPARISON FEASIBILITY
# ============================================================

log("\n6. APPROXIMATE PAIRED DETECTABLE DIFFERENCES")
log("-" * 80)

for _, row in test_effective.iterrows():

    for discordance in DISCORDANCE_RATES:

        mde = approximate_paired_mde(
            row["effective_n"],
            discordance
        )

        POWER_RESULTS.append({
            "scenario": row["scenario"],
            "outer_folds": row["outer_folds"],
            "fold": row["fold"],
            "assumed_icc": row["assumed_icc"],
            "effective_n": row["effective_n"],
            "assumed_discordance": discordance,
            "alpha": ALPHA,
            "target_power": TARGET_POWER,
            "approx_detectable_difference": mde,
            "approx_detectable_difference_pp": 100 * mde,
            "within_feasible_discordance_range": (
                mde <= discordance
            )
        })

power_df = pd.DataFrame(POWER_RESULTS)

power_summary = (
    power_df.loc[
        power_df["assumed_discordance"].eq(0.20)
        & power_df["assumed_icc"].isin(
            [0.00, 0.05, 0.10]
        )
    ]
    .groupby([
        "scenario",
        "outer_folds",
        "assumed_icc"
    ])
    .agg(
        min_detectable_difference_pp=(
            "approx_detectable_difference_pp",
            "min"
        ),
        max_detectable_difference_pp=(
            "approx_detectable_difference_pp",
            "max"
        )
    )
    .reset_index()
)

log(power_summary.round(3).to_string(index=False))

log(
    "\nThese approximations concern paired binary outcomes, "
    "not macro-F1, hierarchical F1 or AUPRC."
)

# ============================================================
# 7. EXPECTED CLASSIFICATION ERROR EVENTS
# ============================================================

log("\n7. EXPECTED CLASSIFICATION ERROR EVENTS")
log("-" * 80)

for keys, group in target_assignments.groupby(
    grouping_columns
):

    scenario, folds, fold, partition = keys

    for error_rate in ERROR_RATES:

        expected_errors = len(group) * error_rate

        EVENT_RESULTS.append({
            "scenario": scenario,
            "outer_folds": folds,
            "fold": fold,
            "partition": partition,
            "records": len(group),
            "components": group["leakage_group"].nunique(),
            "assumed_error_rate": error_rate,
            "expected_errors": expected_errors,
            "expected_correct": len(group) - expected_errors
        })

events_df = pd.DataFrame(EVENT_RESULTS)

event_summary = (
    events_df.loc[
        events_df["assumed_error_rate"].eq(0.20)
    ]
    .groupby([
        "scenario",
        "outer_folds",
        "partition"
    ])
    .agg(
        minimum_expected_errors=("expected_errors", "min"),
        maximum_expected_errors=("expected_errors", "max")
    )
    .reset_index()
)

log(event_summary.round(2).to_string(index=False))

log(
    "\nExpected event counts are hypothetical. "
    "They do not establish observed error support."
)

# ============================================================
# 8. CALIBRATION AND RISK-CONTROL FEASIBILITY
# ============================================================

log("\n8. CALIBRATION AND RISK-CONTROL FEASIBILITY")
log("-" * 80)

calibration = target_assignments.loc[
    target_assignments["partition"].eq("calibration")
]

for keys, group in calibration.groupby(
    ["scenario", "outer_folds", "fold"]
):

    scenario, folds, fold = keys

    n_records = len(group)

    n_components = group[
        "leakage_group"
    ].nunique()

    for risk in RISK_TARGETS:

        minimum_zero_event_units = math.ceil(
            math.log(ALPHA) / math.log(1 - risk)
        )

        CALIBRATION_RESULTS.append({
            "scenario": scenario,
            "outer_folds": folds,
            "fold": fold,
            "calibration_records": n_records,
            "calibration_projects": group["projectID"].nunique(),
            "calibration_components": n_components,
            "hypothetical_target_risk": risk,

            "record_rank_resolution": (
                1 / (n_records + 1)
            ),

            "component_rank_resolution": (
                1 / (n_components + 1)
            ),

            "record_zero_event_upper_bound": (
                zero_event_upper_bound(n_records)
            ),

            "component_zero_event_upper_bound": (
                zero_event_upper_bound(n_components)
            ),

            "minimum_independent_zero_event_units": (
                minimum_zero_event_units
            ),

            "component_count_meets_illustrative_bound": (
                n_components >= minimum_zero_event_units
            )
        })

calibration_df = pd.DataFrame(
    CALIBRATION_RESULTS
)

calibration_summary = (
    calibration_df.loc[
        calibration_df["hypothetical_target_risk"].eq(0.10)
    ]
    .groupby([
        "scenario",
        "outer_folds"
    ])
    .agg(
        minimum_calibration_records=(
            "calibration_records", "min"
        ),
        minimum_calibration_components=(
            "calibration_components", "min"
        ),
        worst_component_rank_resolution=(
            "component_rank_resolution", "max"
        ),
        worst_component_zero_event_bound=(
            "component_zero_event_upper_bound", "max"
        ),
        all_folds_meet_illustrative_bound=(
            "component_count_meets_illustrative_bound",
            "all"
        )
    )
    .reset_index()
)

log(
    calibration_summary.round(4).to_string(index=False)
)

log("\nIndependent zero-event units needed:")

for risk in RISK_TARGETS:

    required = math.ceil(
        math.log(ALPHA) / math.log(1 - risk)
    )

    log(
        f"Risk upper bound {risk:.0%}: "
        f"{required} units"
    )

log(
    "\nZero-event bounds assume independent Bernoulli units "
    "and no observed events."
)

log(
    "Component-level risk and requirement-level risk are "
    "different estimands. These bounds do not establish "
    "selective prediction or conformal risk guarantees."
)

# ============================================================
# 9. CLASSIFICATION LABEL EVALUATION SUPPORT
# ============================================================

log("\n9. CLASSIFICATION LABEL EVALUATION SUPPORT")
log("-" * 80)

labels = label_support.loc[
    label_support["population"].eq(TARGET_POPULATION)
    & label_support["family"].isin([
        "characteristic",
        "subCharacteristic"
    ])
].copy()

numeric_columns = [
    "outer_folds",
    "fold",
    "population_support",
    "train_positive",
    "train_negative",
    "calibration_positive",
    "calibration_negative",
    "test_positive",
    "test_negative",
    "test_positive_projects",
    "test_positive_components"
]

for column in numeric_columns:

    labels[column] = pd.to_numeric(
        labels[column]
    )

labels = labels.loc[
    labels["population_support"].gt(0)
]

for keys, group in labels.groupby([
    "scenario",
    "outer_folds",
    "family",
    "label"
]):

    scenario, folds, family, label = keys

    positive_test = group["test_positive"]

    # Pooled test support is valid as an occurrence count
    # because each requirement appears in one outer test fold.

    pooled_test_positive = int(positive_test.sum())

    assert pooled_test_positive == int(
        group["population_support"].iloc[0]
    )

    lower, upper = wilson_interval(
        0.80,
        pooled_test_positive
    )

    LABEL_RESULTS.append({
        "scenario": scenario,
        "outer_folds": folds,
        "family": family,
        "label": label,
        "pooled_test_positive": pooled_test_positive,
        "minimum_train_positive": int(
            group["train_positive"].min()
        ),
        "minimum_calibration_positive": int(
            group["calibration_positive"].min()
        ),
        "minimum_test_positive": int(
            positive_test.min()
        ),
        "minimum_test_positive_components": int(
            group["test_positive_components"].min()
        ),
        "test_folds_without_positive": int(
            positive_test.eq(0).sum()
        ),
        "test_folds_unseen_in_training": int(
            (
                positive_test.gt(0)
                & group["train_positive"].eq(0)
            ).sum()
        ),
        "all_folds_have_5_test_positives": bool(
            positive_test.ge(5).all()
        ),
        "all_folds_have_10_test_positives": bool(
            positive_test.ge(10).all()
        ),
        "all_folds_have_3_positive_components": bool(
            group["test_positive_components"].ge(3).all()
        ),
        "pooled_test_support_ge_30": (
            pooled_test_positive >= 30
        ),
        "hypothetical_recall": 0.80,
        "illustrative_iid_recall_ci_lower": lower,
        "illustrative_iid_recall_ci_upper": upper,
        "illustrative_iid_recall_ci_width_pp": (
            100 * (upper - lower)
        )
    })

label_df = pd.DataFrame(LABEL_RESULTS)

label_summary = (
    label_df.groupby([
        "scenario",
        "outer_folds",
        "family"
    ])
    .agg(
        active_labels=("label", "size"),

        labels_with_pooled_support_ge_30=(
            "pooled_test_support_ge_30", "sum"
        ),

        labels_with_5_test_positives_every_fold=(
            "all_folds_have_5_test_positives", "sum"
        ),

        labels_with_10_test_positives_every_fold=(
            "all_folds_have_10_test_positives", "sum"
        ),

        labels_with_3_positive_components_every_fold=(
            "all_folds_have_3_positive_components", "sum"
        ),

        unseen_label_fold_events=(
            "test_folds_unseen_in_training", "sum"
        )
    )
    .reset_index()
)

log(label_summary.to_string(index=False))

# ============================================================
# 10. DEFECT PREDICTION EVALUATION SUPPORT
# ============================================================

log("\n10. DEFECT PREDICTION EVALUATION SUPPORT")
log("-" * 80)

defects = defect_support.loc[
    defect_support["population"].eq(TARGET_POPULATION)
].copy()

for column in [
    "outer_folds",
    "fold",
    "train_positive",
    "train_negative",
    "calibration_positive",
    "calibration_negative",
    "test_positive",
    "test_negative",
    "test_positive_projects",
    "test_negative_projects"
]:

    defects[column] = pd.to_numeric(defects[column])

for keys, group in defects.groupby([
    "scenario",
    "outer_folds",
    "defect"
]):

    scenario, folds, defect = keys

    DEFECT_RESULTS.append({
        "scenario": scenario,
        "outer_folds": folds,
        "defect": defect,

        "minimum_train_positive": int(
            group["train_positive"].min()
        ),

        "minimum_train_negative": int(
            group["train_negative"].min()
        ),

        "minimum_calibration_positive": int(
            group["calibration_positive"].min()
        ),

        "minimum_calibration_negative": int(
            group["calibration_negative"].min()
        ),

        "minimum_test_positive": int(
            group["test_positive"].min()
        ),

        "minimum_test_negative": int(
            group["test_negative"].min()
        ),

        "minimum_positive_test_projects": int(
            group["test_positive_projects"].min()
        ),

        "minimum_negative_test_projects": int(
            group["test_negative_projects"].min()
        ),

        "all_folds_30_test_examples_per_class": bool(
            (
                group["test_positive"].ge(30)
                & group["test_negative"].ge(30)
            ).all()
        ),

        "all_folds_5_test_projects_per_class": bool(
            (
                group["test_positive_projects"].ge(5)
                & group["test_negative_projects"].ge(5)
            ).all()
        )
    })

defect_df = pd.DataFrame(DEFECT_RESULTS)

log(
    defect_df[
        [
            "scenario",
            "outer_folds",
            "defect",
            "minimum_calibration_positive",
            "minimum_calibration_negative",
            "minimum_test_positive",
            "minimum_test_negative",
            "all_folds_30_test_examples_per_class",
            "all_folds_5_test_projects_per_class"
        ]
    ].to_string(index=False)
)

# ============================================================
# 11. SELECTIVE PREDICTION REVIEW BUDGETS
# ============================================================

log("\n11. SELECTIVE PREDICTION REVIEW BUDGETS")
log("-" * 80)

test_assignments = target_assignments.loc[
    target_assignments["partition"].eq("test")
]

for keys, group in test_assignments.groupby([
    "scenario",
    "outer_folds",
    "fold"
]):

    scenario, folds, fold = keys

    n = len(group)

    for budget in REVIEW_BUDGETS:

        deferred = math.floor(n * budget)
        retained = n - deferred

        REVIEW_RESULTS.append({
            "scenario": scenario,
            "outer_folds": folds,
            "fold": fold,
            "test_records": n,
            "review_budget": budget,
            "maximum_deferred_records": deferred,
            "minimum_retained_records": retained,
            "minimum_coverage": retained / n,
            "iid_zero_error_upper_bound": (
                zero_event_upper_bound(retained)
            )
        })

review_df = pd.DataFrame(REVIEW_RESULTS)

review_summary = (
    review_df.loc[
        review_df["review_budget"].eq(0.20)
    ]
    .groupby([
        "scenario",
        "outer_folds"
    ])
    .agg(
        minimum_retained_records=(
            "minimum_retained_records", "min"
        ),
        maximum_deferred_records=(
            "maximum_deferred_records", "max"
        ),
        minimum_coverage=("minimum_coverage", "min")
    )
    .reset_index()
)

log(review_summary.round(4).to_string(index=False))

log(
    "\nReview budgets are hypothetical. Actual risk-coverage "
    "curves and hierarchical specificity require predictions."
)

# ============================================================
# 12. GENERATE FIGURES
# ============================================================

log("\n12. GENERATE FIGURES")
log("-" * 80)

# Figure 1: Effective sample size sensitivity

plot = effective_summary.loc[
    effective_summary["scenario"].eq(
        "normalized_plus_near_085"
    )
]

fig, ax = plt.subplots(figsize=(9, 6))

for folds, group in plot.groupby("outer_folds"):

    group = group.sort_values("assumed_icc")

    ax.plot(
        group["assumed_icc"],
        group["min_effective_n"],
        marker="o",
        label=f"{folds} folds"
    )

ax.set_xlabel("Assumed within-component correlation")
ax.set_ylabel("Minimum effective test sample size")
ax.set_title("13 | Effective sample size sensitivity")
ax.legend()
ax.grid(alpha=0.25)

save_figure(
    fig,
    "13_effective_sample_size_sensitivity.png"
)

# Figure 2: Paired detectable differences

plot = power_df.loc[
    power_df["scenario"].eq("normalized_plus_near_085")
    & power_df["assumed_discordance"].eq(0.20)
]

plot = (
    plot.groupby([
        "outer_folds",
        "assumed_icc"
    ])
    ["approx_detectable_difference_pp"]
    .max()
    .reset_index()
)

fig, ax = plt.subplots(figsize=(9, 6))

for folds, group in plot.groupby("outer_folds"):

    ax.plot(
        group["assumed_icc"],
        group["approx_detectable_difference_pp"],
        marker="o",
        label=f"{folds} folds"
    )

ax.set_xlabel("Assumed within-component correlation")
ax.set_ylabel("Approximate detectable difference (pp)")
ax.set_title("13 | Paired binary outcome sensitivity")
ax.legend()
ax.grid(alpha=0.25)

save_figure(
    fig,
    "13_paired_detectable_difference.png"
)

# Figure 3: Zero-event risk bound

units = np.arange(1, 121)

bounds = [
    zero_event_upper_bound(int(n))
    for n in units
]

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(
    units,
    np.array(bounds) * 100,
    label="One-sided 95% upper bound"
)

for risk in [0.05, 0.10, 0.20]:

    ax.axhline(
        100 * risk,
        linestyle="--",
        label=f"{risk:.0%} hypothetical risk"
    )

ax.set_xlabel("Independent units with zero observed events")
ax.set_ylabel("Upper risk bound (%)")
ax.set_title("13 | Illustrative calibration risk precision")
ax.legend()
ax.grid(alpha=0.25)

save_figure(
    fig,
    "13_calibration_zero_event_bounds.png"
)

# Figure 4: Fine-grained label support

plot = label_summary.loc[
    label_summary["family"].eq("subCharacteristic")
].copy()

plot["design"] = (
    plot["scenario"]
    + " / "
    + plot["outer_folds"].astype(str)
    + " folds"
)

fig, ax = plt.subplots(figsize=(12, 7))

positions = np.arange(len(plot))
width = 0.35

ax.barh(
    positions - width / 2,
    plot["labels_with_5_test_positives_every_fold"],
    width,
    label="At least 5 test positives"
)

ax.barh(
    positions + width / 2,
    plot["labels_with_10_test_positives_every_fold"],
    width,
    label="At least 10 test positives"
)

ax.set_yticks(positions)
ax.set_yticklabels(plot["design"])

ax.set_xlabel("Supported sub-characteristics")
ax.set_title("13 | Fine-grained evaluation support")
ax.legend()

save_figure(
    fig,
    "13_finegrained_evaluation_support.png"
)

# ============================================================
# 13. SAVE OUTPUTS
# ============================================================

tables = {
    "13_reference_group_compatibility.csv":
        reference_df,

    "13_effective_sample_size.csv":
        effective_df,

    "13_effective_sample_size_summary.csv":
        effective_summary,

    "13_error_rate_precision.csv":
        precision_df,

    "13_paired_detectable_differences.csv":
        power_df,

    "13_expected_error_events.csv":
        events_df,

    "13_calibration_risk_feasibility.csv":
        calibration_df,

    "13_label_evaluation_support.csv":
        label_df,

    "13_label_evaluation_summary.csv":
        label_summary,

    "13_defect_evaluation_support.csv":
        defect_df,

    "13_selective_review_budget_support.csv":
        review_df
}

for filename, data in tables.items():

    save_table(filename, data)

# ============================================================
# 14. FINAL STATISTICAL FEASIBILITY SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("13 | FINAL STATISTICAL FEASIBILITY SUMMARY")
log("=" * 80)

log(f"Target requirements       : {len(target)}")
log(f"Target projects           : {target['projectID'].nunique()}")
log(f"Effective size scenarios  : {len(effective_df)}")
log(f"Precision scenarios       : {len(precision_df)}")
log(f"Paired comparison scenarios: {len(power_df)}")
log(f"Calibration scenarios     : {len(calibration_df)}")
log(f"Label evaluation profiles : {len(label_df)}")
log(f"Defect evaluation profiles: {len(defect_df)}")

log("\nSTRICTEST TESTED LEAKAGE GROUPING: 0.85")

log("\nEffective test sample size:")

log(
    effective_summary.loc[
        effective_summary["scenario"].eq(
            "normalized_plus_near_085"
        )
    ].round(4).to_string(index=False)
)

log("\nCalibration support:")

log(
    calibration_summary.loc[
        calibration_summary["scenario"].eq(
            "normalized_plus_near_085"
        )
    ].round(4).to_string(index=False)
)

log("\nClassification support:")

log(
    label_summary.loc[
        label_summary["scenario"].eq(
            "normalized_plus_near_085"
        )
    ].to_string(index=False)
)

log("\nDefect prediction support:")

log(
    defect_df.loc[
        defect_df["scenario"].eq(
            "normalized_plus_near_085"
        )
    ].to_string(index=False)
)

log("\nREFERENCE GROUP COMPATIBILITY")

log(
    reference_df.groupby([
        "scenario",
        "outer_folds"
    ])["reference_group_violations"]
    .sum()
    .reset_index()
    .to_string(index=False)
)

log("\nINTERPRETATION LIMITATIONS")

log(
    "No observed model errors or paired model predictions "
    "are available."
)

log(
    "ICC, error rates and discordance rates are hypothetical."
)

log(
    "Effective sample size calculations are sensitivity "
    "approximations, not validated clustered inference."
)

log(
    "Pooled cross-validation predictions must not be "
    "treated as independent observations."
)

log(
    "Label support thresholds do not establish "
    "statistical power."
)

log(
    "Formal risk guarantees require a defined risk function, "
    "calibration protocol and justified assumptions."
)

log("\nRESEARCH STATUS")

log("Statistical support audit       : COMPLETED")
log("Formal statistical power        : NOT ESTABLISHED")
log("Calibration guarantee           : NOT ESTABLISHED")
log("Defect-error relationship       : NOT TESTED")
log("Final experimental protocol     : PENDING")
log("Final dataset suitability       : PENDING")
log("Model training                  : NO")
log("Dataset modified                : NO")
log("Records removed                 : 0")
log("Modeling approval               : PENDING")

report_path = (
    REPORT_DIR /
    "13_statistical_evaluation_feasibility_report.txt"
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED + [report_path]:

    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("13 | STATISTICAL FEASIBILITY ANALYSIS COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
