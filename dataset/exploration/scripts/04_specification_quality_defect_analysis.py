from pathlib import Path
from collections import Counter
from itertools import combinations
from datetime import datetime
import hashlib
import json

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# ============================================================
# 04 | SPECIFICATION QUALITY DEFECT ANALYSIS
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

OUTPUT = ROOT / "dataset/exploration/outputs"

DATASET = (
    OUTPUT / "validated/Promise++_utf8_candidate.csv"
)

MANIFEST = (
    OUTPUT / "validated/01C_dataset_provenance_manifest.json"
)

REPORT_DIR = OUTPUT / "reports"
TABLE_DIR = OUTPUT / "tables"
FIGURE_DIR = OUTPUT / "figures"

for directory in [
    REPORT_DIR,
    TABLE_DIR,
    FIGURE_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

REPORT = []
DEFECT_SUMMARY = []
GROUP_RESULTS = []
PROJECT_RESULTS = []
PAIRWISE_RESULTS = []
LENGTH_RESULTS = []

DEFECTS = [
    "non_conformance",
    "non_singularity",
    "ambiguity"
]

DISPLAY_NAMES = {
    "non_conformance": "Non-conformance",
    "non_singularity": "Non-singularity",
    "ambiguity": "Ambiguity"
}

QUALITY_COLUMNS = [
    "isConforming",
    "isAtomic",
    "isAmbiguous"
]


def log(message=""):
    print(message)
    REPORT.append(str(message))


def pct(count, total):

    return round(
        100 * count / total, 4
    ) if total else 0.0


def save_table(filename, data):

    path = TABLE_DIR / filename

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    data.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    return path


log("=" * 80)
log("04 | SPECIFICATION QUALITY DEFECT ANALYSIS")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")


# ============================================================
# 1. PROVENANCE AND DATASET LOADING
# ============================================================

log("\n1. DATASET PROVENANCE")
log("-" * 80)

manifest = json.loads(
    MANIFEST.read_text(encoding="utf-8")
)

actual_hash = hashlib.sha256(
    DATASET.read_bytes()
).hexdigest()

if actual_hash != manifest["candidate_sha256"]:

    raise ValueError(
        "Dataset checksum verification failed."
    )

df = pd.read_csv(
    DATASET,
    encoding="utf-8",
    dtype=str,
    keep_default_na=False,
    na_filter=False
)

assert len(df) == 3650
assert df["requirementID"].is_unique

log(f"Dataset : {DATASET.name}")
log(f"Records : {len(df)}")
log("Provenance checksum: PASS")


# ============================================================
# 2. QUALITY ANNOTATION APPLICABILITY
# ============================================================

log("\n2. QUALITY ANNOTATION APPLICABILITY")
log("-" * 80)

valid_quality = df[QUALITY_COLUMNS].isin(
    ["0", "1"]
).all(axis=1)

non_requirements = df[
    "requirementType"
].str.strip().eq("NRQ")

unexpected_applicability = (
    valid_quality & non_requirements
) | (
    ~valid_quality & ~non_requirements
)

log(f"Total entries           : {len(df)}")

log(
    f"Non-requirement entries : "
    f"{int(non_requirements.sum())}"
)

log(
    f"Complete quality labels : "
    f"{int(valid_quality.sum())}"
)

log(
    f"Applicability anomalies : "
    f"{int(unexpected_applicability.sum())}"
)

if unexpected_applicability.any():

    raise ValueError(
        "Unexpected quality annotation applicability. "
        "Manual review required."
    )

quality_df = df.loc[
    valid_quality & ~non_requirements
].copy()

N = len(quality_df)

log(f"Analysis population: {N}")

log(
    f"Projects represented: "
    f"{quality_df['projectID'].nunique()}"
)


# ============================================================
# 3. DERIVE SPECIFICATION DEFECT INDICATORS
# ============================================================

quality_df["non_conformance"] = (
    quality_df["isConforming"].eq("0").astype(int)
)

quality_df["non_singularity"] = (
    quality_df["isAtomic"].eq("0").astype(int)
)

quality_df["ambiguity"] = (
    quality_df["isAmbiguous"].eq("1").astype(int)
)

quality_df["defect_count"] = (
    quality_df[DEFECTS].sum(axis=1)
)

quality_df["any_defect"] = (
    quality_df["defect_count"].gt(0).astype(int)
)

quality_df["word_count"] = (
    quality_df["requirementText"].str.split().str.len()
)

quality_df["character_count"] = (
    quality_df["requirementText"].str.len()
)

quality_df["defect_pattern"] = (
    quality_df[DEFECTS]
    .astype(str)
    .agg("".join, axis=1)
)


# ============================================================
# 4. INDIVIDUAL DEFECT DISTRIBUTION
# ============================================================

log("\n3. INDIVIDUAL DEFECT DISTRIBUTION")
log("-" * 80)

for defect in DEFECTS:

    positive = quality_df[defect].eq(1)
    negative = quality_df[defect].eq(0)

    positive_count = int(positive.sum())
    negative_count = int(negative.sum())

    positive_projects = quality_df.loc[
        positive, "projectID"
    ].nunique()

    negative_projects = quality_df.loc[
        negative, "projectID"
    ].nunique()

    project_variation = (
        quality_df.groupby("projectID")[defect]
        .nunique()
    )

    mixed_projects = int(
        project_variation.eq(2).sum()
    )

    minimum_support = min(
        positive_count,
        negative_count
    )

    imbalance_ratio = (
        max(positive_count, negative_count)
        / minimum_support
        if minimum_support else np.nan
    )

    DEFECT_SUMMARY.append({
        "defect": defect,
        "positive_records": positive_count,
        "negative_records": negative_count,
        "positive_pct": pct(positive_count, N),
        "negative_pct": pct(negative_count, N),
        "positive_projects": positive_projects,
        "negative_projects": negative_projects,
        "projects_with_both_classes": mixed_projects,
        "imbalance_ratio": imbalance_ratio
    })

    log(f"\nDefect: {DISPLAY_NAMES[defect]}")

    log(
        f"Positive records : {positive_count} "
        f"({pct(positive_count, N):.4f}%)"
    )

    log(
        f"Negative records : {negative_count} "
        f"({pct(negative_count, N):.4f}%)"
    )

    log(f"Positive projects: {positive_projects}")
    log(f"Negative projects: {negative_projects}")
    log(f"Mixed projects   : {mixed_projects}")

    log(
        f"Imbalance ratio  : "
        f"{imbalance_ratio:.4f}"
    )


# ============================================================
# 5. DEFECT CARDINALITY AND COMBINATIONS
# ============================================================

log("\n4. DEFECT CARDINALITY DISTRIBUTION")
log("-" * 80)

cardinality_results = []

for count in range(4):

    records = int(
        quality_df["defect_count"].eq(count).sum()
    )

    cardinality_results.append({
        "defect_count": count,
        "records": records,
        "percentage": pct(records, N)
    })

    log(
        f"{count} defects: "
        f"{records:5d} ({pct(records, N):.4f}%)"
    )

mean_defects = quality_df[
    "defect_count"
].mean()

all_clean = int(
    quality_df["defect_count"].eq(0).sum()
)

all_defective = int(
    quality_df["defect_count"].eq(3).sum()
)

any_defective = int(
    quality_df["any_defect"].sum()
)

log(f"\nMean defects per requirement: {mean_defects:.4f}")
log(f"Defect-free requirements     : {all_clean}")
log(f"Requirements with defects    : {any_defective}")
log(f"Requirements with all defects: {all_defective}")

log("\n5. DEFECT COMBINATIONS")
log("-" * 80)

pattern_results = []

for pattern in [
    "000", "001", "010", "011",
    "100", "101", "110", "111"
]:

    mask = quality_df[
        "defect_pattern"
    ].eq(pattern)

    subset = quality_df.loc[mask]

    active = [
        DISPLAY_NAMES[defect]
        for defect, bit in zip(DEFECTS, pattern)
        if bit == "1"
    ]

    description = (
        " + ".join(active)
        if active else "No defects"
    )

    pattern_results.append({
        "pattern": pattern,
        "description": description,
        "records": len(subset),
        "percentage": pct(len(subset), N),
        "supporting_projects": (
            subset["projectID"].nunique()
        )
    })

    log(
        f"{pattern} | {description:48s} | "
        f"{len(subset):5d} | "
        f"{pct(len(subset), N):7.3f}%"
    )


# ============================================================
# 6. PAIRWISE DEFECT ASSOCIATIONS
# ============================================================

log("\n6. PAIRWISE DEFECT ASSOCIATIONS")
log("-" * 80)

for defect_a, defect_b in combinations(
    DEFECTS, 2
):

    a = quality_df[defect_a]
    b = quality_df[defect_b]

    n11 = int((a.eq(1) & b.eq(1)).sum())
    n10 = int((a.eq(1) & b.eq(0)).sum())
    n01 = int((a.eq(0) & b.eq(1)).sum())
    n00 = int((a.eq(0) & b.eq(0)).sum())

    union = n11 + n10 + n01

    jaccard = (
        n11 / union
        if union else np.nan
    )

    phi_denominator = np.sqrt(
        float(
            (n11 + n10)
            * (n01 + n00)
            * (n11 + n01)
            * (n10 + n00)
        )
    )

    phi = (
        (n11 * n00 - n10 * n01)
        / phi_denominator
        if phi_denominator else np.nan
    )

    conditional_b_given_a = (
        n11 / (n11 + n10)
        if n11 + n10 else np.nan
    )

    conditional_a_given_b = (
        n11 / (n11 + n01)
        if n11 + n01 else np.nan
    )

    PAIRWISE_RESULTS.append({
        "defect_a": defect_a,
        "defect_b": defect_b,
        "both_positive": n11,
        "only_a_positive": n10,
        "only_b_positive": n01,
        "both_negative": n00,
        "jaccard": jaccard,
        "phi_coefficient": phi,
        "prob_b_given_a": conditional_b_given_a,
        "prob_a_given_b": conditional_a_given_b
    })

    log(
        f"\n{DISPLAY_NAMES[defect_a]} "
        f"vs {DISPLAY_NAMES[defect_b]}"
    )

    log(f"Both positive: {n11}")
    log(f"Both negative: {n00}")
    log(f"Jaccard      : {jaccard:.4f}")
    log(f"Phi          : {phi:.4f}")

    log(
        f"P(B | A)     : "
        f"{conditional_b_given_a:.4f}"
    )

    log(
        f"P(A | B)     : "
        f"{conditional_a_given_b:.4f}"
    )

log(
    "\nAssociations are descriptive and do not "
    "establish causation."
)


# ============================================================
# 7. PILOT AND QUALITY-PROPERTY SUBGROUPS
# ============================================================

log("\n7. DEFECT PREVALENCE BY SUBGROUP")
log("-" * 80)

for group_column in [
    "pilotFlag",
    "hasQualityProperty",
    "requirementType"
]:

    log(f"\nGrouping variable: {group_column}")

    for group_value, group in quality_df.groupby(
        group_column,
        sort=True
    ):

        group_size = len(group)

        result = {
            "grouping_variable": group_column,
            "group_value": group_value,
            "records": group_size,
            "projects": group["projectID"].nunique(),
            "mean_defect_count": group[
                "defect_count"
            ].mean(),
            "defect_free_records": int(
                group["defect_count"].eq(0).sum()
            ),
            "any_defect_pct": pct(
                group["any_defect"].sum(),
                group_size
            )
        }

        for defect in DEFECTS:

            count = int(group[defect].sum())

            result[f"{defect}_count"] = count

            result[f"{defect}_pct"] = pct(
                count,
                group_size
            )

        GROUP_RESULTS.append(result)

        log(
            f"\n  Group={group_value!r} | "
            f"N={group_size}"
        )

        for defect in DEFECTS:

            log(
                f"    {defect:20s}: "
                f"{result[f'{defect}_pct']:.2f}%"
            )

        log(
            f"    Mean defect count    : "
            f"{result['mean_defect_count']:.4f}"
        )


# ============================================================
# 8. PROJECT-LEVEL DEFECT SUPPORT
# ============================================================

log("\n8. PROJECT-LEVEL DEFECT SUPPORT")
log("-" * 80)

for project_id, group in quality_df.groupby(
    "projectID"
):

    group_size = len(group)

    result = {
        "projectID": project_id,
        "records": group_size,
        "mean_defect_count": group[
            "defect_count"
        ].mean(),
        "any_defect_pct": pct(
            group["any_defect"].sum(),
            group_size
        )
    }

    for defect in DEFECTS:

        positive_count = int(
            group[defect].sum()
        )

        negative_count = (
            group_size - positive_count
        )

        result[f"{defect}_positive"] = (
            positive_count
        )

        result[f"{defect}_negative"] = (
            negative_count
        )

        result[f"{defect}_pct"] = pct(
            positive_count,
            group_size
        )

        result[f"{defect}_both_classes"] = (
            positive_count > 0
            and negative_count > 0
        )

    PROJECT_RESULTS.append(result)

project_df = pd.DataFrame(PROJECT_RESULTS)

log(f"Analyzed projects: {len(project_df)}")

for defect in DEFECTS:

    rates = project_df[f"{defect}_pct"]

    positives = project_df[
        f"{defect}_positive"
    ]

    negatives = project_df[
        f"{defect}_negative"
    ]

    log(f"\nDefect: {DISPLAY_NAMES[defect]}")

    log(
        f"Projects without positive examples: "
        f"{int(positives.eq(0).sum())}"
    )

    log(
        f"Projects without negative examples: "
        f"{int(negatives.eq(0).sum())}"
    )

    log(
        f"Projects with both classes        : "
        f"{int(((positives > 0) & (negatives > 0)).sum())}"
    )

    log(
        f"Projects with >=5 per class        : "
        f"{int(((positives >= 5) & (negatives >= 5)).sum())}"
    )

    log(
        f"Median project defect rate        : "
        f"{rates.median():.4f}%"
    )

    log(
        f"Unweighted mean project rate      : "
        f"{rates.mean():.4f}%"
    )

    log(
        f"Minimum project rate              : "
        f"{rates.min():.4f}%"
    )

    log(
        f"Maximum project rate              : "
        f"{rates.max():.4f}%"
    )


# ============================================================
# 9. TEXT LENGTH AND SPECIFICATION DEFECTS
# ============================================================

log("\n9. TEXT LENGTH AND SPECIFICATION DEFECTS")
log("-" * 80)

for defect in DEFECTS:

    log(f"\nDefect: {DISPLAY_NAMES[defect]}")

    for value in [0, 1]:

        group = quality_df.loc[
            quality_df[defect].eq(value)
        ]

        result = {
            "defect": defect,
            "defect_value": value,
            "records": len(group),
            "mean_words": group[
                "word_count"
            ].mean(),
            "median_words": group[
                "word_count"
            ].median(),
            "std_words": group[
                "word_count"
            ].std(),
            "mean_characters": group[
                "character_count"
            ].mean(),
            "median_characters": group[
                "character_count"
            ].median()
        }

        LENGTH_RESULTS.append(result)

        log(
            f"  Defect={value} | "
            f"N={len(group)} | "
            f"Mean words={result['mean_words']:.2f} | "
            f"Median words={result['median_words']:.2f}"
        )

length_by_cardinality = (
    quality_df.groupby("defect_count")
    .agg(
        records=("requirementID", "size"),
        mean_words=("word_count", "mean"),
        median_words=("word_count", "median"),
        mean_characters=("character_count", "mean")
    )
    .reset_index()
)

log("\nText length by defect count:")

log(
    length_by_cardinality
    .round(4)
    .to_string(index=False)
)

log(
    "\nText length is a potential explanatory "
    "variable and confounder for later analyses."
)


# ============================================================
# 10. GENERATE FIGURES
# ============================================================

log("\n10. GENERATE FIGURES")
log("-" * 80)

defect_summary_df = pd.DataFrame(
    DEFECT_SUMMARY
)

figure_paths = []


def save_figure(fig, filename):

    path = FIGURE_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    figure_paths.append(path)

    log(f"Saved: {filename}")


# Figure 1: Individual defect prevalence

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.barh(
    [
        DISPLAY_NAMES[d]
        for d in defect_summary_df["defect"]
    ],
    defect_summary_df["positive_pct"]
)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=5
)

ax.set_xlim(0, 110)
ax.set_xlabel("Percentage of applicable requirements")
ax.set_title("04 | Specification defect prevalence")
ax.grid(axis="x", alpha=0.25)

save_figure(
    fig,
    "04_specification_defect_prevalence.png"
)


# Figure 2: Defect cardinality

cardinality_df = pd.DataFrame(
    cardinality_results
)

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    cardinality_df["defect_count"],
    cardinality_df["records"]
)

ax.bar_label(bars, padding=4)

ax.set_xticks([0, 1, 2, 3])
ax.set_xlabel("Number of defects")
ax.set_ylabel("Requirements")
ax.set_title("04 | Defect cardinality distribution")

ax.set_ylim(
    0,
    cardinality_df["records"].max() * 1.15
)

save_figure(
    fig,
    "04_defect_cardinality_distribution.png"
)


# Figure 3: Defect combinations

pattern_df = pd.DataFrame(
    pattern_results
).sort_values("records")

fig, ax = plt.subplots(figsize=(12, 6))

bars = ax.barh(
    pattern_df["description"],
    pattern_df["records"]
)

ax.bar_label(bars, padding=4)

ax.set_xlim(
    0,
    pattern_df["records"].max() * 1.15
)

ax.set_xlabel("Number of requirements")
ax.set_title("04 | Specification defect combinations")

save_figure(
    fig,
    "04_defect_combination_distribution.png"
)


# Figure 4: Pairwise defect correlation

correlation = quality_df[DEFECTS].corr()

fig, ax = plt.subplots(figsize=(7, 6))

image = ax.imshow(
    correlation.values,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

names = [
    DISPLAY_NAMES[d] for d in DEFECTS
]

ax.set_xticks(range(3))
ax.set_yticks(range(3))

ax.set_xticklabels(
    names,
    rotation=25,
    ha="right"
)

ax.set_yticklabels(names)

for i in range(3):

    for j in range(3):

        ax.text(
            j,
            i,
            f"{correlation.iloc[i, j]:.3f}",
            ha="center",
            va="center"
        )

fig.colorbar(image, ax=ax)

ax.set_title("04 | Pairwise defect correlations")

save_figure(
    fig,
    "04_defect_correlation_matrix.png"
)


# Figure 5: Project-level prevalence

fig, ax = plt.subplots(figsize=(9, 6))

ax.boxplot(
    [
        project_df[f"{defect}_pct"]
        for defect in DEFECTS
    ]
)

ax.set_xticks(
    [1, 2, 3],
    names
)

ax.set_ylabel("Project defect prevalence (%)")

ax.set_title(
    "04 | Variation in defect prevalence across projects"
)

ax.grid(axis="y", alpha=0.25)

save_figure(
    fig,
    "04_project_defect_prevalence.png"
)


# Figure 6: Text length by defect cardinality

fig, ax = plt.subplots(figsize=(9, 6))

ax.boxplot([
    quality_df.loc[
        quality_df["defect_count"].eq(count),
        "word_count"
    ].values
    for count in range(4)
])

ax.set_xticks(
    [1, 2, 3, 4],
    ["0", "1", "2", "3"]
)

ax.set_xlabel("Number of specification defects")
ax.set_ylabel("Requirement word count")

ax.set_title(
    "04 | Text length by defect cardinality"
)

save_figure(
    fig,
    "04_text_length_by_defect_count.png"
)


# ============================================================
# 11. SAVE ANALYTICAL TABLES
# ============================================================

paths = []

tables = {
    "04_individual_defect_summary.csv":
        DEFECT_SUMMARY,

    "04_defect_cardinality_distribution.csv":
        cardinality_results,

    "04_defect_combination_distribution.csv":
        pattern_results,

    "04_pairwise_defect_associations.csv":
        PAIRWISE_RESULTS,

    "04_defect_subgroup_analysis.csv":
        GROUP_RESULTS,

    "04_project_defect_support.csv":
        project_df,

    "04_defect_text_length_analysis.csv":
        LENGTH_RESULTS,

    "04_text_length_by_defect_count.csv":
        length_by_cardinality,

    "04_requirement_level_defect_profile.csv":
        quality_df[
            [
                "requirementID",
                "projectID",
                "pilotFlag",
                "requirementType",
                "hasQualityProperty",
                "isConforming",
                "isAtomic",
                "isAmbiguous",
                *DEFECTS,
                "defect_count",
                "any_defect",
                "defect_pattern",
                "word_count",
                "character_count"
            ]
        ]
}

for filename, data in tables.items():

    paths.append(
        save_table(filename, data)
    )


# ============================================================
# 12. FINAL RESEARCH SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("FINAL SPECIFICATION QUALITY SUMMARY")
log("=" * 80)

log(f"Total dataset entries     : {len(df)}")
log(f"Applicable requirements   : {N}")

log(
    f"Applicable projects       : "
    f"{quality_df['projectID'].nunique()}"
)

log(f"Specification defect types: {len(DEFECTS)}")

log(f"Defect-free requirements  : {all_clean}")

log(
    f"Defect-free percentage    : "
    f"{pct(all_clean, N):.4f}%"
)

log(f"Defective requirements    : {any_defective}")

log(
    f"Defective percentage      : "
    f"{pct(any_defective, N):.4f}%"
)

log(f"All three defects         : {all_defective}")
log(f"Mean defect cardinality   : {mean_defects:.4f}")

log(
    "\nINDIVIDUAL DEFECT SUPPORT"
)

log(
    defect_summary_df
    .round(4)
    .to_string(index=False)
)

log("\nAnnotation reliability : PENDING")
log("Codebook verification  : PENDING")
log("Defect-error analysis  : NOT STARTED")
log("Dataset modified       : NO")
log("Model training         : NO")
log("Modeling approval      : PENDING")

report_path = (
    REPORT_DIR /
    "04_specification_quality_defect_analysis_report.txt"
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in paths + figure_paths + [report_path]:

    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("04 | SPECIFICATION QUALITY DEFECT ANALYSIS COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
