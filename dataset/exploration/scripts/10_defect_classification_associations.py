from pathlib import Path
from datetime import datetime
from collections import Counter
import hashlib
import json

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.stats import fisher_exact, spearmanr

# ============================================================
# 10 | SPECIFICATION QUALITY AND CLASSIFICATION ASSOCIATIONS
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
OUTPUT = ROOT / "dataset/exploration/outputs"

DATASET = OUTPUT / "validated/Promise++_utf8_candidate.csv"
MANIFEST = OUTPUT / "validated/01C_dataset_provenance_manifest.json"

REPORT_DIR = OUTPUT / "reports"
TABLE_DIR = OUTPUT / "tables"
FIGURE_DIR = OUTPUT / "figures"

for directory in [REPORT_DIR, TABLE_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

REPORT = []
SAVED = []

ASSOCIATIONS = []
CARDINALITY_RESULTS = []
RARITY_RESULTS = []
PROJECT_RESULTS = []
LENGTH_RESULTS = []
SENSITIVITY_RESULTS = []

FAMILIES = [
    "_OriginalClass_",
    "requirementType",
    "constraintCategory",
    "characteristic",
    "subCharacteristic"
]

DEFECTS = [
    "non_conformance",
    "non_singularity",
    "ambiguity"
]

QUALITY_COLUMNS = [
    "isConforming",
    "isAtomic",
    "isAmbiguous"
]

# Descriptive thresholds, not exclusion criteria.

MIN_LABEL_SUPPORT = 30
MIN_PROJECT_SUPPORT = 5


def log(message=""):
    print(message)
    REPORT.append(str(message))


def pct(n, total):
    return 100 * n / total if total else np.nan


def split_labels(value):
    return frozenset(
        token.strip()
        for token in value.split(";")
        if token.strip()
    )


def save_table(filename, records):

    path = TABLE_DIR / filename

    if not isinstance(records, pd.DataFrame):
        records = pd.DataFrame(records)

    records.to_csv(path, index=False, encoding="utf-8")
    SAVED.append(path)


def save_figure(fig, filename):

    path = FIGURE_DIR / filename

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")

    plt.close(fig)
    SAVED.append(path)


def binary_association(label, defect):

    label = np.asarray(label, dtype=bool)
    defect = np.asarray(defect, dtype=bool)

    a = int((label & defect).sum())
    b = int((label & ~defect).sum())
    c = int((~label & defect).sum())
    d = int((~label & ~defect).sum())

    denominator = np.sqrt(
        float((a + b) * (c + d) * (a + c) * (b + d))
    )

    phi = (
        (a * d - b * c) / denominator
        if denominator else np.nan
    )

    exposed_rate = pct(a, a + b)
    unexposed_rate = pct(c, c + d)

    identifiable = (
        (a + b) > 0
        and (c + d) > 0
        and (a + c) > 0
        and (b + d) > 0
    )

    if identifiable:

        odds_ratio, p_value = fisher_exact(
            [[a, b], [c, d]]
        )

        # Apply continuity correction only when
        # the contingency table contains a zero cell.

        correction = 0.5 if min(a, b, c, d) == 0 else 0.0

        corrected_or = (
            (a + correction) * (d + correction)
            / ((b + correction) * (c + correction))
        )

    else:

        odds_ratio = np.nan
        corrected_or = np.nan
        p_value = np.nan

    return {
        "population": len(label),
        "label_positive_defect_positive": a,
        "label_positive_defect_negative": b,
        "label_negative_defect_positive": c,
        "label_negative_defect_negative": d,
        "label_support": a + b,
        "comparison_support": c + d,
        "defect_pct_with_label": exposed_rate,
        "defect_pct_without_label": unexposed_rate,
        "prevalence_difference_pp": (
            exposed_rate - unexposed_rate
        ),
        "phi": phi,
        "odds_ratio": odds_ratio,
        "corrected_odds_ratio": corrected_or,
        "fisher_p_unadjusted": p_value,
        "zero_cell_present": min(a, b, c, d) == 0
    }


def benjamini_hochberg(values):

    values = np.asarray(values, dtype=float)

    adjusted = np.full(len(values), np.nan)

    valid = np.flatnonzero(np.isfinite(values))

    if not len(valid):
        return adjusted

    ordered = valid[np.argsort(values[valid])]

    m = len(ordered)

    corrected = (
        values[ordered]
        * m
        / np.arange(1, m + 1)
    )

    corrected = np.minimum.accumulate(
        corrected[::-1]
    )[::-1]

    adjusted[ordered] = np.clip(corrected, 0, 1)

    return adjusted


log("=" * 80)
log("10 | SPECIFICATION QUALITY AND CLASSIFICATION ASSOCIATIONS")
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

df = pd.read_csv(
    DATASET,
    dtype=str,
    encoding="utf-8",
    keep_default_na=False,
    na_filter=False
)

assert len(df) == 3650
assert df["requirementID"].is_unique

log("\n1. DATASET PROVENANCE")
log("-" * 80)

log(f"Records : {len(df)}")
log(f"Projects: {df['projectID'].nunique()}")
log("Provenance checksum: PASS")

# ============================================================
# 2. ANALYTICAL VARIABLES
# ============================================================

quality_mask = df[QUALITY_COLUMNS].isin(
    ["0", "1"]
).all(axis=1)

quality = df.loc[quality_mask].copy()

quality["non_conformance"] = (
    quality["isConforming"].eq("0").astype(int)
)

quality["non_singularity"] = (
    quality["isAtomic"].eq("0").astype(int)
)

quality["ambiguity"] = (
    quality["isAmbiguous"].eq("1").astype(int)
)

quality["defect_count"] = (
    quality[DEFECTS].sum(axis=1)
)

quality["word_count"] = (
    quality["requirementText"].str.split().str.len()
)

quality["pilot"] = quality["pilotFlag"].eq("1")

PARSED = {
    family: quality[family].apply(split_labels)
    for family in FAMILIES
}

quality["product_quality"] = (
    PARSED["subCharacteristic"].apply(bool)
)

quality["quality_in_use"] = (
    PARSED["characteristic"]
    .apply(lambda labels: "Quality-in-use" in labels)
)

for family in FAMILIES:

    quality[f"{family}_cardinality"] = (
        PARSED[family].apply(len)
    )

log("\n2. ANALYTICAL POPULATIONS")
log("-" * 80)

log(f"Quality-assessed requirements: {len(quality)}")
log(f"Product-quality requirements : {quality['product_quality'].sum()}")
log(f"Pilot requirements           : {quality['pilot'].sum()}")

# ============================================================
# 3. INDIVIDUAL LABEL-DEFECT ASSOCIATIONS
# ============================================================

log("\n3. INDIVIDUAL LABEL-DEFECT ASSOCIATIONS")
log("-" * 80)

for family in FAMILIES:

    log(f"\nFamily: {family}")

    applicable = PARSED[family].apply(bool)

    parsed = PARSED[family].loc[applicable]

    population = quality.loc[applicable]

    labels = sorted(set().union(*parsed))

    family_results = []

    for label in labels:

        indicator = parsed.apply(
            lambda values: label in values
        )

        support = int(indicator.sum())

        projects = population.loc[
            indicator,
            "projectID"
        ].nunique()

        for defect in DEFECTS:

            stats = binary_association(
                indicator,
                population[defect]
            )

            record = {
                "family": family,
                "label": label,
                "defect": defect,
                "supporting_projects": projects,
                "adequate_descriptive_support": (
                    support >= MIN_LABEL_SUPPORT
                    and projects >= MIN_PROJECT_SUPPORT
                ),
                **stats
            }

            ASSOCIATIONS.append(record)
            family_results.append(record)

    result_df = pd.DataFrame(family_results)

    supported = result_df.loc[
        result_df["adequate_descriptive_support"]
    ].copy()

    supported["absolute_phi"] = supported["phi"].abs()

    log(f"Applicable records: {len(population)}")
    log(f"Active labels     : {len(labels)}")

    log("\nStrongest descriptive associations:")

    log(
        supported.sort_values(
            "absolute_phi",
            ascending=False
        )[
            [
                "label",
                "defect",
                "label_support",
                "defect_pct_with_label",
                "defect_pct_without_label",
                "phi"
            ]
        ].head(10).round(4).to_string(index=False)
    )

association_df = pd.DataFrame(ASSOCIATIONS)

# Exploratory multiple-comparison correction.
# Fisher tests assume independent observations.
# These p-values are not confirmatory under project clustering.

association_df["fisher_p_bh_exploratory"] = (
    benjamini_hochberg(
        association_df["fisher_p_unadjusted"]
    )
)

# ============================================================
# 4. LABEL CARDINALITY AND DEFECTS
# ============================================================

log("\n4. LABEL CARDINALITY AND DEFECTS")
log("-" * 80)

for family in FAMILIES:

    applicable = PARSED[family].apply(bool)

    population = quality.loc[applicable].copy()

    cardinality_col = f"{family}_cardinality"

    log(f"\nFamily: {family}")

    for cardinality, group in population.groupby(
        cardinality_col
    ):

        record = {
            "family": family,
            "cardinality": int(cardinality),
            "records": len(group),
            "projects": group["projectID"].nunique(),
            "mean_defect_count": group["defect_count"].mean(),
            "mean_words": group["word_count"].mean()
        }

        for defect in DEFECTS:

            record[f"{defect}_count"] = int(
                group[defect].sum()
            )

            record[f"{defect}_pct"] = (
                100 * group[defect].mean()
            )

        CARDINALITY_RESULTS.append(record)

        log(
            f"  Cardinality={cardinality} | "
            f"N={len(group):4d} | "
            f"Defects={record['mean_defect_count']:.4f} | "
            f"Non-atomic={record['non_singularity_pct']:.2f}%"
        )

    if population[cardinality_col].nunique() > 1:

        rho, _ = spearmanr(
            population[cardinality_col],
            population["defect_count"]
        )

        log(
            "Spearman correlation, "
            f"cardinality vs defect count: {rho:.4f}"
        )

cardinality_df = pd.DataFrame(CARDINALITY_RESULTS)

# ============================================================
# 5. LABEL RARITY AND DEFECT PREVALENCE
# ============================================================

log("\n5. LABEL RARITY AND DEFECT PREVALENCE")
log("-" * 80)

product = quality.loc[
    quality["product_quality"]
].copy()

product_labels = PARSED["subCharacteristic"].loc[
    product.index
]

support = Counter()

for labels in product_labels:
    support.update(labels)

# Descriptive full-population support only.
# Later predictive experiments must estimate frequencies
# from training data, not held-out test labels.

product["minimum_label_support"] = (
    product_labels.apply(
        lambda labels: min(
            support[label] for label in labels
        )
    )
)

product["mean_label_support"] = (
    product_labels.apply(
        lambda labels: np.mean([
            support[label] for label in labels
        ])
    )
)


def rarity_band(value):

    if value < 10:
        return "01_support_below_10"

    if value < 30:
        return "02_support_10_to_29"

    if value < 100:
        return "03_support_30_to_99"

    return "04_support_at_least_100"


product["rarity_band"] = (
    product["minimum_label_support"]
    .apply(rarity_band)
)

for band, group in product.groupby("rarity_band"):

    result = {
        "rarity_band": band,
        "records": len(group),
        "projects": group["projectID"].nunique(),
        "mean_defect_count": group["defect_count"].mean(),
        "mean_words": group["word_count"].mean(),
        "mean_cardinality": group[
            "subCharacteristic_cardinality"
        ].mean()
    }

    for defect in DEFECTS:

        result[f"{defect}_pct"] = (
            100 * group[defect].mean()
        )

    RARITY_RESULTS.append(result)

rarity_df = pd.DataFrame(RARITY_RESULTS)

log(rarity_df.round(4).to_string(index=False))

# ============================================================
# 6. WITHIN-PROJECT ASSOCIATIONS
# ============================================================

log("\n6. WITHIN-PROJECT ASSOCIATIONS")
log("-" * 80)

# Compare label-specific defect rates within projects
# that contain both label-positive and label-negative rows.

for family in [
    "characteristic",
    "subCharacteristic"
]:

    applicable = (
        quality["product_quality"]
        & PARSED[family].apply(bool)
    )

    population = quality.loc[applicable]

    parsed = PARSED[family].loc[applicable]

    labels = sorted(set().union(*parsed))

    family_results = []

    for label in labels:

        indicator = parsed.apply(
            lambda values: label in values
        )

        for defect in DEFECTS:

            project_differences = []

            for project_id, group in population.groupby(
                "projectID"
            ):

                local = indicator.loc[group.index]

                positive_count = int(local.sum())
                negative_count = int((~local).sum())

                if (
                    positive_count == 0
                    or negative_count == 0
                ):
                    continue

                rate_positive = (
                    group.loc[local, defect].mean()
                )

                rate_negative = (
                    group.loc[~local, defect].mean()
                )

                project_differences.append({
                    "projectID": project_id,
                    "positive_count": positive_count,
                    "negative_count": negative_count,
                    "difference_pp": (
                        100 * (rate_positive - rate_negative)
                    )
                })

            differences = [
                item["difference_pp"]
                for item in project_differences
            ]

            reliable_support = sum(
                item["positive_count"] >= 5
                and item["negative_count"] >= 5
                for item in project_differences
            )

            record = {
                "family": family,
                "label": label,
                "defect": defect,
                "label_support": int(indicator.sum()),
                "comparable_projects": len(differences),
                "projects_with_5_per_group": reliable_support,
                "mean_within_project_difference_pp": (
                    np.mean(differences)
                    if differences else np.nan
                ),
                "median_within_project_difference_pp": (
                    np.median(differences)
                    if differences else np.nan
                ),
                "projects_positive_difference": sum(
                    value > 0 for value in differences
                ),
                "projects_negative_difference": sum(
                    value < 0 for value in differences
                ),
                "projects_zero_difference": sum(
                    value == 0 for value in differences
                )
            }

            PROJECT_RESULTS.append(record)
            family_results.append(record)

    summary = pd.DataFrame(family_results)

    supported = summary.loc[
        summary["label_support"].ge(MIN_LABEL_SUPPORT)
        & summary["comparable_projects"].ge(5)
    ].copy()

    supported["absolute_difference"] = (
        supported["mean_within_project_difference_pp"].abs()
    )

    log(f"\nFamily: {family}")

    log(
        supported.sort_values(
            "absolute_difference",
            ascending=False
        )[
            [
                "label",
                "defect",
                "comparable_projects",
                "projects_with_5_per_group",
                "mean_within_project_difference_pp"
            ]
        ].head(10).round(4).to_string(index=False)
    )

project_df = pd.DataFrame(PROJECT_RESULTS)

# ============================================================
# 7. TEXT-LENGTH STRATIFIED ASSOCIATIONS
# ============================================================

log("\n7. TEXT-LENGTH STRATIFIED ASSOCIATIONS")
log("-" * 80)

product["length_band"] = pd.cut(
    product["word_count"],
    bins=[0, 10, 20, 30, 50, np.inf],
    labels=[
        "01_1_to_10",
        "02_11_to_20",
        "03_21_to_30",
        "04_31_to_50",
        "05_above_50"
    ],
    include_lowest=True
)

for band, group in product.groupby(
    "length_band",
    observed=True
):

    multi = group[
        "subCharacteristic_cardinality"
    ].gt(1)

    for defect in DEFECTS:

        stats = binary_association(
            multi,
            group[defect]
        )

        LENGTH_RESULTS.append({
            "length_band": str(band),
            "defect": defect,
            "projects": group["projectID"].nunique(),
            **stats
        })

length_df = pd.DataFrame(LENGTH_RESULTS)

log(
    length_df[
        [
            "length_band",
            "defect",
            "population",
            "label_support",
            "defect_pct_with_label",
            "defect_pct_without_label",
            "phi"
        ]
    ].round(4).to_string(index=False)
)

# ============================================================
# 8. ANNOTATION VERSION SENSITIVITY
# ============================================================

log("\n8. ANNOTATION VERSION SENSITIVITY")
log("-" * 80)

provenance_path = (
    TABLE_DIR / "08_requirement_provenance_profile.csv"
)

provenance = pd.read_csv(
    provenance_path,
    dtype=str,
    keep_default_na=False
)

assert provenance["requirementID"].is_unique

provenance = provenance.set_index("requirementID")

product_ids = product["requirementID"]

if not set(product_ids).issubset(provenance.index):
    raise ValueError("Missing provenance records.")


def provenance_flag(column):

    values = provenance.loc[
        product_ids, column
    ].str.lower()

    if not values.isin(["true", "false"]).all():
        raise ValueError(
            f"Unexpected Boolean values in {column}"
        )

    return pd.Series(
        values.eq("true").to_numpy(),
        index=product.index
    )


unchanged_text = ~provenance_flag("text_changed")

DEFECT_SOURCE = {
    "non_conformance": "isConforming",
    "non_singularity": "isAtomic",
    "ambiguity": "isAmbiguous"
}

all_mask = pd.Series(True, index=product.index)

multiple = product[
    "subCharacteristic_cardinality"
].gt(1)

for defect, source in DEFECT_SOURCE.items():

    revised = provenance_flag(
        f"{source}_consensus_revised"
    )

    disagreement = provenance_flag(
        f"{source}_original_disagreement"
    )

    agrees_both = provenance_flag(
        f"{source}_agrees_both"
    )

    scopes = {
        "all_product_quality": all_mask,

        "nonpilot": ~product["pilot"],

        "unchanged_text": unchanged_text,

        "original_consensus_preserved": agrees_both,

        "no_consensus_revision": ~revised,

        "nonpilot_unchanged_consensus_preserved": (
            ~product["pilot"]
            & unchanged_text
            & agrees_both
        ),

        "original_disagreement": disagreement,

        "original_consensus_revised": revised
    }

    log(f"\nDefect: {defect}")

    for scope, mask in scopes.items():

        group = product.loc[mask]

        stats = binary_association(
            multiple.loc[mask],
            group[defect]
        )

        SENSITIVITY_RESULTS.append({
            "defect": defect,
            "scope": scope,
            "records": len(group),
            "projects": group["projectID"].nunique(),
            "overall_defect_pct": (
                100 * group[defect].mean()
            ),
            **stats
        })

        log(
            f"  {scope:42s} | "
            f"N={len(group):4d} | "
            f"Phi={stats['phi']:.4f} | "
            f"Difference="
            f"{stats['prevalence_difference_pp']:.2f} pp"
        )

sensitivity_df = pd.DataFrame(SENSITIVITY_RESULTS)

# ============================================================
# 9. GENERATE FIGURES
# ============================================================

log("\n9. GENERATE FIGURES")
log("-" * 80)

# Figure 1: Characteristic-level defect associations

plot_df = association_df.loc[
    association_df["family"].eq("characteristic")
].pivot(
    index="label",
    columns="defect",
    values="defect_pct_with_label"
)

plot_df = plot_df.reindex(columns=DEFECTS)

fig, ax = plt.subplots(figsize=(9, 7))

image = ax.imshow(
    plot_df.values,
    cmap="YlOrRd",
    vmin=0,
    vmax=100,
    aspect="auto"
)

ax.set_xticks(range(len(DEFECTS)))

ax.set_xticklabels(
    DEFECTS,
    rotation=20,
    ha="right"
)

ax.set_yticks(range(len(plot_df)))
ax.set_yticklabels(plot_df.index)

for i in range(len(plot_df)):

    for j in range(len(DEFECTS)):

        value = plot_df.iloc[i, j]

        if np.isfinite(value):

            ax.text(
                j, i,
                f"{value:.1f}%",
                ha="center",
                va="center",
                fontsize=8
            )

fig.colorbar(image, ax=ax, label="Defect prevalence (%)")

ax.set_title("10 | Defect prevalence by characteristic")

save_figure(
    fig,
    "10_characteristic_defect_prevalence.png"
)

# Figure 2: Sub-characteristic association strength

plot_df = association_df.loc[
    association_df["family"].eq("subCharacteristic")
].pivot(
    index="label",
    columns="defect",
    values="phi"
)

plot_df = plot_df.reindex(columns=DEFECTS)

fig, ax = plt.subplots(figsize=(9, 15))

image = ax.imshow(
    plot_df.values,
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    aspect="auto"
)

ax.set_xticks(range(len(DEFECTS)))

ax.set_xticklabels(
    DEFECTS,
    rotation=20,
    ha="right"
)

ax.set_yticks(range(len(plot_df)))
ax.set_yticklabels(plot_df.index, fontsize=8)

for i in range(len(plot_df)):

    for j in range(len(DEFECTS)):

        value = plot_df.iloc[i, j]

        if np.isfinite(value):

            ax.text(
                j, i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7
            )

fig.colorbar(image, ax=ax, label="Phi coefficient")

ax.set_title("10 | Sub-characteristic and defect associations")

save_figure(
    fig,
    "10_subcharacteristic_defect_associations.png"
)

# Figure 3: Defect prevalence by label rarity

fig, ax = plt.subplots(figsize=(11, 6))

positions = np.arange(len(rarity_df))
width = 0.25

for i, defect in enumerate(DEFECTS):

    bars = ax.bar(
        positions + (i - 1) * width,
        rarity_df[f"{defect}_pct"],
        width,
        label=defect
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        fontsize=7,
        padding=2
    )

ax.set_xticks(positions)

ax.set_xticklabels(
    [
        value[3:].replace("_", " ")
        for value in rarity_df["rarity_band"]
    ],
    rotation=15,
    ha="right"
)

ax.set_ylim(0, 115)
ax.set_ylabel("Defect prevalence (%)")
ax.set_title("10 | Defect prevalence by rarest assigned label")
ax.legend()

save_figure(
    fig,
    "10_label_rarity_defect_prevalence.png"
)

# Figure 4: Fine-grained multiplicity and defect prevalence

plot_df = cardinality_df.loc[
    cardinality_df["family"].eq("subCharacteristic")
]

fig, ax = plt.subplots(figsize=(9, 6))

for defect in DEFECTS:

    ax.plot(
        plot_df["cardinality"],
        plot_df[f"{defect}_pct"],
        marker="o",
        label=defect
    )

ax.set_xticks(plot_df["cardinality"])
ax.set_xlabel("Sub-characteristics per requirement")
ax.set_ylabel("Defect prevalence (%)")
ax.set_ylim(0, 105)
ax.set_title("10 | Defect prevalence by label cardinality")
ax.legend()
ax.grid(alpha=0.25)

save_figure(
    fig,
    "10_cardinality_defect_prevalence.png"
)

# ============================================================
# 10. SAVE ANALYTICAL OUTPUTS
# ============================================================

tables = {
    "10_label_defect_associations.csv":
        association_df,

    "10_cardinality_defect_associations.csv":
        cardinality_df,

    "10_label_rarity_defect_analysis.csv":
        rarity_df,

    "10_within_project_associations.csv":
        project_df,

    "10_length_stratified_associations.csv":
        length_df,

    "10_annotation_version_sensitivity.csv":
        sensitivity_df,

    "10_product_quality_requirement_profile.csv":
        product[
            [
                "requirementID",
                "projectID",
                "pilotFlag",
                "characteristic",
                "subCharacteristic",
                *DEFECTS,
                "defect_count",
                "word_count",
                "subCharacteristic_cardinality",
                "minimum_label_support",
                "mean_label_support",
                "rarity_band",
                "length_band"
            ]
        ]
}

for filename, records in tables.items():
    save_table(filename, records)

# ============================================================
# 11. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("10 | FINAL DEFECT-CLASSIFICATION ASSOCIATION SUMMARY")
log("=" * 80)

log(f"Quality-assessed requirements : {len(quality)}")
log(f"Product-quality requirements  : {len(product)}")
log(f"Classification families       : {len(FAMILIES)}")
log(f"Label-defect comparisons      : {len(association_df)}")
log(f"Within-project comparisons    : {len(project_df)}")
log(f"Length-stratified comparisons : {len(length_df)}")
log(f"Version sensitivity comparisons: {len(sensitivity_df)}")

log("\nSTRONGEST SUPPORTED PRODUCT-QUALITY ASSOCIATIONS")

summary = association_df.loc[
    association_df["family"].isin([
        "characteristic",
        "subCharacteristic"
    ])
    & association_df["adequate_descriptive_support"]
].copy()

summary["absolute_phi"] = summary["phi"].abs()

log(
    summary.sort_values(
        "absolute_phi",
        ascending=False
    )[
        [
            "family",
            "label",
            "defect",
            "label_support",
            "supporting_projects",
            "prevalence_difference_pp",
            "phi"
        ]
    ].head(15).round(4).to_string(index=False)
)

log("\nANNOTATION VERSION SENSITIVITY")

log(
    sensitivity_df.loc[
        sensitivity_df["scope"].isin([
            "all_product_quality",
            "nonpilot_unchanged_consensus_preserved"
        ]),
        [
            "defect",
            "scope",
            "records",
            "projects",
            "overall_defect_pct",
            "prevalence_difference_pp",
            "phi"
        ]
    ].round(4).to_string(index=False)
)

log("\nINTERPRETATION LIMITATIONS")

log(
    "Associations are descriptive and do not establish causation."
)

log(
    "Fisher tests do not account for project-level dependence."
)

log(
    "BH-adjusted p-values are exploratory, not confirmatory."
)

log(
    "Full-corpus label frequencies are used only for dataset exploration."
)

log(
    "Consensus-preserved subsets are sensitivity populations, "
    "not independently validated ground truth."
)

log("\nDefect-classification associations: ASSESSED")
log("Defect-classification error relationship: NOT TESTED")
log("Annotation circularity: PENDING")
log("Partition feasibility: PENDING")
log("Records removed: 0")
log("Dataset modified: NO")
log("Model training: NO")
log("Modeling approval: PENDING")

report_path = (
    REPORT_DIR /
    "10_defect_classification_associations_report.txt"
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED + [report_path]:
    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("10 | DEFECT-CLASSIFICATION ASSOCIATION ANALYSIS COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
