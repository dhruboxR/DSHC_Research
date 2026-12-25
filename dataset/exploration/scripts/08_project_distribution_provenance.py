from pathlib import Path
from collections import Counter
from datetime import datetime
from io import BytesIO

import hashlib
import json
import zipfile

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# ============================================================
# 08 | PROJECT-LEVEL DISTRIBUTION AND PROVENANCE ANALYSIS
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
OUTPUT = ROOT / "dataset/exploration/outputs"

DATASET = OUTPUT / "validated/Promise++_utf8_candidate.csv"
MANIFEST = OUTPUT / "validated/01C_dataset_provenance_manifest.json"

ARCHIVE = ROOT / "replication/Archive.zip"

REPORT_DIR = OUTPUT / "reports"
TABLE_DIR = OUTPUT / "tables"
FIGURE_DIR = OUTPUT / "figures"

for directory in [REPORT_DIR, TABLE_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

REPORT = []
SAVED = []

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


def log(message=""):
    print(message)
    REPORT.append(str(message))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def pct(n, total):
    return 100 * n / total if total else np.nan


def split_labels(value):
    return {
        token.strip()
        for token in value.split(";")
        if token.strip()
    }


def save_table(filename, records):

    path = TABLE_DIR / filename

    if not isinstance(records, pd.DataFrame):
        records = pd.DataFrame(records)

    records.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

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


def gini(values):

    values = np.sort(
        np.asarray(values, dtype=float)
    )

    n = len(values)

    if n == 0 or values.sum() == 0:
        return np.nan

    ranks = np.arange(1, n + 1)

    return (
        2 * np.sum(ranks * values)
        / (n * values.sum())
        - (n + 1) / n
    )


def read_archive_member(path):

    with zipfile.ZipFile(ARCHIVE) as archive:

        members = [
            item
            for item in archive.infolist()
            if item.filename == path
        ]

        if not members:
            raise FileNotFoundError(path)

        copies = [
            archive.read(item)
            for item in members
        ]

        if len({sha256(data) for data in copies}) != 1:
            raise ValueError(
                f"Conflicting archive members: {path}"
            )

        return copies[0]


log("=" * 80)
log("08 | PROJECT-LEVEL DISTRIBUTION AND PROVENANCE ANALYSIS")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. DATASET PROVENANCE
# ============================================================

log("\n1. DATASET PROVENANCE")
log("-" * 80)

manifest = json.loads(
    MANIFEST.read_text(encoding="utf-8")
)

actual_hash = sha256(DATASET.read_bytes())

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
assert df["projectID"].nunique() == 88

log(f"Records : {len(df)}")
log(f"Projects: {df['projectID'].nunique()}")
log("Provenance checksum: PASS")

# ============================================================
# 2. DEFINE ANALYTICAL POPULATIONS
# ============================================================

df["quality_assessed"] = df[
    QUALITY_COLUMNS
].isin(["0", "1"]).all(axis=1)

df["non_requirement"] = (
    df["requirementType"].eq("NRQ")
)

df["pilot"] = df["pilotFlag"].eq("1")

df["quality_bearing"] = (
    df["hasQualityProperty"].eq("1")
)

df["product_quality"] = (
    df["subCharacteristic"]
    .str.strip()
    .ne("")
)

df["quality_in_use"] = (
    df["characteristic"]
    .apply(split_labels)
    .apply(lambda labels: "Quality-in-use" in labels)
)

df["non_conformance"] = np.where(
    df["quality_assessed"],
    df["isConforming"].eq("0").astype(int),
    np.nan
)

df["non_singularity"] = np.where(
    df["quality_assessed"],
    df["isAtomic"].eq("0").astype(int),
    np.nan
)

df["ambiguity"] = np.where(
    df["quality_assessed"],
    df["isAmbiguous"].eq("1").astype(int),
    np.nan
)

df["word_count"] = (
    df["requirementText"].str.split().str.len()
)

PARSED = {
    family: df[family].apply(split_labels)
    for family in FAMILIES
}

POPULATIONS = {
    "all_entries": pd.Series(True, index=df.index),

    "quality_assessed":
        df["quality_assessed"],

    "quality_assessed_nonpilot":
        df["quality_assessed"] & ~df["pilot"],

    "quality_bearing":
        df["quality_bearing"],

    "product_quality":
        df["product_quality"],

    "product_quality_nonpilot":
        df["product_quality"] & ~df["pilot"]
}

# ============================================================
# 3. PROJECT SIZE AND CONCENTRATION
# ============================================================

log("\n2. PROJECT SIZE AND CONCENTRATION")
log("-" * 80)

population_summary = []
population_project_support = []

for name, mask in POPULATIONS.items():

    subset = df.loc[mask]

    counts = subset["projectID"].value_counts()

    shares = counts / counts.sum()

    hhi = float((shares ** 2).sum())

    result = {
        "population": name,
        "records": len(subset),
        "projects": len(counts),
        "minimum_project_size": int(counts.min()),
        "maximum_project_size": int(counts.max()),
        "mean_project_size": counts.mean(),
        "median_project_size": counts.median(),
        "std_project_size": counts.std(),
        "largest_project": counts.index[0],
        "largest_project_share_pct": 100 * shares.iloc[0],
        "top_5_project_share_pct": 100 * shares.head(5).sum(),
        "top_10_project_share_pct": 100 * shares.head(10).sum(),
        "projects_below_5_records": int(counts.lt(5).sum()),
        "projects_below_10_records": int(counts.lt(10).sum()),
        "projects_below_20_records": int(counts.lt(20).sum()),
        "projects_at_least_30_records": int(counts.ge(30).sum()),
        "gini_coefficient": gini(counts),
        "herfindahl_index": hhi,
        "effective_project_count": 1 / hhi
    }

    population_summary.append(result)

    for project, count in counts.items():

        population_project_support.append({
            "population": name,
            "projectID": project,
            "records": int(count),
            "population_share_pct": pct(
                count, len(subset)
            )
        })

    log(f"\nPopulation: {name}")
    log(f"Records              : {len(subset)}")
    log(f"Projects             : {len(counts)}")
    log(f"Minimum project size : {counts.min()}")
    log(f"Median project size  : {counts.median():.2f}")
    log(f"Maximum project size : {counts.max()}")

    log(
        f"Largest project share: "
        f"{result['largest_project_share_pct']:.2f}%"
    )

    log(
        f"Top 5 project share  : "
        f"{result['top_5_project_share_pct']:.2f}%"
    )

    log(
        f"Projects below 10    : "
        f"{result['projects_below_10_records']}"
    )

    log(
        f"Gini coefficient     : "
        f"{result['gini_coefficient']:.4f}"
    )

    log(
        f"Effective projects    : "
        f"{result['effective_project_count']:.2f}"
    )

# ============================================================
# 4. INDIVIDUAL PROJECT PROFILES
# ============================================================

log("\n3. INDIVIDUAL PROJECT PROFILES")
log("-" * 80)

project_profiles = []

for project_id, group in df.groupby("projectID"):

    result = {
        "projectID": project_id,
        "records": len(group),
        "dataset_share_pct": pct(len(group), len(df)),
        "actual_requirements": int(
            (~group["non_requirement"]).sum()
        ),
        "non_requirements": int(
            group["non_requirement"].sum()
        ),
        "pilot_records": int(group["pilot"].sum()),
        "nonpilot_records": int((~group["pilot"]).sum()),
        "quality_assessed_records": int(
            group["quality_assessed"].sum()
        ),
        "quality_bearing_records": int(
            group["quality_bearing"].sum()
        ),
        "product_quality_records": int(
            group["product_quality"].sum()
        ),
        "quality_in_use_records": int(
            group["quality_in_use"].sum()
        ),
        "mean_words": group["word_count"].mean(),
        "median_words": group["word_count"].median()
    }

    for family in FAMILIES:

        sets = PARSED[family].loc[group.index]

        labels = set().union(*sets)

        result[f"{family}_active_labels"] = len(labels)

        result[f"{family}_multilabel_records"] = int(
            sets.apply(len).gt(1).sum()
        )

    for defect in DEFECTS:

        valid = group[defect].dropna()

        positive = int(valid.eq(1).sum())
        negative = int(valid.eq(0).sum())

        result[f"{defect}_positive"] = positive
        result[f"{defect}_negative"] = negative

        result[f"{defect}_pct"] = pct(
            positive, len(valid)
        )

    project_profiles.append(result)

project_df = pd.DataFrame(
    project_profiles
).sort_values("records", ascending=False)

log("\nTen largest projects:")

log(
    project_df[
        [
            "projectID",
            "records",
            "pilot_records",
            "quality_assessed_records",
            "product_quality_records",
            "characteristic_active_labels",
            "subCharacteristic_active_labels"
        ]
    ].head(10).to_string(index=False)
)

log(
    "\nProjects with no product-quality records: "
    f"{project_df['product_quality_records'].eq(0).sum()}"
)

log(
    "Projects containing pilot records: "
    f"{project_df['pilot_records'].gt(0).sum()}"
)

log(
    "Projects containing only pilot records: "
    f"{project_df['nonpilot_records'].eq(0).sum()}"
)

# ============================================================
# 5. CLASSIFICATION LABEL SUPPORT ACROSS PROJECTS
# ============================================================

log("\n4. PROJECT-LEVEL LABEL COVERAGE")
log("-" * 80)

label_project_results = []
label_coverage_summary = []

for family in FAMILIES:

    labels = sorted(
        set().union(*PARSED[family])
    )

    for population_name in [
        "all_entries",
        "quality_assessed_nonpilot",
        "product_quality",
        "product_quality_nonpilot"
    ]:

        population_mask = POPULATIONS[population_name]

        family_results = []

        for label in labels:

            label_mask = PARSED[family].apply(
                lambda values: label in values
            )

            subset = df.loc[
                population_mask & label_mask
            ]

            counts = subset["projectID"].value_counts()

            support = len(subset)

            shares = (
                counts / support
                if support else counts.astype(float)
            )

            hhi = (
                float((shares ** 2).sum())
                if support else np.nan
            )

            record = {
                "family": family,
                "population": population_name,
                "label": label,
                "support": support,
                "supporting_projects": len(counts),
                "largest_project_share_pct": (
                    100 * shares.iloc[0]
                    if support else np.nan
                ),
                "projects_with_at_least_5_examples": int(
                    counts.ge(5).sum()
                ),
                "effective_supporting_projects": (
                    1 / hhi if support else np.nan
                )
            }

            label_project_results.append(record)
            family_results.append(record)

        active = [
            item for item in family_results
            if item["support"] > 0
        ]

        result = {
            "family": family,
            "population": population_name,
            "active_labels": len(active),
            "zero_support_labels": (
                len(family_results) - len(active)
            ),
            "labels_in_one_project": sum(
                item["supporting_projects"] == 1
                for item in active
            ),
            "labels_below_5_projects": sum(
                item["supporting_projects"] < 5
                for item in active
            ),
            "labels_with_support_ge_30_and_projects_ge_5": sum(
                item["support"] >= 30
                and item["supporting_projects"] >= 5
                for item in active
            )
        }

        label_coverage_summary.append(result)

coverage_df = pd.DataFrame(
    label_coverage_summary
)

log(
    coverage_df.loc[
        coverage_df["family"].isin([
            "characteristic",
            "subCharacteristic"
        ])
    ].to_string(index=False)
)

# ============================================================
# 6. PROJECT-LEVEL DEFECT SUPPORT BY POPULATION
# ============================================================

log("\n5. PROJECT-LEVEL DEFECT SUPPORT")
log("-" * 80)

defect_project_results = []
defect_population_summary = []

for name, population_mask in POPULATIONS.items():

    subset = df.loc[
        population_mask & df["quality_assessed"]
    ]

    for defect in DEFECTS:

        records = []

        for project_id, group in subset.groupby(
            "projectID"
        ):

            positive = int(group[defect].eq(1).sum())
            negative = int(group[defect].eq(0).sum())

            record = {
                "population": name,
                "projectID": project_id,
                "defect": defect,
                "records": len(group),
                "positive_records": positive,
                "negative_records": negative,
                "positive_pct": pct(
                    positive, len(group)
                )
            }

            records.append(record)
            defect_project_results.append(record)

        project_support = pd.DataFrame(records)

        positive = project_support["positive_records"]
        negative = project_support["negative_records"]

        defect_population_summary.append({
            "population": name,
            "defect": defect,
            "records": len(subset),
            "positive_records": int(positive.sum()),
            "negative_records": int(negative.sum()),
            "positive_projects": int(positive.gt(0).sum()),
            "negative_projects": int(negative.gt(0).sum()),
            "mixed_projects": int(
                ((positive > 0) & (negative > 0)).sum()
            ),
            "projects_with_5_per_class": int(
                ((positive >= 5) & (negative >= 5)).sum()
            )
        })

defect_summary_df = pd.DataFrame(
    defect_population_summary
)

log(
    defect_summary_df.loc[
        defect_summary_df["population"].isin([
            "quality_assessed",
            "product_quality",
            "product_quality_nonpilot"
        ])
    ].to_string(index=False)
)

# ============================================================
# 7. ORIGINAL ANNOTATION PROVENANCE
# ============================================================

log("\n6. ORIGINAL ANNOTATION PROVENANCE")
log("-" * 80)

original_bytes = read_archive_member(
    "outputs/intra_rater_reliability/inputs/"
    "original_rater_annotations.csv"
)

original = pd.read_csv(
    BytesIO(original_bytes),
    encoding="utf-8-sig",
    dtype=str,
    keep_default_na=False,
    na_filter=False
)

assert original["RequirementID"].is_unique

original = original.set_index("RequirementID")

released = df.set_index("requirementID")

common_ids = released.index.intersection(
    original.index
)

original = original.loc[common_ids]
released = released.loc[common_ids]

assert original["ProjectID"].eq(
    released["projectID"]
).all()

log(f"Matched records: {len(common_ids)}")

log(
    "Original annotation source SHA-256: "
    f"{sha256(original_bytes)}"
)

provenance = pd.DataFrame(
    index=common_ids
)

provenance["projectID"] = released["projectID"]
provenance["pilotFlag"] = released["pilotFlag"]

provenance["product_quality"] = (
    released["product_quality"]
)

provenance["text_changed"] = (
    original["RequirementText"]
    .ne(released["requirementText"])
)

RATER_COLUMNS = {
    "isConforming": (
        "isConforming",
        "Rater2isConforming"
    ),
    "isAtomic": (
        "Rater1isAtomic",
        "Rater2isAtomic"
    ),
    "isAmbiguous": (
        "Rater1isAmbiguous",
        "Rater2isAmbiguous"
    ),
    "hasQualityProperty": (
        "Rater1hasQualityProperties",
        "Rater2hasQualityProperties"
    )
}

for variable, (column_a, column_b) in RATER_COLUMNS.items():

    a = original[column_a]
    b = original[column_b]
    final = released[variable]

    valid = (
        a.isin(["0", "1"])
        & b.isin(["0", "1"])
        & final.isin(["0", "1"])
    )

    consensus = a.eq(b)

    provenance[f"{variable}_applicable"] = valid

    provenance[f"{variable}_original_disagreement"] = (
        valid & ~consensus
    )

    provenance[f"{variable}_consensus_revised"] = (
        valid & consensus & final.ne(a)
    )

    provenance[f"{variable}_agrees_both"] = (
        valid & consensus & final.eq(a)
    )

    provenance[f"{variable}_0_to_1_revision"] = (
        valid & consensus & a.eq("0") & final.eq("1")
    )

    provenance[f"{variable}_1_to_0_revision"] = (
        valid & consensus & a.eq("1") & final.eq("0")
    )

# ============================================================
# 8. PROJECT-LEVEL ANNOTATION REVISION ANALYSIS
# ============================================================

log("\n7. PROJECT-LEVEL ANNOTATION REVISIONS")
log("-" * 80)

revision_results = []
revision_project_results = []

revision_scopes = {
    "all_applicable": pd.Series(
        True, index=provenance.index
    ),

    "nonpilot":
        provenance["pilotFlag"].eq("0"),

    "exact_text_unchanged":
        ~provenance["text_changed"],

    "text_changed":
        provenance["text_changed"],

    "product_quality":
        provenance["product_quality"]
}

for variable in RATER_COLUMNS:

    applicable_col = f"{variable}_applicable"
    disagree_col = f"{variable}_original_disagreement"
    revision_col = f"{variable}_consensus_revised"

    log(f"\nVariable: {variable}")

    for scope, scope_mask in revision_scopes.items():

        valid = (
            scope_mask
            & provenance[applicable_col]
        )

        subset = provenance.loc[valid]

        original_disagreements = int(
            subset[disagree_col].sum()
        )

        consensus_count = (
            len(subset) - original_disagreements
        )

        revisions = int(
            subset[revision_col].sum()
        )

        result = {
            "variable": variable,
            "scope": scope,
            "applicable_records": len(subset),
            "original_consensus_records": consensus_count,
            "original_disagreement_records": (
                original_disagreements
            ),
            "consensus_revised_records": revisions,
            "consensus_revision_pct": pct(
                revisions, consensus_count
            ),
            "revision_0_to_1": int(
                subset[
                    f"{variable}_0_to_1_revision"
                ].sum()
            ),
            "revision_1_to_0": int(
                subset[
                    f"{variable}_1_to_0_revision"
                ].sum()
            ),
            "affected_projects": subset.loc[
                subset[revision_col],
                "projectID"
            ].nunique()
        }

        revision_results.append(result)

        log(
            f"  {scope:23s} | "
            f"N={len(subset):4d} | "
            f"consensus={consensus_count:4d} | "
            f"revised={revisions:4d} | "
            f"rate={result['consensus_revision_pct']:.2f}%"
        )

    valid_subset = provenance.loc[
        provenance[applicable_col]
    ]

    for project_id, group in valid_subset.groupby(
        "projectID"
    ):

        consensus_count = (
            len(group) - int(group[disagree_col].sum())
        )

        revisions = int(
            group[revision_col].sum()
        )

        revision_project_results.append({
            "variable": variable,
            "projectID": project_id,
            "applicable_records": len(group),
            "original_consensus_records": consensus_count,
            "consensus_revised_records": revisions,
            "consensus_revision_pct": pct(
                revisions, consensus_count
            ),
            "text_changed_records": int(
                group["text_changed"].sum()
            )
        })

revision_df = pd.DataFrame(
    revision_results
)

revision_project_df = pd.DataFrame(
    revision_project_results
)

log("\nHighest singularity revision counts by project:")

log(
    revision_project_df.loc[
        revision_project_df["variable"].eq("isAtomic")
    ].sort_values(
        "consensus_revised_records",
        ascending=False
    ).head(10).to_string(index=False)
)

text_version_summary = (
    provenance.groupby("projectID")
    .agg(
        records=("text_changed", "size"),
        text_changed_records=("text_changed", "sum")
    )
    .reset_index()
)

text_version_summary["text_changed_pct"] = (
    100
    * text_version_summary["text_changed_records"]
    / text_version_summary["records"]
)

log(
    "\nProjects with text-version changes: "
    f"{text_version_summary['text_changed_records'].gt(0).sum()}"
)

log(
    "Total text-version changes: "
    f"{provenance['text_changed'].sum()}"
)

# ============================================================
# 9. PROJECT IDENTIFIER AND SOURCE PROVENANCE
# ============================================================

log("\n8. SOURCE PROVENANCE LIMITATIONS")
log("-" * 80)

source_like_columns = [
    column for column in df.columns
    if any(
        token in column.lower()
        for token in [
            "source",
            "domain",
            "industry",
            "organization",
            "projectname"
        ]
    )
]

log(f"Explicit source/domain columns: {source_like_columns}")

log(
    "Project IDs are available, but project domain "
    "and organization identities are not inferred."
)

log(
    "Original annotation matching confirms ID-level "
    "provenance, not complete text or label equivalence."
)

# ============================================================
# 10. GENERATE FIGURES
# ============================================================

log("\n9. GENERATE FIGURES")
log("-" * 80)

# Figure 1: Project size distribution

fig, ax = plt.subplots(figsize=(14, 5))

ax.bar(
    range(len(project_df)),
    project_df["records"]
)

ax.set_xlabel("Projects ordered by dataset size")
ax.set_ylabel("Number of entries")
ax.set_title("08 | Project size distribution")

save_figure(
    fig,
    "08_project_size_distribution.png"
)

# Figure 2: Product-quality support across projects

product_sorted = project_df.sort_values(
    "product_quality_records",
    ascending=False
)

fig, ax = plt.subplots(figsize=(14, 5))

ax.bar(
    range(len(product_sorted)),
    product_sorted["product_quality_records"]
)

ax.set_xlabel("Projects ordered by product-quality support")
ax.set_ylabel("Product-quality requirements")

ax.set_title(
    "08 | Product-quality population across projects"
)

save_figure(
    fig,
    "08_product_quality_project_support.png"
)

# Figure 3: Project concentration (Lorenz curves)

fig, ax = plt.subplots(figsize=(8, 6))

for name in [
    "all_entries",
    "quality_assessed",
    "product_quality",
    "product_quality_nonpilot"
]:

    counts = (
        df.loc[POPULATIONS[name], "projectID"]
        .value_counts()
        .sort_values()
        .to_numpy()
    )

    cumulative = np.insert(
        np.cumsum(counts) / counts.sum(),
        0,
        0
    )

    project_fraction = np.linspace(
        0, 1, len(cumulative)
    )

    ax.plot(
        project_fraction,
        cumulative,
        label=name
    )

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Equal distribution"
)

ax.set_xlabel("Cumulative fraction of represented projects")
ax.set_ylabel("Cumulative fraction of requirements")
ax.set_title("08 | Project concentration")
ax.legend(fontsize=8)

save_figure(
    fig,
    "08_project_concentration_lorenz_curves.png"
)

# Figure 4: Original consensus revisions

plot_df = revision_df.loc[
    revision_df["scope"].eq("all_applicable")
]

fig, ax = plt.subplots(figsize=(10, 5))

bars = ax.bar(
    plot_df["variable"],
    plot_df["consensus_revision_pct"]
)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=4
)

ax.set_ylabel("Original consensus revisions (%)")

ax.set_title(
    "08 | Released labels differing from original consensus"
)

ax.tick_params(axis="x", rotation=15)

ax.set_ylim(
    0,
    max(1, plot_df["consensus_revision_pct"].max() * 1.2)
)

save_figure(
    fig,
    "08_original_consensus_revision_rates.png"
)

# Figure 5: Product-quality defect support

plot_df = defect_summary_df.loc[
    defect_summary_df["population"].eq(
        "product_quality_nonpilot"
    )
]

fig, ax = plt.subplots(figsize=(9, 5))

positions = np.arange(len(plot_df))
width = 0.35

ax.bar(
    positions - width / 2,
    plot_df["positive_projects"],
    width,
    label="Positive projects"
)

ax.bar(
    positions + width / 2,
    plot_df["negative_projects"],
    width,
    label="Negative projects"
)

ax.set_xticks(
    positions,
    plot_df["defect"]
)

ax.set_ylabel("Supporting projects")

ax.set_title(
    "08 | Non-pilot product-quality defect support"
)

ax.legend()

save_figure(
    fig,
    "08_product_quality_defect_project_support.png"
)

# ============================================================
# 11. SAVE OUTPUTS
# ============================================================

tables = {
    "08_population_project_summary.csv":
        population_summary,

    "08_population_project_support.csv":
        population_project_support,

    "08_individual_project_profiles.csv":
        project_df,

    "08_label_project_concentration.csv":
        label_project_results,

    "08_label_project_coverage_summary.csv":
        coverage_df,

    "08_defect_project_support.csv":
        defect_project_results,

    "08_defect_population_summary.csv":
        defect_summary_df,

    "08_annotation_revision_summary.csv":
        revision_df,

    "08_project_annotation_revisions.csv":
        revision_project_df,

    "08_project_text_version_summary.csv":
        text_version_summary,

    "08_requirement_provenance_profile.csv":
        provenance.rename_axis(
            "requirementID"
        ).reset_index()
}

for filename, records in tables.items():
    save_table(filename, records)

# ============================================================
# 12. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("08 | FINAL PROJECT DISTRIBUTION SUMMARY")
log("=" * 80)

summary_df = pd.DataFrame(
    population_summary
)

log(
    summary_df[
        [
            "population",
            "records",
            "projects",
            "median_project_size",
            "maximum_project_size",
            "largest_project_share_pct",
            "gini_coefficient",
            "effective_project_count"
        ]
    ].round(4).to_string(index=False)
)

log("\nANNOTATION CONSENSUS REVISION SUMMARY")

log(
    revision_df.loc[
        revision_df["scope"].eq("all_applicable"),
        [
            "variable",
            "original_consensus_records",
            "consensus_revised_records",
            "consensus_revision_pct",
            "affected_projects"
        ]
    ].round(4).to_string(index=False)
)

log("\nProject-disjoint partition approval: PENDING")
log("Annotation revision rationale      : UNVERIFIED")
log("Codebook version identity          : UNVERIFIED")
log("Cross-dataset provenance           : NOT VERIFIED")
log("Dataset modeling approval          : PENDING")
log("Original dataset modified          : NO")
log("Records removed                    : 0")
log("Model training                     : NO")

report_path = (
    REPORT_DIR /
    "08_project_distribution_provenance_report.txt"
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED + [report_path]:
    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("08 | PROJECT DISTRIBUTION AND PROVENANCE ANALYSIS COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
