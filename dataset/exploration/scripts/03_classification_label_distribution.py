from pathlib import Path
from collections import Counter
from datetime import datetime
import hashlib
import json

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# ============================================================
# 03 | CLASSIFICATION LABEL DISTRIBUTION AND SUPPORT ANALYSIS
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
LABEL_SUPPORT = []
FAMILY_SUMMARY = []
COMBINATION_DISTRIBUTION = []
CARDINALITY_DISTRIBUTION = []
PROJECT_SUPPORT = []
REVIEW_RECORDS = []

FAMILIES = {
    "_OriginalClass_": "Original classification",
    "requirementType": "Requirement type",
    "constraintCategory": "Constraint category",
    "characteristic": "Quality characteristic",
    "subCharacteristic": "Quality sub-characteristic"
}

RARE_THRESHOLDS = [10, 20, 30, 50, 100]


def log(message=""):
    print(message)
    REPORT.append(str(message))


def pct(count, total):

    return round(
        100 * count / total, 4
    ) if total else 0.0


def split_labels(value):

    if not value.strip():
        return []

    return [
        token.strip()
        for token in value.split(";")
        if token.strip()
    ]


def save_table(filename, records):

    path = TABLE_DIR / filename

    pd.DataFrame(records).to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    return path


log("=" * 80)
log("03 | CLASSIFICATION LABEL DISTRIBUTION AND SUPPORT ANALYSIS")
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

if len(df) != 3650:

    raise ValueError(
        f"Unexpected dataset size: {len(df)}"
    )

for column in FAMILIES:

    if column not in df.columns:

        raise ValueError(
            f"Missing required column: {column}"
        )

N = len(df)

log(f"Dataset : {DATASET.name}")
log(f"Records : {N}")
log(f"Projects: {df['projectID'].nunique()}")
log("Provenance checksum: PASS")


# ============================================================
# 2. ANALYZE EACH CLASSIFICATION FAMILY
# ============================================================

for column, family_name in FAMILIES.items():

    log("\n" + "=" * 80)
    log(f"CLASSIFICATION FAMILY: {family_name.upper()}")
    log("=" * 80)

    parsed = df[column].apply(split_labels)

    unique_labels = parsed.apply(
        lambda values: sorted(set(values))
    )

    cardinality = unique_labels.apply(len)

    labeled_mask = cardinality.gt(0)

    labeled_count = int(labeled_mask.sum())
    blank_count = N - labeled_count

    single_count = int(cardinality.eq(1).sum())
    multi_count = int(cardinality.gt(1).sum())

    total_assignments = int(cardinality.sum())

    label_counts = Counter()

    for labels in unique_labels:

        label_counts.update(labels)

    active_labels = len(label_counts)

    combinations = Counter(
        "; ".join(labels)
        for labels in unique_labels
        if labels
    )

    raw_combinations = df.loc[
        df[column].str.strip().ne(""),
        column
    ].nunique()

    minimum_support = (
        min(label_counts.values())
        if label_counts else 0
    )

    maximum_support = (
        max(label_counts.values())
        if label_counts else 0
    )

    imbalance_ratio = (
        maximum_support / minimum_support
        if minimum_support else 0
    )

    mean_cardinality = (
        total_assignments / labeled_count
        if labeled_count else 0
    )

    label_density = (
        mean_cardinality / active_labels
        if active_labels else 0
    )

    log(f"\nColumn                : {column}")
    log(f"Labeled records       : {labeled_count}")
    log(f"Blank records         : {blank_count}")
    log(f"Active labels         : {active_labels}")
    log(f"Raw combinations      : {raw_combinations}")
    log(f"Canonical combinations: {len(combinations)}")
    log(f"Single-label records  : {single_count}")
    log(f"Multi-label records   : {multi_count}")

    log(
        "Multi-label percentage: "
        f"{pct(multi_count, labeled_count):.4f}%"
    )

    log(f"Total label assignments: {total_assignments}")
    log(f"Mean label cardinality : {mean_cardinality:.4f}")
    log(f"Label density          : {label_density:.6f}")
    log(f"Maximum cardinality    : {cardinality.max()}")
    log(f"Minimum label support  : {minimum_support}")
    log(f"Maximum label support  : {maximum_support}")
    log(f"Imbalance ratio        : {imbalance_ratio:.4f}")


    # ========================================================
    # 3. INDIVIDUAL LABEL AND PROJECT SUPPORT
    # ========================================================

    log("\nINDIVIDUAL LABEL DISTRIBUTION")
    log("-" * 80)

    family_support = []

    for label, count in label_counts.most_common():

        mask = unique_labels.apply(
            lambda labels: label in labels
        )

        subset = df.loc[mask]

        project_counts = subset[
            "projectID"
        ].value_counts()

        project_count = len(project_counts)

        dominant_project = project_counts.index[0]

        dominant_project_count = int(
            project_counts.iloc[0]
        )

        dominant_project_share = pct(
            dominant_project_count,
            count
        )

        pilot_count = int(
            subset["pilotFlag"].eq("1").sum()
        )

        nonpilot_count = int(
            subset["pilotFlag"].eq("0").sum()
        )

        record = {
            "family": column,
            "family_name": family_name,
            "label": label,
            "support": count,
            "pct_all_records": pct(count, N),
            "pct_labeled_records": pct(
                count, labeled_count
            ),
            "pct_label_assignments": pct(
                count, total_assignments
            ),
            "supporting_projects": project_count,
            "dominant_project": dominant_project,
            "dominant_project_count": (
                dominant_project_count
            ),
            "dominant_project_share_pct": (
                dominant_project_share
            ),
            "pilot_support": pilot_count,
            "nonpilot_support": nonpilot_count,
            "support_below_30": count < 30,
            "projects_below_5": project_count < 5
        }

        LABEL_SUPPORT.append(record)
        family_support.append(record)

        for project, project_support in (
            project_counts.items()
        ):

            PROJECT_SUPPORT.append({
                "family": column,
                "label": label,
                "projectID": project,
                "support": int(project_support)
            })

    support_df = pd.DataFrame(family_support)

    if not support_df.empty:

        log(
            support_df[
                [
                    "label",
                    "support",
                    "pct_labeled_records",
                    "supporting_projects",
                    "dominant_project_share_pct"
                ]
            ].to_string(index=False)
        )


    # ========================================================
    # 4. RARE-LABEL AND PROJECT-CONCENTRATION ANALYSIS
    # ========================================================

    log("\nRARE LABEL ANALYSIS")
    log("-" * 80)

    rare_summary = {}

    for threshold in RARE_THRESHOLDS:

        rare_count = sum(
            count < threshold
            for count in label_counts.values()
        )

        rare_summary[
            f"labels_below_{threshold}"
        ] = rare_count

        log(
            f"Labels with support < {threshold:3d}: "
            f"{rare_count}"
        )

    project_limited = [
        record
        for record in family_support
        if record["supporting_projects"] < 5
    ]

    single_project = [
        record
        for record in family_support
        if record["supporting_projects"] == 1
    ]

    highly_concentrated = [
        record
        for record in family_support
        if record[
            "dominant_project_share_pct"
        ] >= 80
    ]

    log(
        "Labels supported by fewer than 5 projects: "
        f"{len(project_limited)}"
    )

    log(
        "Labels supported by only one project    : "
        f"{len(single_project)}"
    )

    log(
        "Labels concentrated >=80% in one project: "
        f"{len(highly_concentrated)}"
    )

    if project_limited:

        log("\nPROJECT-LIMITED LABELS:")

        for record in project_limited:

            log(
                f"  {record['label']:35s} "
                f"support={record['support']:4d} "
                f"projects={record['supporting_projects']}"
            )


    # ========================================================
    # 5. LABEL CARDINALITY AND COMBINATIONS
    # ========================================================

    log("\nLABEL CARDINALITY DISTRIBUTION")
    log("-" * 80)

    for size, count in (
        cardinality.value_counts()
        .sort_index()
        .items()
    ):

        CARDINALITY_DISTRIBUTION.append({
            "family": column,
            "cardinality": int(size),
            "records": int(count),
            "pct_all_records": pct(count, N)
        })

        log(
            f"Labels per record={size}: "
            f"{count} records"
        )

    for combination, count in (
        combinations.most_common()
    ):

        COMBINATION_DISTRIBUTION.append({
            "family": column,
            "label_combination": combination,
            "support": count,
            "pct_labeled_records": pct(
                count, labeled_count
            )
        })

    log("\nMost frequent label combinations:")

    for combination, count in (
        combinations.most_common(10)
    ):

        log(f"  {combination:45s}: {count}")


    # ========================================================
    # 6. TOKENIZATION REVIEW
    # ========================================================

    duplicate_token_records = 0
    empty_token_records = 0

    for index, values in parsed.items():

        raw_value = df.at[index, column]

        reasons = []

        if len(values) != len(set(values)):

            duplicate_token_records += 1

            reasons.append(
                "DUPLICATE_LABEL_TOKEN"
            )

        if raw_value.strip() and any(
            not token.strip()
            for token in raw_value.split(";")
        ):

            empty_token_records += 1

            reasons.append(
                "EMPTY_LABEL_TOKEN"
            )

        for reason in reasons:

            REVIEW_RECORDS.append({
                "family": column,
                "requirementID": df.at[
                    index, "requirementID"
                ],
                "projectID": df.at[
                    index, "projectID"
                ],
                "observed_value": raw_value,
                "review_reason": reason
            })

    log(
        "\nDuplicate label-token records: "
        f"{duplicate_token_records}"
    )

    log(
        "Empty label-token records    : "
        f"{empty_token_records}"
    )


    # ========================================================
    # 7. FAMILY SUMMARY
    # ========================================================

    FAMILY_SUMMARY.append({
        "family": column,
        "family_name": family_name,
        "total_records": N,
        "labeled_records": labeled_count,
        "blank_records": blank_count,
        "active_labels": active_labels,
        "raw_combinations": raw_combinations,
        "canonical_combinations": len(combinations),
        "single_label_records": single_count,
        "multi_label_records": multi_count,
        "multi_label_pct": pct(
            multi_count, labeled_count
        ),
        "total_label_assignments": total_assignments,
        "mean_label_cardinality": mean_cardinality,
        "label_density": label_density,
        "maximum_cardinality": int(
            cardinality.max()
        ),
        "minimum_support": minimum_support,
        "maximum_support": maximum_support,
        "imbalance_ratio": imbalance_ratio,
        "labels_below_5_projects": len(
            project_limited
        ),
        "single_project_labels": len(
            single_project
        ),
        "highly_concentrated_labels": len(
            highly_concentrated
        ),
        "duplicate_token_records": (
            duplicate_token_records
        ),
        "empty_token_records": (
            empty_token_records
        ),
        **rare_summary
    })


    # ========================================================
    # 8. GENERATE CLASS DISTRIBUTION FIGURES
    # ========================================================

    if not support_df.empty:

        plot_df = support_df.sort_values(
            "support",
            ascending=True
        )

        figure_height = max(
            4,
            0.34 * len(plot_df) + 1.8
        )

        fig, ax = plt.subplots(
            figsize=(12, figure_height)
        )

        bars = ax.barh(
            plot_df["label"],
            plot_df["support"],
            color="#426B91"
        )

        ax.bar_label(
            bars,
            padding=4,
            fontsize=8
        )

        ax.set_xlabel("Number of requirements")

        ax.set_ylabel("Classification label")

        ax.set_title(
            f"03 | {family_name} distribution"
        )

        ax.set_xlim(
            0,
            maximum_support * 1.18
        )

        ax.grid(
            axis="x",
            alpha=0.25
        )

        fig.tight_layout()

        figure_path = (
            FIGURE_DIR /
            f"03_{column}_label_distribution.png"
        )

        fig.savefig(
            figure_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        log(
            f"\nFigure saved: {figure_path.name}"
        )


# ============================================================
# 9. SPECIAL QUALITY LABEL REVIEW
# ============================================================

log("\n" + "=" * 80)
log("SPECIAL QUALITY LABEL REVIEW")
log("=" * 80)

for index, row in df.iterrows():

    parents = split_labels(
        row["characteristic"]
    )

    if "Quality-in-use" in parents:

        REVIEW_RECORDS.append({
            "family": "characteristic",
            "requirementID": row["requirementID"],
            "projectID": row["projectID"],
            "observed_value": row["characteristic"],
            "review_reason": (
                "QUALITY_IN_USE_TAXONOMY_REVIEW"
            )
        })

    if (
        row["hasQualityProperty"] == "1"
        and not row["subCharacteristic"].strip()
    ):

        REVIEW_RECORDS.append({
            "family": "subCharacteristic",
            "requirementID": row["requirementID"],
            "projectID": row["projectID"],
            "observed_value": row["characteristic"],
            "review_reason": (
                "QUALITY_PRESENT_CHILD_UNSPECIFIED"
            )
        })

review_df = pd.DataFrame(
    REVIEW_RECORDS,
    columns=[
        "family",
        "requirementID",
        "projectID",
        "observed_value",
        "review_reason"
    ]
)

if not review_df.empty:

    log(review_df.to_string(index=False))

else:

    log("No records flagged.")

log(
    "\nThese records require codebook verification. "
    "They are not automatically annotation errors."
)


# ============================================================
# 10. SAVE OUTPUTS
# ============================================================

paths = []

paths.append(save_table(
    "03_individual_label_support.csv",
    LABEL_SUPPORT
))

paths.append(save_table(
    "03_classification_family_summary.csv",
    FAMILY_SUMMARY
))

paths.append(save_table(
    "03_label_combination_distribution.csv",
    COMBINATION_DISTRIBUTION
))

paths.append(save_table(
    "03_label_cardinality_distribution.csv",
    CARDINALITY_DISTRIBUTION
))

paths.append(save_table(
    "03_label_project_support.csv",
    PROJECT_SUPPORT
))

review_path = (
    TABLE_DIR / "03_label_review_records.csv"
)

review_df.to_csv(
    review_path,
    index=False,
    encoding="utf-8"
)

paths.append(review_path)


# ============================================================
# 11. FINAL COMPARATIVE SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("FINAL CLASSIFICATION FAMILY COMPARISON")
log("=" * 80)

summary_df = pd.DataFrame(
    FAMILY_SUMMARY
)

display_columns = [
    "family",
    "labeled_records",
    "active_labels",
    "multi_label_records",
    "multi_label_pct",
    "mean_label_cardinality",
    "minimum_support",
    "maximum_support",
    "imbalance_ratio",
    "labels_below_30",
    "labels_below_5_projects",
    "single_project_labels"
]

log(
    summary_df[display_columns]
    .round(4)
    .to_string(index=False)
)

log(
    "\nSupport thresholds are descriptive indicators, "
    "not final class exclusion rules."
)

log(f"\nClassification families: {len(FAMILIES)}")
log(f"Review events          : {len(REVIEW_RECORDS)}")
log("Labels removed         : 0")
log("Records removed        : 0")
log("Dataset modified       : NO")
log("Model training         : NO")
log("Taxonomy approval      : PENDING")
log("Modeling approval      : PENDING")

report_path = (
    REPORT_DIR /
    "03_classification_label_distribution_report.txt"
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in paths + [report_path]:

    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("03 | CLASSIFICATION LABEL DISTRIBUTION COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
