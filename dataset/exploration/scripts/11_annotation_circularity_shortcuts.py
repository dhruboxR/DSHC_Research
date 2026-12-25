from pathlib import Path
from datetime import datetime
import hashlib
import json
import re

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# ============================================================
# 11 | ANNOTATION CIRCULARITY AND SHORTCUT ANALYSIS
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
OUTPUT = ROOT / "dataset/exploration/outputs"

DATASET = OUTPUT / "validated/Promise++_utf8_candidate.csv"
MANIFEST = OUTPUT / "validated/01C_dataset_provenance_manifest.json"

CODEBOOK = OUTPUT / "tables/05_original_annotation_codebook.csv"
PROVENANCE = OUTPUT / "tables/08_requirement_provenance_profile.csv"

REPORT_DIR = OUTPUT / "reports"
TABLE_DIR = OUTPUT / "tables"
FIGURE_DIR = OUTPUT / "figures"

for directory in [REPORT_DIR, TABLE_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

REPORT = []
SAVED = []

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

DEFECT_SOURCE = {
    "non_conformance": "isConforming",
    "non_singularity": "isAtomic",
    "ambiguity": "isAmbiguous"
}


def log(message=""):
    print(message)
    REPORT.append(str(message))


def pct(n, total):
    return 100 * n / total if total else np.nan


def ratio(n, total):
    return n / total if total else np.nan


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


def binary_statistics(feature, target):

    a = np.asarray(feature, dtype=bool)
    b = np.asarray(target, dtype=bool)

    if len(a) != len(b):
        raise ValueError("Feature-target length mismatch.")

    tp = int((a & b).sum())
    fp = int((a & ~b).sum())
    fn = int((~a & b).sum())
    tn = int((~a & ~b).sum())

    n = len(a)

    denominator = np.sqrt(
        float(
            (tp + fp)
            * (tn + fn)
            * (tp + fn)
            * (tn + fp)
        )
    )

    phi = (
        (tp * tn - fp * fn) / denominator
        if denominator else np.nan
    )

    sensitivity = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)

    positive_rate = pct(tp, tp + fp)
    negative_rate = pct(fn, fn + tn)

    return {
        "records": n,
        "feature_positive": tp + fp,
        "feature_negative": fn + tn,
        "target_positive": tp + fn,
        "target_negative": fp + tn,
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "feature_positive_defect_pct": positive_rate,
        "feature_negative_defect_pct": negative_rate,
        "prevalence_difference_pp": (
            positive_rate - negative_rate
        ),
        "phi": phi,
        "precision": ratio(tp, tp + fp),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": (
            (sensitivity + specificity) / 2
        ),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "accuracy": ratio(tp + tn, n)
    }


log("=" * 80)
log("11 | ANNOTATION CIRCULARITY AND SHORTCUT ANALYSIS")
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

codebook = pd.read_csv(
    CODEBOOK,
    dtype=str,
    keep_default_na=False
)

provenance = pd.read_csv(
    PROVENANCE,
    dtype=str,
    keep_default_na=False
)

assert len(df) == 3650
assert df["requirementID"].is_unique
assert provenance["requirementID"].is_unique

log("\n1. DATASET PROVENANCE")
log("-" * 80)

log(f"Dataset records: {len(df)}")
log(f"Projects       : {df['projectID'].nunique()}")
log("Checksum verification: PASS")

# ============================================================
# 2. ANALYTICAL POPULATIONS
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

quality["pilot"] = quality["pilotFlag"].eq("1")

quality["product_quality"] = (
    quality["subCharacteristic"].str.strip().ne("")
)

quality["word_count"] = (
    quality["requirementText"].str.split().str.len()
)

quality["character_count"] = (
    quality["requirementText"].str.len()
)

for family in [
    "requirementType",
    "constraintCategory",
    "characteristic",
    "subCharacteristic"
]:

    quality[f"{family}_cardinality"] = (
        quality[family]
        .apply(split_labels)
        .apply(len)
    )

POPULATIONS = {
    "quality_assessed": pd.Series(
        True, index=quality.index
    ),

    "quality_assessed_nonpilot":
        ~quality["pilot"],

    "product_quality":
        quality["product_quality"],

    "product_quality_nonpilot": (
        quality["product_quality"]
        & ~quality["pilot"]
    )
}

log("\n2. ANALYTICAL POPULATIONS")
log("-" * 80)

for name, mask in POPULATIONS.items():

    subset = quality.loc[mask]

    log(
        f"{name:35s} | "
        f"records={len(subset):4d} | "
        f"projects={subset['projectID'].nunique():2d}"
    )

# ============================================================
# 3. CODEBOOK RULE AUDIT
# ============================================================

log("\n3. CODEBOOK RULE AUDIT")
log("-" * 80)

RULE_PATTERNS = {
    "CONFORMANCE_SYNTAX": (
        r"conform|mandatory modal|active construction"
    ),
    "SINGULARITY_OBLIGATIONS": (
        r"atomic|singular|independently implementable|"
        r"independently verifiable"
    ),
    "AMBIGUITY_CUES": (
        r"ambigu|vague|subjective|unresolved"
    ),
    "COMPOUND_LABELS": (
        r"compound|multi.label|distinct roles"
    ),
    "QUALITY_GATE": (
        r"quality.property gate|hasQualityProperty"
    ),
    "HIERARCHICAL_DEPENDENCY": (
        r"hierarchy|parent characteristic"
    )
}

rule_evidence = []

for topic, pattern in RULE_PATTERNS.items():

    count = 0

    for index, row in codebook.iterrows():

        evidence = " | ".join([
            row["label_or_rule"],
            row["decision_rule"],
            row["exclusion_or_example"]
        ])

        if not re.search(
            pattern,
            evidence,
            flags=re.IGNORECASE
        ):
            continue

        count += 1

        rule_evidence.append({
            "topic": topic,
            "codebook_row": index + 1,
            "family": row["family"],
            "label_or_rule": row["label_or_rule"],
            "decision_rule": row["decision_rule"],
            "exclusion_or_example": (
                row["exclusion_or_example"]
            ),
            "interpretation_status": "MANUAL_REVIEW"
        })

    log(f"{topic:30s}: {count} matching rules")

# ============================================================
# 4. TEXT-ONLY LINGUISTIC SHORTCUT FEATURES
# ============================================================

log("\n4. TEXT-ONLY LINGUISTIC FEATURES")
log("-" * 80)

texts = quality["requirementText"]

PATTERNS = {
    "contains_shall":
        r"\bshall\b",

    "contains_must":
        r"\bmust\b",

    "contains_mandatory_modal":
        r"\b(?:shall|must)\b",

    "contains_weak_modal":
        r"\b(?:should|may|might|could)\b",

    "contains_will":
        r"\bwill\b",

    "contains_can":
        r"\bcan\b",

    "contains_and":
        r"\band\b",

    "contains_or":
        r"\bor\b",

    "contains_and_or":
        r"\band\s*/\s*or\b",

    "contains_multiple_modal_occurrences":
        r"\b(?:shall|must|should|will)\b",

    "contains_vague_word":
        r"\b(?:easy|easily|appropriate|adequate|"
        r"reasonable|efficient|fast|quickly|"
        r"flexible|sufficient|user.friendly|"
        r"intuitive|acceptable)\b",

    "contains_open_ended_phrase":
        r"\b(?:etc|as needed|as necessary|"
        r"where possible|and so on|"
        r"if required|if necessary)\b",

    "contains_tbd":
        r"\b(?:TBD|TBC|TBA)\b",

    "contains_reference_phrase":
        r"\b(?:as described|as specified|"
        r"refer to|see section|see figure|"
        r"mentioned above|below)\b",

    "contains_condition":
        r"\b(?:if|when|unless|provided that)\b",

    "contains_ability_phrase":
        r"\b(?:be able to|ability to)\b",

    "contains_numeric_value":
        r"\d",

    "contains_measurement_unit":
        r"\b(?:milliseconds?|seconds?|minutes?|"
        r"hours?|kilobytes?|megabytes?|gigabytes?|"
        r"percent|percentage|ms|mb|gb)\b|%",

    "contains_negation":
        r"\b(?:not|never|without|no)\b",

    "contains_parentheses":
        r"[()]",

    "contains_semicolon":
        r";",

    "contains_list_marker":
        r"(?:^|\s)(?:\d+[.)]|[a-zA-Z][)])\s"
}

TEXT_FEATURES = []

for name, pattern in PATTERNS.items():

    if name == "contains_multiple_modal_occurrences":

        quality[name] = (
            texts.str.count(
                pattern,
                flags=re.IGNORECASE
            ).ge(2)
        )

    else:

        quality[name] = texts.str.contains(
            pattern,
            flags=re.IGNORECASE,
            regex=True,
            na=False
        )

    TEXT_FEATURES.append(name)

quality["missing_mandatory_modal"] = (
    ~quality["contains_mandatory_modal"]
)

TEXT_FEATURES.append("missing_mandatory_modal")

for threshold in [10, 20, 30, 50]:

    name = f"word_count_above_{threshold}"

    quality[name] = quality["word_count"].gt(
        threshold
    )

    TEXT_FEATURES.append(name)

for name in TEXT_FEATURES:

    count = int(quality[name].sum())

    log(
        f"{name:42s}: "
        f"{count:4d} ({pct(count, len(quality)):.2f}%)"
    )

log(
    "\nThese features approximate linguistic cues. "
    "They do not fully implement the authors' codebook."
)

# ============================================================
# 5. DESCRIPTIVE SHORTCUT ASSOCIATIONS
# ============================================================

log("\n5. TEXT-ONLY SHORTCUT ASSOCIATIONS")
log("-" * 80)

shortcut_results = []

for population_name, mask in POPULATIONS.items():

    subset = quality.loc[mask]

    for feature in TEXT_FEATURES:

        for defect in DEFECTS:

            stats = binary_statistics(
                subset[feature],
                subset[defect]
            )

            shortcut_results.append({
                "population": population_name,
                "feature": feature,
                "defect": defect,
                "positive_feature_projects": subset.loc[
                    subset[feature], "projectID"
                ].nunique(),
                **stats
            })

shortcut_df = pd.DataFrame(shortcut_results)

for defect in DEFECTS:

    subset = shortcut_df.loc[
        shortcut_df["population"].eq(
            "product_quality_nonpilot"
        )
        & shortcut_df["defect"].eq(defect)
        & shortcut_df["feature_positive"].ge(20)
        & shortcut_df["feature_negative"].ge(20)
    ].copy()

    subset["absolute_phi"] = subset["phi"].abs()

    log(f"\nDefect: {defect}")

    log(
        subset.sort_values(
            "absolute_phi",
            ascending=False
        )[
            [
                "feature",
                "feature_positive",
                "feature_positive_defect_pct",
                "feature_negative_defect_pct",
                "phi",
                "balanced_accuracy"
            ]
        ].head(8).round(4).to_string(index=False)
    )

# ============================================================
# 6. GOLD ANNOTATION DEPENDENCIES
# ============================================================

log("\n6. GOLD ANNOTATION DEPENDENCIES")
log("-" * 80)

quality["compound_type"] = (
    quality["requirementType_cardinality"].gt(1)
)

quality["multiple_constraints"] = (
    quality["constraintCategory_cardinality"].gt(1)
)

quality["multiple_characteristics"] = (
    quality["characteristic_cardinality"].gt(1)
)

quality["multiple_subcharacteristics"] = (
    quality["subCharacteristic_cardinality"].gt(1)
)

quality["quality_gate_positive"] = (
    quality["hasQualityProperty"].eq("1")
)

GOLD_FEATURES = [
    "compound_type",
    "multiple_constraints",
    "multiple_characteristics",
    "multiple_subcharacteristics",
    "quality_gate_positive"
]

gold_results = []

for population_name, mask in POPULATIONS.items():

    subset = quality.loc[mask]

    for feature in GOLD_FEATURES:

        # Restrict multiplicity comparisons to rows
        # where the corresponding label family applies.

        applicable = subset

        cardinality_map = {
            "compound_type":
                "requirementType_cardinality",

            "multiple_constraints":
                "constraintCategory_cardinality",

            "multiple_characteristics":
                "characteristic_cardinality",

            "multiple_subcharacteristics":
                "subCharacteristic_cardinality"
        }

        if feature in cardinality_map:

            applicable = subset.loc[
                subset[cardinality_map[feature]].gt(0)
            ]

        for defect in DEFECTS:

            stats = binary_statistics(
                applicable[feature],
                applicable[defect]
            )

            perfect_implication = (
                stats["feature_positive"] > 0
                and stats["false_positive"] == 0
            )

            gold_results.append({
                "population": population_name,
                "feature": feature,
                "defect": defect,
                "perfect_positive_implication": (
                    perfect_implication
                ),
                "deployment_available": False,
                **stats
            })

gold_df = pd.DataFrame(gold_results)

log(
    gold_df.loc[
        gold_df["population"].eq("quality_assessed")
        & gold_df["defect"].eq("non_singularity"),
        [
            "feature",
            "feature_positive",
            "feature_positive_defect_pct",
            "feature_negative_defect_pct",
            "phi",
            "perfect_positive_implication"
        ]
    ].round(4).to_string(index=False)
)

log(
    "\nGold classification labels are diagnostic variables. "
    "They must not be used as operational model inputs."
)

# ============================================================
# 7. WITHIN-PROJECT SHORTCUT STABILITY
# ============================================================

log("\n7. WITHIN-PROJECT SHORTCUT STABILITY")
log("-" * 80)

product = quality.loc[
    POPULATIONS["product_quality_nonpilot"]
].copy()

project_results = []

for feature in TEXT_FEATURES:

    for defect in DEFECTS:

        differences = []
        supported_differences = []

        for project_id, group in product.groupby(
            "projectID"
        ):

            positive = group[feature]
            negative = ~positive

            n_positive = int(positive.sum())
            n_negative = int(negative.sum())

            if n_positive == 0 or n_negative == 0:
                continue

            difference = 100 * (
                group.loc[positive, defect].mean()
                - group.loc[negative, defect].mean()
            )

            differences.append(difference)

            if n_positive >= 5 and n_negative >= 5:

                supported_differences.append(
                    difference
                )

        project_results.append({
            "feature": feature,
            "defect": defect,
            "comparable_projects": len(differences),
            "projects_with_5_per_group": len(
                supported_differences
            ),
            "mean_difference_pp": (
                np.mean(differences)
                if differences else np.nan
            ),
            "median_difference_pp": (
                np.median(differences)
                if differences else np.nan
            ),
            "supported_mean_difference_pp": (
                np.mean(supported_differences)
                if supported_differences else np.nan
            ),
            "positive_direction_projects": sum(
                value > 0 for value in differences
            ),
            "negative_direction_projects": sum(
                value < 0 for value in differences
            )
        })

project_df = pd.DataFrame(project_results)

supported = project_df.loc[
    project_df["projects_with_5_per_group"].ge(5)
].copy()

supported["absolute_difference"] = (
    supported["supported_mean_difference_pp"].abs()
)

log(
    supported.sort_values(
        "absolute_difference",
        ascending=False
    )[
        [
            "feature",
            "defect",
            "comparable_projects",
            "projects_with_5_per_group",
            "supported_mean_difference_pp"
        ]
    ].head(15).round(4).to_string(index=False)
)

# ============================================================
# 8. LENGTH-STRATIFIED SHORTCUT ANALYSIS
# ============================================================

log("\n8. LENGTH-STRATIFIED SHORTCUT ANALYSIS")
log("-" * 80)

product["length_band"] = pd.cut(
    product["word_count"],
    bins=[0, 10, 20, 30, 50, np.inf],
    labels=[
        "01_up_to_10",
        "02_11_to_20",
        "03_21_to_30",
        "04_31_to_50",
        "05_above_50"
    ],
    include_lowest=True
)

selected_features = [
    "missing_mandatory_modal",
    "contains_weak_modal",
    "contains_and",
    "contains_multiple_modal_occurrences",
    "contains_vague_word",
    "contains_open_ended_phrase",
    "contains_numeric_value"
]

length_results = []

for band, group in product.groupby(
    "length_band",
    observed=True
):

    for feature in selected_features:

        for defect in DEFECTS:

            stats = binary_statistics(
                group[feature],
                group[defect]
            )

            length_results.append({
                "length_band": str(band),
                "feature": feature,
                "defect": defect,
                "projects": group["projectID"].nunique(),
                **stats
            })

length_df = pd.DataFrame(length_results)

log(f"Length-stratified comparisons: {len(length_df)}")

log(
    length_df.loc[
        length_df["feature"].eq("contains_and")
        & length_df["defect"].eq("non_singularity"),
        [
            "length_band",
            "records",
            "feature_positive",
            "prevalence_difference_pp",
            "phi"
        ]
    ].round(4).to_string(index=False)
)

# ============================================================
# 9. ANNOTATION REVISION SENSITIVITY
# ============================================================

log("\n9. ANNOTATION REVISION SENSITIVITY")
log("-" * 80)

provenance = provenance.set_index("requirementID")

if not set(product["requirementID"]).issubset(
    provenance.index
):
    raise ValueError("Missing provenance records.")

aligned = provenance.loc[
    product["requirementID"]
].copy()

aligned.index = product.index


def get_flag(column):

    values = aligned[column].str.lower()

    if not values.isin(["true", "false"]).all():
        raise ValueError(
            f"Invalid Boolean values in {column}"
        )

    return values.eq("true")


unchanged = ~get_flag("text_changed")

revision_results = []

for defect, source in DEFECT_SOURCE.items():

    preserved = get_flag(
        f"{source}_agrees_both"
    )

    revised = get_flag(
        f"{source}_consensus_revised"
    )

    scopes = {
        "all_nonpilot_product": pd.Series(
            True, index=product.index
        ),
        "unchanged_text": unchanged,
        "consensus_preserved": preserved,
        "consensus_revised": revised,
        "unchanged_consensus_preserved": (
            unchanged & preserved
        )
    }

    for scope, mask in scopes.items():

        subset = product.loc[mask]

        for feature in selected_features:

            stats = binary_statistics(
                subset[feature],
                subset[defect]
            )

            revision_results.append({
                "defect": defect,
                "scope": scope,
                "feature": feature,
                **stats
            })

revision_df = pd.DataFrame(revision_results)

log(f"Revision sensitivity comparisons: {len(revision_df)}")

log(
    revision_df.loc[
        revision_df["feature"].isin([
            "missing_mandatory_modal",
            "contains_and",
            "contains_vague_word"
        ])
        & revision_df["scope"].isin([
            "all_nonpilot_product",
            "unchanged_consensus_preserved"
        ]),
        [
            "defect",
            "scope",
            "feature",
            "records",
            "phi"
        ]
    ].round(4).to_string(index=False)
)

# ============================================================
# 10. FEATURE AVAILABILITY AND LEAKAGE REGISTER
# ============================================================

log("\n10. FEATURE AVAILABILITY AND LEAKAGE REGISTER")
log("-" * 80)

feature_register = []

for feature in TEXT_FEATURES + [
    "word_count",
    "character_count"
]:

    feature_register.append({
        "feature": feature,
        "source": "requirement_text",
        "available_at_inference": True,
        "research_role": "TEXT_ONLY_CONTROL",
        "restriction": (
            "Any learned selection or threshold "
            "must use training or validation data."
        )
    })

for feature in GOLD_FEATURES:

    feature_register.append({
        "feature": feature,
        "source": "gold_classification_annotation",
        "available_at_inference": False,
        "research_role": "DIAGNOSTIC_ONLY",
        "restriction": (
            "Do not use as an operational predictor."
        )
    })

for defect in DEFECTS:

    feature_register.append({
        "feature": f"gold_{defect}",
        "source": "released_quality_annotation",
        "available_at_inference": False,
        "research_role": "ORACLE_COMPARISON",
        "restriction": (
            "Separate oracle analysis from "
            "predicted-defect evaluation."
        )
    })

    feature_register.append({
        "feature": f"predicted_{defect}_probability",
        "source": "future_defect_prediction_model",
        "available_at_inference": True,
        "research_role": "CANDIDATE_RESEARCH_FEATURE",
        "restriction": (
            "Use project-disjoint out-of-fold predictions "
            "for downstream estimator training."
        )
    })

feature_register.extend([
    {
        "feature": "classifier_confidence",
        "source": "future_classification_model",
        "available_at_inference": True,
        "research_role": "UNCERTAINTY_BASELINE",
        "restriction": "Calibrate using permitted validation data."
    },
    {
        "feature": "original_rater_disagreement",
        "source": "historical_annotation_artifacts",
        "available_at_inference": False,
        "research_role": "SENSITIVITY_ANALYSIS",
        "restriction": "Do not use as an operational predictor."
    },
    {
        "feature": "original_consensus_revision",
        "source": "historical_annotation_artifacts",
        "available_at_inference": False,
        "research_role": "SENSITIVITY_ANALYSIS",
        "restriction": "Do not use as an operational predictor."
    },
    {
        "feature": "projectID",
        "source": "dataset_metadata",
        "available_at_inference": False,
        "research_role": "GROUPING_VARIABLE",
        "restriction": "Use for splitting and grouped evaluation."
    },
    {
        "feature": "gold_label_frequency",
        "source": "classification_annotations",
        "available_at_inference": False,
        "research_role": "DESCRIPTIVE_CONTROL",
        "restriction": (
            "Operational frequency features must use predicted "
            "labels and training-only frequency estimates."
        )
    }
])

register_df = pd.DataFrame(feature_register)

log(
    register_df.groupby("research_role")
    .size()
    .to_string()
)

# ============================================================
# 11. GENERATE FIGURES
# ============================================================

log("\n11. GENERATE FIGURES")
log("-" * 80)

plot_df = shortcut_df.loc[
    shortcut_df["population"].eq(
        "product_quality_nonpilot"
    )
].pivot(
    index="feature",
    columns="defect",
    values="phi"
)

plot_df = plot_df.reindex(columns=DEFECTS)

fig, ax = plt.subplots(figsize=(10, 13))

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
                fontsize=8
            )

fig.colorbar(image, ax=ax, label="Phi coefficient")

ax.set_title("11 | Linguistic shortcut associations")

save_figure(
    fig,
    "11_linguistic_shortcut_associations.png"
)

# Gold annotation multiplicity and non-singularity

plot_df = gold_df.loc[
    gold_df["population"].eq("quality_assessed")
    & gold_df["defect"].eq("non_singularity")
    & gold_df["feature"].ne("quality_gate_positive")
]

fig, ax = plt.subplots(figsize=(11, 6))

positions = np.arange(len(plot_df))
width = 0.35

bars_a = ax.bar(
    positions - width / 2,
    plot_df["feature_positive_defect_pct"],
    width,
    label="Multiple labels"
)

bars_b = ax.bar(
    positions + width / 2,
    plot_df["feature_negative_defect_pct"],
    width,
    label="Single label"
)

ax.bar_label(bars_a, fmt="%.1f%%", padding=3)
ax.bar_label(bars_b, fmt="%.1f%%", padding=3)

ax.set_xticks(positions)

ax.set_xticklabels(
    plot_df["feature"],
    rotation=15,
    ha="right"
)

ax.set_ylim(0, 115)
ax.set_ylabel("Non-singularity prevalence (%)")
ax.set_title("11 | Gold annotation multiplicity dependency")
ax.legend()

save_figure(
    fig,
    "11_gold_annotation_dependency.png"
)

# ============================================================
# 12. SAVE OUTPUTS
# ============================================================

tables = {
    "11_codebook_dependency_evidence.csv":
        rule_evidence,

    "11_text_shortcut_associations.csv":
        shortcut_df,

    "11_gold_annotation_dependencies.csv":
        gold_df,

    "11_within_project_shortcut_stability.csv":
        project_df,

    "11_length_stratified_shortcuts.csv":
        length_df,

    "11_revision_shortcut_sensitivity.csv":
        revision_df,

    "11_feature_availability_register.csv":
        register_df,

    "11_requirement_shortcut_profile.csv":
        quality[
            [
                "requirementID",
                "projectID",
                "pilotFlag",
                "product_quality",
                "word_count",
                "character_count",
                *DEFECTS,
                *TEXT_FEATURES,
                *GOLD_FEATURES
            ]
        ]
}

for filename, records in tables.items():

    save_table(filename, records)

# ============================================================
# 13. FINAL RESEARCH SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("11 | FINAL CIRCULARITY AND SHORTCUT SUMMARY")
log("=" * 80)

log(f"Quality-assessed requirements : {len(quality)}")
log(f"Nonpilot product requirements : {len(product)}")
log(f"Text-only shortcut features   : {len(TEXT_FEATURES)}")
log(f"Codebook evidence events      : {len(rule_evidence)}")
log(f"Text-shortcut comparisons     : {len(shortcut_df)}")
log(f"Gold annotation comparisons   : {len(gold_df)}")
log(f"Within-project comparisons    : {len(project_df)}")
log(f"Length-stratified comparisons : {len(length_df)}")
log(f"Revision sensitivity tests    : {len(revision_df)}")

implications = gold_df.loc[
    gold_df["population"].eq("quality_assessed")
    & gold_df["perfect_positive_implication"]
]

log(
    "Perfect gold-label implications: "
    f"{len(implications)}"
)

log("\nSTRONGEST TEXT-ONLY ASSOCIATIONS")

summary = shortcut_df.loc[
    shortcut_df["population"].eq(
        "product_quality_nonpilot"
    )
    & shortcut_df["feature_positive"].ge(20)
    & shortcut_df["feature_negative"].ge(20)
].copy()

summary["absolute_phi"] = summary["phi"].abs()

log(
    summary.sort_values(
        "absolute_phi",
        ascending=False
    )[
        [
            "feature",
            "defect",
            "feature_positive",
            "phi",
            "balanced_accuracy"
        ]
    ].head(15).round(4).to_string(index=False)
)

log("\nPERFECT GOLD ANNOTATION IMPLICATIONS")

log(
    implications[
        [
            "feature",
            "defect",
            "feature_positive",
            "feature_positive_defect_pct"
        ]
    ].to_string(index=False)
)

log("\nRESEARCH CONTROLS IDENTIFIED")

log("1. Text length and simple linguistic cues")
log("2. Conventional classification uncertainty")
log("3. Training-only label frequency")
log("4. Predicted classification multiplicity")
log("5. Gold-defect oracle comparison")
log("6. Annotation revision sensitivity")
log("7. Project-disjoint defect predictions")

log("\nINTERPRETATION LIMITATIONS")

log(
    "Fixed-rule accuracy measures are in-sample descriptive "
    "diagnostics, not held-out predictive performance."
)

log(
    "Gold classification dependencies must not be interpreted "
    "as deployment-available predictive features."
)

log(
    "Observed annotation dependencies do not independently "
    "establish circularity or causation."
)

log("\nShortcut risks             : ASSESSED")
log("Annotation circularity     : NOT PROVEN")
log("Control baseline design    : PROVISIONAL")
log("Partition feasibility      : PENDING")
log("Defect-error relationship  : NOT TESTED")
log("Model training             : NO")
log("Records removed            : 0")
log("Dataset modified           : NO")
log("Modeling approval          : PENDING")

report_path = (
    REPORT_DIR /
    "11_annotation_circularity_shortcuts_report.txt"
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED + [report_path]:

    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("11 | ANNOTATION CIRCULARITY AUDIT COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
