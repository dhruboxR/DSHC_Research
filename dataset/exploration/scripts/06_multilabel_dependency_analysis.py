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
# 06 | MULTI-LABEL DEPENDENCIES AND TAXONOMY VERIFICATION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
OUTPUT = ROOT / "dataset/exploration/outputs"

DATASET = OUTPUT / "validated/Promise++_utf8_candidate.csv"
MANIFEST = OUTPUT / "validated/01C_dataset_provenance_manifest.json"
CODEBOOK = OUTPUT / "tables/05_original_annotation_codebook.csv"

REPORT_DIR = OUTPUT / "reports"
TABLE_DIR = OUTPUT / "tables"
FIGURE_DIR = OUTPUT / "figures"

for directory in [REPORT_DIR, TABLE_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

FAMILIES = [
    "requirementType",
    "constraintCategory",
    "characteristic",
    "subCharacteristic"
]

REPORT = []
FAMILY_SUMMARY = []
PAIRWISE_RESULTS = []
COMBINATION_RESULTS = []
DEFECT_RESULTS = []
CROSS_FAMILY_RESULTS = []
TAXONOMY_RESULTS = []
SUPPORT_DIFFERENCES = []
SAVED_PATHS = []


def log(message=""):
    print(message)
    REPORT.append(str(message))


def pct(numerator, denominator):
    return 100 * numerator / denominator if denominator else np.nan


def divide(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def split_labels(value):
    return frozenset(
        token.strip()
        for token in value.split(";")
        if token.strip()
    )


def save_table(filename, data):

    path = TABLE_DIR / filename

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    data.to_csv(path, index=False, encoding="utf-8")

    SAVED_PATHS.append(path)


def save_figure(fig, filename):

    path = FIGURE_DIR / filename

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")

    plt.close(fig)

    SAVED_PATHS.append(path)


def pair_statistics(a, b):

    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)

    n = len(a)

    n11 = int((a & b).sum())
    n10 = int((a & ~b).sum())
    n01 = int((~a & b).sum())
    n00 = int((~a & ~b).sum())

    support_a = n11 + n10
    support_b = n11 + n01

    expected = divide(support_a * support_b, n)

    denominator = np.sqrt(
        float(
            (n11 + n10)
            * (n01 + n00)
            * (n11 + n01)
            * (n10 + n00)
        )
    )

    return {
        "population": n,
        "support_a": support_a,
        "support_b": support_b,
        "cooccurrence": n11,
        "only_a": n10,
        "only_b": n01,
        "neither": n00,
        "expected_cooccurrence": expected,
        "jaccard": divide(
            n11, n11 + n10 + n01
        ),
        "lift": divide(n11, expected),
        "phi": divide(
            n11 * n00 - n10 * n01,
            denominator
        ),
        "prob_b_given_a": divide(n11, support_a),
        "prob_a_given_b": divide(n11, support_b)
    }


log("=" * 80)
log("06 | MULTI-LABEL DEPENDENCIES AND TAXONOMY VERIFICATION")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. PROVENANCE VERIFICATION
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
    encoding="utf-8-sig",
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

PARSED = {
    family: df[family].apply(split_labels)
    for family in FAMILIES
}

# ============================================================
# 2. FORMAL CODEBOOK LABEL COVERAGE
# ============================================================

log("\n2. CODEBOOK LABEL COVERAGE")
log("-" * 80)

for family in ["characteristic", "subCharacteristic"]:

    rules = codebook.loc[
        codebook["family"].str.strip().eq(family)
    ].copy()

    documented = set(
        rules["label_or_rule"].str.strip()
    ) - {""}

    observed = set().union(*PARSED[family])

    unsupported = documented - observed
    undocumented = observed - documented

    log(f"\nFamily: {family}")
    log(f"Documented labels : {len(documented)}")
    log(f"Observed labels   : {len(observed)}")
    log(f"Zero-support labels: {sorted(unsupported)}")
    log(f"Undocumented observed labels: {sorted(undocumented)}")

    for label in sorted(documented | observed):

        mask = PARSED[family].apply(
            lambda labels: label in labels
        )

        support = int(mask.sum())

        matching_rules = rules.loc[
            rules["label_or_rule"].str.strip().eq(label)
        ]

        status = (
            "DOCUMENTED_AND_OBSERVED"
            if label in documented and label in observed
            else "DOCUMENTED_ZERO_SUPPORT"
            if label in documented
            else "OBSERVED_NOT_IN_CODEBOOK"
        )

        TAXONOMY_RESULTS.append({
            "family": family,
            "label": label,
            "documented": label in documented,
            "observed": label in observed,
            "support": support,
            "projects": df.loc[
                mask, "projectID"
            ].nunique(),
            "status": status,
            "decision_rule": " | ".join(
                matching_rules["decision_rule"]
            )
        })

        for _, rule in matching_rules.iterrows():

            expected = rule["full_corpus_support"].strip()

            if expected.isdigit():

                expected = int(expected)

                if expected != support:

                    SUPPORT_DIFFERENCES.append({
                        "family": family,
                        "label": label,
                        "codebook_support": expected,
                        "observed_support": support,
                        "difference": support - expected
                    })

log(
    "\nCodebook support discrepancies: "
    f"{len(SUPPORT_DIFFERENCES)}"
)

for row in SUPPORT_DIFFERENCES:
    log(str(row))

# ============================================================
# 3. MULTI-LABEL DEPENDENCIES BY FAMILY
# ============================================================

log("\n3. MULTI-LABEL DEPENDENCY ANALYSIS")
log("-" * 80)

for family in FAMILIES:

    log("\n" + "=" * 80)
    log(f"FAMILY: {family}")
    log("=" * 80)

    parsed = PARSED[family]

    # Conditional analysis on records with labels.
    # Blank and non-applicable entries are not negatives.

    applicable = parsed.apply(bool)

    labels = sorted(set().union(*parsed[applicable]))

    population = df.loc[applicable].copy()

    matrix = pd.DataFrame(
        {
            label: parsed.loc[applicable].apply(
                lambda values: int(label in values)
            )
            for label in labels
        },
        index=population.index
    )

    n = len(matrix)

    if n == 0:
        continue

    cardinality = matrix.sum(axis=1)

    multi_count = int(cardinality.gt(1).sum())

    log(f"Labeled population: {n}")
    log(f"Individual labels : {len(labels)}")
    log(f"Multi-label records: {multi_count}")
    log(f"Multi-label rate   : {pct(multi_count, n):.4f}%")

    # --------------------------------------------------------
    # Label combination support
    # --------------------------------------------------------

    combinations_count = Counter(
        tuple(sorted(values))
        for values in parsed.loc[applicable]
    )

    rare_combinations = 0
    single_project_combinations = 0

    for label_set, support in combinations_count.most_common():

        mask = parsed.apply(
            lambda values: values == frozenset(label_set)
        )

        projects = df.loc[
            mask, "projectID"
        ].nunique()

        if support < 5:
            rare_combinations += 1

        if projects == 1:
            single_project_combinations += 1

        COMBINATION_RESULTS.append({
            "family": family,
            "combination": "; ".join(label_set),
            "cardinality": len(label_set),
            "support": support,
            "supporting_projects": projects,
            "percentage": pct(support, n)
        })

    # --------------------------------------------------------
    # Pairwise co-occurrence
    # --------------------------------------------------------

    family_pairs = []

    for label_a, label_b in combinations(labels, 2):

        stats = pair_statistics(
            matrix[label_a],
            matrix[label_b]
        )

        joint_mask = (
            matrix[label_a].eq(1)
            & matrix[label_b].eq(1)
        )

        joint_projects = population.loc[
            joint_mask, "projectID"
        ].nunique()

        record = {
            "family": family,
            "label_a": label_a,
            "label_b": label_b,
            **stats,
            "joint_supporting_projects": joint_projects
        }

        family_pairs.append(record)
        PAIRWISE_RESULTS.append(record)

    pairs_df = pd.DataFrame(family_pairs)

    if not pairs_df.empty:

        observed_pairs = pairs_df.loc[
            pairs_df["cooccurrence"].gt(0)
        ]

        supported_pairs = pairs_df.loc[
            pairs_df["cooccurrence"].ge(5)
        ]

        log(f"\nPossible label pairs: {len(pairs_df)}")
        log(f"Observed label pairs: {len(observed_pairs)}")

        log(
            f"Pairs with joint support >=5: "
            f"{len(supported_pairs)}"
        )

        log("\nTOP CO-OCCURRING LABEL PAIRS")

        log(
            observed_pairs.sort_values(
                "cooccurrence", ascending=False
            )[
                [
                    "label_a",
                    "label_b",
                    "cooccurrence",
                    "joint_supporting_projects",
                    "jaccard",
                    "lift",
                    "phi"
                ]
            ].head(10).round(4).to_string(index=False)
        )

        log("\nHIGHEST LIFT PAIRS (JOINT SUPPORT >=5)")

        log(
            supported_pairs.sort_values(
                "lift", ascending=False
            )[
                [
                    "label_a",
                    "label_b",
                    "cooccurrence",
                    "lift",
                    "phi"
                ]
            ].head(10).round(4).to_string(index=False)
        )

    else:

        observed_pairs = pairs_df
        supported_pairs = pairs_df

    log(f"\nUnique label combinations: {len(combinations_count)}")
    log(f"Combinations below support 5: {rare_combinations}")

    log(
        "Single-project combinations: "
        f"{single_project_combinations}"
    )

    FAMILY_SUMMARY.append({
        "family": family,
        "labeled_records": n,
        "active_labels": len(labels),
        "multi_label_records": multi_count,
        "multi_label_pct": pct(multi_count, n),
        "possible_pairs": len(family_pairs),
        "observed_pairs": len(observed_pairs),
        "pairs_with_support_ge_5": len(supported_pairs),
        "unique_combinations": len(combinations_count),
        "rare_combinations_below_5": rare_combinations,
        "single_project_combinations": (
            single_project_combinations
        )
    })

    # --------------------------------------------------------
    # Co-occurrence matrix and heatmap
    # --------------------------------------------------------

    cooccurrence = matrix.T.dot(matrix)

    save_table(
        f"06_{family}_cooccurrence_matrix.csv",
        cooccurrence.rename_axis("label").reset_index()
    )

    size = max(7, len(labels) * 0.33)

    fig, ax = plt.subplots(figsize=(size, size))

    image = ax.imshow(
        np.log1p(cooccurrence.values),
        cmap="Blues"
    )

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))

    ax.set_xticklabels(
        labels,
        rotation=90,
        fontsize=8
    )

    ax.set_yticklabels(labels, fontsize=8)

    if len(labels) <= 10:

        for i in range(len(labels)):
            for j in range(len(labels)):

                ax.text(
                    j, i,
                    str(cooccurrence.iloc[i, j]),
                    ha="center",
                    va="center",
                    fontsize=8
                )

    fig.colorbar(
        image,
        ax=ax,
        label="log(1 + co-occurrence)"
    )

    ax.set_title(f"06 | {family} label co-occurrence")

    save_figure(
        fig,
        f"06_{family}_cooccurrence_heatmap.png"
    )

# ============================================================
# 4. DEFECTS AND CLASSIFICATION MULTIPLICITY
# ============================================================

log("\n4. DEFECTS AND LABEL MULTIPLICITY")
log("-" * 80)

quality_columns = [
    "isConforming",
    "isAtomic",
    "isAmbiguous"
]

quality_mask = df[quality_columns].isin(
    ["0", "1"]
).all(axis=1)

defect_df = pd.DataFrame({
    "non_conformance": df["isConforming"].eq("0"),
    "non_singularity": df["isAtomic"].eq("0"),
    "ambiguity": df["isAmbiguous"].eq("1")
})

defect_names = list(defect_df.columns)

for family in FAMILIES:

    applicable = quality_mask & PARSED[family].apply(bool)

    population = df.loc[applicable]

    cardinality = PARSED[family].loc[
        applicable
    ].apply(len)

    multiple = cardinality.gt(1)

    log(f"\nFamily: {family}")
    log(f"Applicable population: {len(population)}")
    log(f"Single-label records : {int((~multiple).sum())}")
    log(f"Multi-label records  : {int(multiple.sum())}")

    for defect in defect_names:

        indicator = defect_df.loc[applicable, defect]

        stats = pair_statistics(
            multiple,
            indicator
        )

        single_rate = pct(
            int((~multiple & indicator).sum()),
            int((~multiple).sum())
        )

        multi_rate = pct(
            int((multiple & indicator).sum()),
            int(multiple.sum())
        )

        DEFECT_RESULTS.append({
            "family": family,
            "defect": defect,
            **stats,
            "single_label_defect_pct": single_rate,
            "multi_label_defect_pct": multi_rate,
            "prevalence_difference_pp": (
                multi_rate - single_rate
            )
        })

        log(
            f"  {defect:20s} | "
            f"single={single_rate:6.2f}% | "
            f"multi={multi_rate:6.2f}% | "
            f"phi={stats['phi']:.4f}"
        )

# ============================================================
# 5. CROSS-FAMILY LABEL DEPENDENCIES
# ============================================================

log("\n5. CROSS-FAMILY LABEL DEPENDENCIES")
log("-" * 80)

family_pairs = [
    ("requirementType", "characteristic"),
    ("requirementType", "subCharacteristic"),
    ("constraintCategory", "characteristic")
]

for family_a, family_b in family_pairs:

    applicable = (
        PARSED[family_a].apply(bool)
        & PARSED[family_b].apply(bool)
    )

    parsed_a = PARSED[family_a].loc[applicable]
    parsed_b = PARSED[family_b].loc[applicable]

    labels_a = sorted(set().union(*parsed_a))
    labels_b = sorted(set().union(*parsed_b))

    results = []

    for label_a in labels_a:

        a = parsed_a.apply(
            lambda values: label_a in values
        )

        for label_b in labels_b:

            b = parsed_b.apply(
                lambda values: label_b in values
            )

            stats = pair_statistics(a, b)

            record = {
                "family_a": family_a,
                "family_b": family_b,
                "label_a": label_a,
                "label_b": label_b,
                **stats,
                "joint_supporting_projects": df.loc[
                    (a & b)[lambda x: x].index,
                    "projectID"
                ].nunique()
            }

            results.append(record)
            CROSS_FAMILY_RESULTS.append(record)

    log(f"\n{family_a} vs {family_b}")
    log(f"Jointly labeled records: {int(applicable.sum())}")

    result_df = pd.DataFrame(results)

    if not result_df.empty:

        supported = result_df.loc[
            result_df["cooccurrence"].ge(5)
        ].copy()

        supported["absolute_phi"] = supported["phi"].abs()

        log(
            supported.sort_values(
                "absolute_phi", ascending=False
            )[
                [
                    "label_a",
                    "label_b",
                    "cooccurrence",
                    "lift",
                    "phi"
                ]
            ].head(10).round(4).to_string(index=False)
        )

# ============================================================
# 6. SPECIAL LABEL AND HIERARCHY VERIFICATION
# ============================================================

log("\n6. HIERARCHY AND SPECIAL LABEL VERIFICATION")
log("-" * 80)

documented_parents = set(
    codebook.loc[
        codebook["family"].str.strip().eq("characteristic"),
        "label_or_rule"
    ].str.strip()
)

documented_children = set(
    codebook.loc[
        codebook["family"].str.strip().eq("subCharacteristic"),
        "label_or_rule"
    ].str.strip()
)

observed_children = set().union(
    *PARSED["subCharacteristic"]
)

hierarchy_edges = []

for child in sorted(documented_children | observed_children):

    parent = child.split(".", 1)[0] if "." in child else ""

    mask = PARSED["subCharacteristic"].apply(
        lambda values: child in values
    )

    support = int(mask.sum())

    parent_mask = PARSED["characteristic"].apply(
        lambda values: parent in values
    )

    violations = int((mask & ~parent_mask).sum())

    hierarchy_edges.append({
        "parent": parent,
        "child": child,
        "parent_documented": parent in documented_parents,
        "child_documented": child in documented_children,
        "child_support": support,
        "supporting_projects": df.loc[
            mask, "projectID"
        ].nunique(),
        "parent_child_violations": violations
    })

edges_df = pd.DataFrame(hierarchy_edges)

log(f"Documented product parents: {len(documented_parents)}")
log(f"Documented children       : {len(documented_children)}")
log(f"Observed children         : {len(observed_children)}")

log(
    "Documented zero-support children: "
    f"{sorted(documented_children - observed_children)}"
)

log(
    "Undocumented observed children: "
    f"{sorted(observed_children - documented_children)}"
)

log(
    "Parent-child violations: "
    f"{edges_df['parent_child_violations'].sum()}"
)

log(
    "Edges with undocumented parent codes: "
    f"{int((~edges_df['parent_documented']).sum())}"
)

special_mask = PARSED["characteristic"].apply(
    lambda values: "Quality-in-use" in values
)

special_df = df.loc[
    special_mask,
    [
        "requirementID",
        "projectID",
        "requirementType",
        "characteristic",
        "subCharacteristic",
        "requirementText"
    ]
]

log(f"Quality-in-use exceptions: {len(special_df)}")

log(
    "Quality-in-use records remain separate "
    "from the product-quality hierarchy."
)

# ============================================================
# 7. SAVE OUTPUTS
# ============================================================

summary_df = pd.DataFrame(FAMILY_SUMMARY)

tables = {
    "06_multilabel_family_summary.csv":
        summary_df,

    "06_pairwise_label_dependencies.csv":
        PAIRWISE_RESULTS,

    "06_label_combination_support.csv":
        COMBINATION_RESULTS,

    "06_defect_multiplicity_dependencies.csv":
        DEFECT_RESULTS,

    "06_cross_family_dependencies.csv":
        CROSS_FAMILY_RESULTS,

    "06_codebook_label_verification.csv":
        TAXONOMY_RESULTS,

    "06_verified_codebook_edges.csv":
        edges_df,

    "06_quality_in_use_exceptions.csv":
        special_df,

    "06_codebook_support_discrepancies.csv":
        pd.DataFrame(
            SUPPORT_DIFFERENCES,
            columns=[
                "family",
                "label",
                "codebook_support",
                "observed_support",
                "difference"
            ]
        )
}

for filename, data in tables.items():
    save_table(filename, data)

# ============================================================
# 8. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("06 | FINAL MULTI-LABEL DEPENDENCY SUMMARY")
log("=" * 80)

log(summary_df.round(4).to_string(index=False))

log(f"\nWithin-family pair comparisons: {len(PAIRWISE_RESULTS)}")
log(f"Cross-family comparisons      : {len(CROSS_FAMILY_RESULTS)}")
log(f"Defect dependency comparisons : {len(DEFECT_RESULTS)}")
log(f"Codebook support discrepancies: {len(SUPPORT_DIFFERENCES)}")

log(
    f"Hierarchy violations          : "
    f"{edges_df['parent_child_violations'].sum()}"
)

log("\nAnnotation reliability : PENDING")
log("Annotation circularity : UNDER INVESTIGATION")
log("Labels removed         : 0")
log("Records removed        : 0")
log("Dataset modified       : NO")
log("Model training         : NO")
log("Modeling approval      : PENDING")

log(
    "\nDependency statistics are descriptive. "
    "Structural label exclusions and shared annotation "
    "rules must be considered during interpretation."
)

report_path = (
    REPORT_DIR /
    "06_multilabel_dependency_analysis_report.txt"
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED_PATHS + [report_path]:
    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("06 | MULTI-LABEL DEPENDENCY ANALYSIS COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
