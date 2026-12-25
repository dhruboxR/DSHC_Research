from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import zipfile
import json
import re
import io

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# ============================================================
# 05 | HIERARCHICAL TAXONOMY AND ANNOTATION CODEBOOK AUDIT
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

OUTPUT = ROOT / "dataset/exploration/outputs"

DATASET = (
    OUTPUT / "validated/Promise++_utf8_candidate.csv"
)

MANIFEST = (
    OUTPUT / "validated/01C_dataset_provenance_manifest.json"
)

ARCHIVE = ROOT / "replication/Archive.zip"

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
EVIDENCE = []
HIERARCHY_EDGES = []
HIERARCHY_ISSUES = []
HIERARCHY_RECORDS = []
PARENT_SUMMARY = []
DEPENDENCY_RESULTS = []
SPECIAL_RECORDS = []

PRODUCT_CHARACTERISTICS = {
    "FS": "Functional suitability",
    "PE": "Performance efficiency",
    "C": "Compatibility",
    "IC": "Interaction capability",
    "RE": "Reliability",
    "SE": "Security",
    "MN": "Maintainability",
    "FL": "Flexibility",
    "SF": "Safety"
}

SPECIAL_LABELS = {
    "Quality-in-use"
}


def log(message=""):
    print(message)
    REPORT.append(str(message))


def pct(count, total):
    return round(
        100 * count / total, 4
    ) if total else 0.0


def split_labels(value):

    return {
        token.strip()
        for token in value.split(";")
        if token.strip()
    }


def save_table(filename, records, columns=None):

    path = TABLE_DIR / filename

    if isinstance(records, pd.DataFrame):
        table = records
    else:
        table = pd.DataFrame(
            records,
            columns=columns
        )

    table.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    return path


def read_archive_member(archive, member_path):

    matches = [
        item
        for item in archive.infolist()
        if item.filename == member_path
    ]

    if not matches:
        raise FileNotFoundError(member_path)

    versions = [
        archive.read(item)
        for item in matches
    ]

    hashes = {
        hashlib.sha256(data).hexdigest()
        for data in versions
    }

    if len(hashes) != 1:
        raise ValueError(
            f"Conflicting copies: {member_path}"
        )

    return versions[0]


log("=" * 80)
log("05 | HIERARCHICAL TAXONOMY AND ANNOTATION CODEBOOK AUDIT")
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

assert len(df) == 3650
assert df["requirementID"].is_unique

log(f"Dataset : {DATASET.name}")
log(f"Records : {len(df)}")
log(f"Projects: {df['projectID'].nunique()}")
log("Provenance checksum: PASS")


# ============================================================
# 2. INSPECT ANNOTATION CODEBOOK
# ============================================================

log("\n2. ANNOTATION CODEBOOK INSPECTION")
log("-" * 80)

codebook_path = (
    "annotation_codebook/"
    "annotation_decision_codebook.csv"
)

examples_path = (
    "annotation_codebook/"
    "corpus_coding_examples.csv"
)

readme_path = "annotation_codebook/README.md"

manifest_path = "annotation_codebook/manifest.json"

with zipfile.ZipFile(ARCHIVE) as archive:

    codebook_bytes = read_archive_member(
        archive, codebook_path
    )

    examples_bytes = read_archive_member(
        archive, examples_path
    )

    readme_bytes = read_archive_member(
        archive, readme_path
    )

    codebook_manifest_bytes = read_archive_member(
        archive, manifest_path
    )

codebook = pd.read_csv(
    io.BytesIO(codebook_bytes),
    encoding="utf-8-sig",
    dtype=str,
    keep_default_na=False
)

examples = pd.read_csv(
    io.BytesIO(examples_bytes),
    encoding="utf-8-sig",
    dtype=str,
    keep_default_na=False
)

log("\nCODEBOOK README")
log(readme_bytes.decode("utf-8-sig"))

log("\nCODEBOOK MANIFEST")
log(
    codebook_manifest_bytes.decode(
        "utf-8-sig"
    )
)

log(f"\nCodebook rows   : {len(codebook)}")
log(f"Codebook columns: {len(codebook.columns)}")

log("\nCodebook schema:")

for column in codebook.columns:
    log(f"  {column}")

log(f"\nExample rows   : {len(examples)}")
log(f"Example columns: {len(examples.columns)}")

log("\nExample schema:")

for column in examples.columns:
    log(f"  {column}")


# ============================================================
# 3. EXTRACT RESEARCH-RELEVANT CODEBOOK EVIDENCE
# ============================================================

log("\n3. CODEBOOK EVIDENCE EXTRACTION")
log("-" * 80)

SEARCH_PATTERNS = {
    "CONFORMANCE": (
        r"conform|syntax|shall be able"
    ),
    "SINGULARITY": (
        r"\batomic\b|isAtomic|singular|"
        r"non.atomic|multiple distinct"
    ),
    "AMBIGUITY": (
        r"ambigu|unambigu"
    ),
    "COMPOUND_REQUIREMENT": (
        r"compound|multi.label|multiple types|"
        r"combined type|FR\s*;\s*NFR"
    ),
    "QUALITY_PROPERTY": (
        r"hasQualityPropert|quality propert"
    ),
    "QUALITY_IN_USE": (
        r"quality.in.use|25019"
    ),
    "APPLICABILITY": (
        r"not applicable|non.applicable|"
        r"gatekeep|applicability|leave blank"
    ),
    "HIERARCHICAL_MAPPING": (
        r"subcharacteristic|parent.child|"
        r"hierarch|taxonomy"
    )
}

for source, table in [
    ("DECISION_CODEBOOK", codebook),
    ("CODING_EXAMPLES", examples)
]:

    log(f"\nSource: {source}")

    for topic, pattern in SEARCH_PATTERNS.items():

        matches = []

        for index, row in table.iterrows():

            combined = " | ".join(
                f"{column}: {row[column]}"
                for column in table.columns
            )

            if not re.search(
                pattern,
                combined,
                flags=re.IGNORECASE
            ):
                continue

            record = {
                "source": source,
                "topic": topic,
                "table_record_number": index + 1,
                "evidence": combined
            }

            matches.append(record)
            EVIDENCE.append(record)

        log(f"\nTopic: {topic}")
        log(f"Matching records: {len(matches)}")

        # Full evidence is preserved in the output table.
        # Selected excerpts are displayed in the terminal.

        display_limit = (
            10 if topic in {
                "SINGULARITY",
                "COMPOUND_REQUIREMENT",
                "QUALITY_IN_USE"
            }
            else 3
        )

        for record in matches[:display_limit]:

            log(
                f"\n  Record "
                f"{record['table_record_number']}:"
            )

            log(
                f"  {record['evidence']}"
            )


# ============================================================
# 4. IDENTIFY OBSERVED TAXONOMY NODES
# ============================================================

log("\n4. OBSERVED TAXONOMY NODES")
log("-" * 80)

parent_sets = df["characteristic"].apply(
    split_labels
)

child_sets = df["subCharacteristic"].apply(
    split_labels
)

observed_parents = set().union(*parent_sets)
observed_children = set().union(*child_sets)

log(
    f"Observed parent labels: "
    f"{len(observed_parents)}"
)

log(
    f"Observed child labels : "
    f"{len(observed_children)}"
)

log(
    "Observed parent labels: "
    + ", ".join(sorted(observed_parents))
)

missing_standard_parents = (
    set(PRODUCT_CHARACTERISTICS)
    - observed_parents
)

unexpected_parents = (
    observed_parents
    - set(PRODUCT_CHARACTERISTICS)
    - SPECIAL_LABELS
)

log(
    "Standard parents without observations: "
    f"{sorted(missing_standard_parents)}"
)

log(
    "Unexpected parent codes: "
    f"{sorted(unexpected_parents)}"
)

log(
    "\nParent-child mappings below are inferred "
    "from observed label-code prefixes."
)

log(
    "Formal taxonomy approval requires "
    "comparison against the authors' codebook."
)


# ============================================================
# 5. CONSTRUCT PROVISIONAL HIERARCHY
# ============================================================

log("\n5. PROVISIONAL HIERARCHY CONSTRUCTION")
log("-" * 80)

children_by_parent = defaultdict(set)

for child in sorted(observed_children):

    if "." not in child:

        log(
            f"Unrecognized child format: {child}"
        )

        continue

    parent = child.split(".", 1)[0]

    children_by_parent[parent].add(child)

    child_mask = child_sets.apply(
        lambda labels: child in labels
    )

    support = int(child_mask.sum())

    projects = df.loc[
        child_mask,
        "projectID"
    ].nunique()

    HIERARCHY_EDGES.append({
        "parent": parent,
        "parent_name": (
            PRODUCT_CHARACTERISTICS.get(
                parent, "UNVERIFIED"
            )
        ),
        "child": child,
        "child_support": support,
        "supporting_projects": projects,
        "mapping_basis": "OBSERVED_CODE_PREFIX",
        "formal_verification": "PENDING"
    })

for parent in sorted(children_by_parent):

    children = sorted(
        children_by_parent[parent]
    )

    log(
        f"\n{parent} | "
        f"{PRODUCT_CHARACTERISTICS.get(parent, 'UNKNOWN')}"
    )

    log(f"  Observed children: {len(children)}")

    for child in children:

        edge = next(
            item
            for item in HIERARCHY_EDGES
            if item["child"] == child
        )

        log(
            f"    {child:12s} | "
            f"support={edge['child_support']:4d} | "
            f"projects={edge['supporting_projects']:2d}"
        )


# ============================================================
# 6. RECORD-LEVEL HIERARCHICAL CONSISTENCY
# ============================================================

log("\n6. RECORD-LEVEL HIERARCHICAL CONSISTENCY")
log("-" * 80)

quality_df = df.loc[
    df["hasQualityProperty"].eq("1")
]

for index, row in quality_df.iterrows():

    parents = parent_sets.at[index]
    children = child_sets.at[index]

    inferred_parents = {
        child.split(".", 1)[0]
        for child in children
        if "." in child
    }

    malformed_child_codes = {
        child
        for child in children
        if "." not in child
    }

    missing_parents = (
        inferred_parents - parents
    )

    unsupported_parents = (
        parents
        - inferred_parents
        - SPECIAL_LABELS
    )

    exact_match = (
        parents == inferred_parents
    )

    product_parent_match = (
        parents - SPECIAL_LABELS
        == inferred_parents
    )

    HIERARCHY_RECORDS.append({
        "requirementID": row["requirementID"],
        "projectID": row["projectID"],
        "observed_parents": "; ".join(
            sorted(parents)
        ),
        "observed_children": "; ".join(
            sorted(children)
        ),
        "inferred_parents": "; ".join(
            sorted(inferred_parents)
        ),
        "parent_count": len(parents),
        "child_count": len(children),
        "exact_parent_match": exact_match,
        "product_parent_match": (
            product_parent_match
        ),
        "child_without_parent": bool(
            missing_parents
        ),
        "parent_without_child": bool(
            unsupported_parents
        )
    })

    checks = [
        (
            "CHILD_PARENT_NOT_DECLARED",
            missing_parents
        ),
        (
            "PRODUCT_PARENT_WITHOUT_CHILD",
            unsupported_parents
        ),
        (
            "UNRECOGNIZED_CHILD_FORMAT",
            malformed_child_codes
        )
    ]

    for issue, labels in checks:

        if not labels:
            continue

        HIERARCHY_ISSUES.append({
            "requirementID": row["requirementID"],
            "projectID": row["projectID"],
            "issue": issue,
            "affected_labels": "; ".join(
                sorted(labels)
            ),
            "observed_parents": row[
                "characteristic"
            ],
            "observed_children": row[
                "subCharacteristic"
            ],
            "requirementText": row[
                "requirementText"
            ]
        })

hierarchy_df = pd.DataFrame(
    HIERARCHY_RECORDS
)

exact_matches = int(
    hierarchy_df["exact_parent_match"].sum()
)

product_matches = int(
    hierarchy_df["product_parent_match"].sum()
)

log(
    f"Quality-bearing requirements: "
    f"{len(quality_df)}"
)

log(
    f"Exact parent matches        : "
    f"{exact_matches}"
)

log(
    f"Product-only parent matches : "
    f"{product_matches}"
)

log(
    f"Product-only consistency    : "
    f"{pct(product_matches, len(quality_df)):.4f}%"
)

log(
    f"Hierarchy review events     : "
    f"{len(HIERARCHY_ISSUES)}"
)

if HIERARCHY_ISSUES:

    log("\nHIERARCHY REVIEW DETAILS")

    for issue in HIERARCHY_ISSUES[:20]:

        log(
            f"  ID={issue['requirementID']} | "
            f"{issue['issue']} | "
            f"{issue['affected_labels']}"
        )


# ============================================================
# 7. PARENT AND CHILD SUPPORT SUMMARY
# ============================================================

log("\n7. PARENT AND CHILD SUPPORT SUMMARY")
log("-" * 80)

for parent in sorted(observed_parents):

    mask = parent_sets.apply(
        lambda labels: parent in labels
    )

    subset = df.loc[mask]

    children = children_by_parent.get(
        parent, set()
    )

    child_support = {
        edge["child"]: edge["child_support"]
        for edge in HIERARCHY_EDGES
        if edge["parent"] == parent
    }

    result = {
        "parent": parent,
        "parent_name": (
            PRODUCT_CHARACTERISTICS.get(
                parent, parent
            )
        ),
        "parent_support": len(subset),
        "supporting_projects": (
            subset["projectID"].nunique()
        ),
        "observed_children": len(children),
        "child_labels_below_30": sum(
            support < 30
            for support in child_support.values()
        ),
        "child_labels_at_least_30": sum(
            support >= 30
            for support in child_support.values()
        ),
        "child_labels_at_least_50": sum(
            support >= 50
            for support in child_support.values()
        ),
        "minimum_child_support": (
            min(child_support.values())
            if child_support else None
        ),
        "maximum_child_support": (
            max(child_support.values())
            if child_support else None
        )
    }

    PARENT_SUMMARY.append(result)

parent_summary_df = pd.DataFrame(
    PARENT_SUMMARY
)

log(
    parent_summary_df.to_string(index=False)
)


# ============================================================
# 8. QUALITY-IN-USE EXCEPTION REVIEW
# ============================================================

log("\n8. QUALITY-IN-USE EXCEPTION REVIEW")
log("-" * 80)

special_mask = parent_sets.apply(
    lambda labels: bool(
        labels & SPECIAL_LABELS
    )
)

for index, row in df.loc[
    special_mask
].iterrows():

    record = {
        "requirementID": row["requirementID"],
        "projectID": row["projectID"],
        "requirementType": row["requirementType"],
        "characteristic": row["characteristic"],
        "subCharacteristic": row[
            "subCharacteristic"
        ],
        "isConforming": row["isConforming"],
        "isAtomic": row["isAtomic"],
        "isAmbiguous": row["isAmbiguous"],
        "requirementText": row["requirementText"]
    }

    SPECIAL_RECORDS.append(record)

    log(
        f"\nRequirement ID: "
        f"{row['requirementID']}"
    )

    log(
        f"Parent: {row['characteristic']}"
    )

    log(
        f"Child : "
        f"{row['subCharacteristic'] or '<BLANK>'}"
    )

    log(
        f"Text  : {row['requirementText']}"
    )

log(
    f"\nQuality-in-use records: "
    f"{len(SPECIAL_RECORDS)}"
)

log(
    "These records are preserved. Their eligibility "
    "for product-quality classification is pending "
    "codebook verification."
)


# ============================================================
# 9. ANNOTATION DEPENDENCY AUDIT
# ============================================================

log("\n9. ANNOTATION DEPENDENCY AUDIT")
log("-" * 80)

quality_applicable = df.loc[
    df["isAtomic"].isin(["0", "1"])
].copy()

quality_applicable["type_cardinality"] = (
    quality_applicable["requirementType"]
    .apply(split_labels)
    .apply(len)
)

quality_applicable["parent_cardinality"] = (
    quality_applicable["characteristic"]
    .apply(split_labels)
    .apply(len)
)

quality_applicable["child_cardinality"] = (
    quality_applicable["subCharacteristic"]
    .apply(split_labels)
    .apply(len)
)

quality_applicable["compound_type"] = (
    quality_applicable[
        "type_cardinality"
    ].gt(1)
)

quality_applicable["multiple_parents"] = (
    quality_applicable[
        "parent_cardinality"
    ].gt(1)
)

quality_applicable["multiple_children"] = (
    quality_applicable[
        "child_cardinality"
    ].gt(1)
)

quality_applicable["non_singularity"] = (
    quality_applicable["isAtomic"].eq("0")
)

for variable in [
    "compound_type",
    "multiple_parents",
    "multiple_children"
]:

    a = quality_applicable[variable]

    b = quality_applicable[
        "non_singularity"
    ]

    n11 = int((a & b).sum())
    n10 = int((a & ~b).sum())
    n01 = int((~a & b).sum())
    n00 = int((~a & ~b).sum())

    result = {
        "annotation_variable": variable,
        "variable_positive_nonatomic": n11,
        "variable_positive_atomic": n10,
        "variable_negative_nonatomic": n01,
        "variable_negative_atomic": n00,
        "nonatomic_given_positive_pct": pct(
            n11, n11 + n10
        ),
        "nonatomic_given_negative_pct": pct(
            n01, n01 + n00
        ),
        "positive_given_nonatomic_pct": pct(
            n11, n11 + n01
        )
    }

    DEPENDENCY_RESULTS.append(result)

    log(f"\nVariable: {variable}")

    log(
        f"Positive and non-atomic: {n11}"
    )

    log(
        f"Positive and atomic    : {n10}"
    )

    log(
        f"Negative and non-atomic: {n01}"
    )

    log(
        f"Negative and atomic    : {n00}"
    )

    log(
        "P(non-atomic | positive): "
        f"{result['nonatomic_given_positive_pct']:.4f}%"
    )

    log(
        "P(non-atomic | negative): "
        f"{result['nonatomic_given_negative_pct']:.4f}%"
    )

    log(
        "P(positive | non-atomic): "
        f"{result['positive_given_nonatomic_pct']:.4f}%"
    )

    if n11 > 0 and n10 == 0:

        log(
            "REVIEW: Perfect implication observed "
            "in one direction."
        )

log(
    "\nObserved dependencies do not establish "
    "causation or prove annotation circularity."
)


# ============================================================
# 10. QUALITY GATE DEPENDENCY
# ============================================================

log("\n10. QUALITY GATE DEPENDENCY")
log("-" * 80)

gate = df["hasQualityProperty"].eq("1")

has_parent = parent_sets.apply(bool)
has_child = child_sets.apply(bool)

gate_parent_agreement = int(
    gate.eq(has_parent).sum()
)

gate_child_agreement = int(
    gate.eq(has_child).sum()
)

log(
    f"Gate and parent presence agreement: "
    f"{gate_parent_agreement}/{len(df)}"
)

log(
    f"Gate and child presence agreement : "
    f"{gate_child_agreement}/{len(df)}"
)

for name, indicator in [
    ("parent_presence", has_parent),
    ("child_presence", has_child)
]:

    DEPENDENCY_RESULTS.append({
        "annotation_variable": name,
        "comparison": "hasQualityProperty_positive",
        "agreement_records": int(
            gate.eq(indicator).sum()
        ),
        "agreement_pct": pct(
            gate.eq(indicator).sum(),
            len(df)
        )
    })

log(
    "\nNote: this comparison measures annotation "
    "presence. It does not treat non-applicable "
    "NRQ annotations as negative quality labels."
)


# ============================================================
# 11. GENERATE TAXONOMY FIGURES
# ============================================================

log("\n11. TAXONOMY FIGURES")
log("-" * 80)

figure_paths = []

plot_df = parent_summary_df.loc[
    parent_summary_df["parent"].isin(
        PRODUCT_CHARACTERISTICS
    )
].copy()

plot_df = plot_df.sort_values(
    "parent_support",
    ascending=True
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

bars = ax.barh(
    plot_df["parent_name"],
    plot_df["parent_support"]
)

ax.bar_label(bars, padding=4)

ax.set_xlim(
    0,
    plot_df["parent_support"].max() * 1.18
)

ax.set_xlabel("Parent label support")

ax.set_title(
    "05 | Product-quality characteristic support"
)

fig.tight_layout()

figure_path = (
    FIGURE_DIR /
    "05_product_characteristic_support.png"
)

fig.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

figure_paths.append(figure_path)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

supported = plot_df[
    "child_labels_at_least_30"
]

rare = plot_df[
    "child_labels_below_30"
]

ax.barh(
    plot_df["parent_name"],
    supported,
    label="Support >= 30"
)

ax.barh(
    plot_df["parent_name"],
    rare,
    left=supported,
    label="Support < 30"
)

ax.set_xlabel(
    "Number of observed sub-characteristics"
)

ax.set_title(
    "05 | Sub-characteristic support by parent"
)

ax.legend()

fig.tight_layout()

figure_path = (
    FIGURE_DIR /
    "05_child_support_by_parent.png"
)

fig.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

figure_paths.append(figure_path)


# ============================================================
# 12. SAVE PROVISIONAL TAXONOMY
# ============================================================

taxonomy = {
    "status": "PROVISIONAL",
    "mapping_basis": "Observed code prefixes",
    "source_dataset": DATASET.name,
    "source_sha256": actual_hash,
    "product_quality_characteristics": {
        parent: {
            "name": name,
            "observed_children": sorted(
                children_by_parent.get(
                    parent, set()
                )
            )
        }
        for parent, name
        in PRODUCT_CHARACTERISTICS.items()
    },
    "special_observed_labels": sorted(
        observed_parents & SPECIAL_LABELS
    ),
    "unexpected_parent_labels": sorted(
        unexpected_parents
    ),
    "formal_codebook_verification": "PENDING",
    "labels_removed": 0,
    "records_removed": 0
}

taxonomy_path = (
    TABLE_DIR / "05_provisional_taxonomy.json"
)

taxonomy_path.write_text(
    json.dumps(
        taxonomy,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)


# ============================================================
# 13. SAVE AUDIT TABLES
# ============================================================

paths = []

tables = {
    "05_original_annotation_codebook.csv":
        codebook,

    "05_original_coding_examples.csv":
        examples,

    "05_codebook_evidence.csv":
        EVIDENCE,

    "05_hierarchy_edges.csv":
        HIERARCHY_EDGES,

    "05_record_hierarchy_consistency.csv":
        hierarchy_df,

    "05_parent_child_support.csv":
        parent_summary_df,

    "05_quality_in_use_review.csv":
        SPECIAL_RECORDS,

    "05_annotation_dependencies.csv":
        DEPENDENCY_RESULTS
}

for filename, records in tables.items():

    paths.append(
        save_table(filename, records)
    )

paths.append(
    save_table(
        "05_hierarchy_review_issues.csv",
        HIERARCHY_ISSUES,
        columns=[
            "requirementID",
            "projectID",
            "issue",
            "affected_labels",
            "observed_parents",
            "observed_children",
            "requirementText"
        ]
    )
)


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("FINAL TAXONOMY AND CODEBOOK AUDIT SUMMARY")
log("=" * 80)

log(f"Codebook records          : {len(codebook)}")
log(f"Coding examples           : {len(examples)}")
log(f"Codebook evidence events  : {len(EVIDENCE)}")

log(
    f"Product-quality parents   : "
    f"{len(observed_parents & set(PRODUCT_CHARACTERISTICS))}"
)

log(
    f"Special parent labels     : "
    f"{len(observed_parents & SPECIAL_LABELS)}"
)

log(
    f"Observed sub-characteristics: "
    f"{len(observed_children)}"
)

log(
    f"Provisional hierarchy edges : "
    f"{len(HIERARCHY_EDGES)}"
)

log(
    f"Hierarchy review events     : "
    f"{len(HIERARCHY_ISSUES)}"
)

log(
    f"Quality-in-use records      : "
    f"{len(SPECIAL_RECORDS)}"
)

log(
    f"Product-only consistency    : "
    f"{pct(product_matches, len(quality_df)):.4f}%"
)

log("\nFormal taxonomy approval : PENDING")
log("Codebook interpretation  : PENDING REVIEW")
log("Annotation circularity   : UNDER INVESTIGATION")
log("Labels removed           : 0")
log("Records removed          : 0")
log("Original dataset modified: NO")
log("Model training           : NO")
log("Modeling approval        : PENDING")

report_path = (
    REPORT_DIR /
    "05_taxonomy_codebook_audit_report.txt"
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in (
    paths
    + figure_paths
    + [taxonomy_path, report_path]
):

    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("05 | TAXONOMY AND CODEBOOK AUDIT COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
