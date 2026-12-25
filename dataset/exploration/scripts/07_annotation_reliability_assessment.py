from pathlib import Path
from collections import defaultdict
from datetime import datetime
from io import StringIO
import hashlib
import zipfile
import json
import re

import pandas as pd

# ============================================================
# 07 | ANNOTATION RELIABILITY ASSESSMENT
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
OUTPUT = ROOT / "dataset/exploration/outputs"

DATASET = OUTPUT / "validated/Promise++_utf8_candidate.csv"
MANIFEST = OUTPUT / "validated/01C_dataset_provenance_manifest.json"
CODEBOOK = OUTPUT / "tables/05_original_annotation_codebook.csv"

REPLICATION = ROOT / "replication"

REPORT_DIR = OUTPUT / "reports"
TABLE_DIR = OUTPUT / "tables"

for directory in [REPORT_DIR, TABLE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

REPORT = []
SAVED_PATHS = []
ARTIFACT_INVENTORY = []
SCHEMA_PROFILES = []
VALUE_PROFILES = []
TAXONOMY_RESULTS = []
SUPPORT_DISCREPANCIES = []
RELIABILITY_TABLES = []
READ_ISSUES = []


def log(message=""):
    print(message)
    REPORT.append(str(message))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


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
        table = pd.DataFrame(records, columns=columns)

    table.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    SAVED_PATHS.append(path)


def normalize_parent(value):

    value = value.strip()

    match = re.search(
        r"\(([A-Z]{1,3})\)\s*$",
        value
    )

    if match:
        return match.group(1)

    return value


def read_csv_bytes(data):

    try:
        text = data.decode(
            "utf-8-sig",
            errors="strict"
        )

        encoding_status = "STRICT_UTF8"

    except UnicodeDecodeError:

        # Diagnostic representation only.
        # Invalid bytes remain visible as escaped values.
        text = data.decode(
            "utf-8-sig",
            errors="backslashreplace"
        )

        encoding_status = (
            "INVALID_BYTES_ESCAPED_FOR_INSPECTION"
        )

    table = pd.read_csv(
        StringIO(text),
        dtype=str,
        keep_default_na=False,
        na_filter=False
    )

    return table, encoding_status


log("=" * 80)
log("07 | ANNOTATION RELIABILITY ASSESSMENT")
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

codebook = pd.read_csv(
    CODEBOOK,
    dtype=str,
    encoding="utf-8-sig",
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
# 2. CORRECT TAXONOMY NAME NORMALIZATION
# ============================================================

log("\n2. CORRECTED TAXONOMY VERIFICATION")
log("-" * 80)

parent_rules = codebook.loc[
    codebook["family"].str.strip().eq("characteristic")
].copy()

child_rules = codebook.loc[
    codebook["family"].str.strip().eq("subCharacteristic")
].copy()

parent_rules["normalized_code"] = (
    parent_rules["label_or_rule"]
    .apply(normalize_parent)
)

child_rules["normalized_code"] = (
    child_rules["label_or_rule"].str.strip()
)

documented_parents = set(
    parent_rules["normalized_code"]
)

documented_children = set(
    child_rules["normalized_code"]
)

parent_sets = df["characteristic"].apply(split_labels)
child_sets = df["subCharacteristic"].apply(split_labels)

observed_parents = set().union(*parent_sets)
observed_children = set().union(*child_sets)

unknown_product_parents = (
    observed_parents
    - documented_parents
    - {"Quality-in-use"}
)

log(f"Documented product parents: {len(documented_parents)}")
log(f"Documented children       : {len(documented_children)}")
log(f"Observed children         : {len(observed_children)}")

log(
    "Unknown product parents   : "
    f"{sorted(unknown_product_parents)}"
)

log(
    "Undocumented children     : "
    f"{sorted(observed_children - documented_children)}"
)

log(
    "Zero-support children     : "
    f"{sorted(documented_children - observed_children)}"
)

log("\nNormalized parent codes:")

for _, row in parent_rules.iterrows():

    log(
        f"  {row['label_or_rule']:35s}"
        f" -> {row['normalized_code']}"
    )

total_violations = 0
undocumented_edges = 0

for child in sorted(
    documented_children | observed_children
):

    parent = child.split(".", 1)[0]

    child_mask = child_sets.apply(
        lambda values: child in values
    )

    parent_mask = parent_sets.apply(
        lambda values: parent in values
    )

    violations = int(
        (child_mask & ~parent_mask).sum()
    )

    total_violations += violations

    if parent not in documented_parents:
        undocumented_edges += 1

    TAXONOMY_RESULTS.append({
        "parent": parent,
        "child": child,
        "parent_documented": parent in documented_parents,
        "child_documented": child in documented_children,
        "child_support": int(child_mask.sum()),
        "supporting_projects": df.loc[
            child_mask, "projectID"
        ].nunique(),
        "hierarchy_violations": violations
    })

# Compare documented and observed support.

for family, rules, parsed in [
    ("characteristic", parent_rules, parent_sets),
    ("subCharacteristic", child_rules, child_sets)
]:

    for _, row in rules.iterrows():

        label = row["normalized_code"]

        expected = row["full_corpus_support"].strip()

        if not expected.isdigit():
            continue

        expected = int(expected)

        observed = int(
            parsed.apply(
                lambda values: label in values
            ).sum()
        )

        if expected != observed:

            SUPPORT_DISCREPANCIES.append({
                "family": family,
                "label": label,
                "codebook_support": expected,
                "observed_support": observed,
                "difference": observed - expected
            })

log(f"\nHierarchy violations     : {total_violations}")
log(f"Undocumented parent edges: {undocumented_edges}")
log(f"Support discrepancies    : {len(SUPPORT_DISCREPANCIES)}")

taxonomy_pass = (
    not unknown_product_parents
    and not (observed_children - documented_children)
    and total_violations == 0
    and undocumented_edges == 0
    and not SUPPORT_DISCREPANCIES
)

log(
    "Taxonomy verification    : "
    + ("PASS" if taxonomy_pass else "REVIEW")
)

save_table(
    "07_corrected_taxonomy_edges.csv",
    TAXONOMY_RESULTS
)

save_table(
    "07_corrected_codebook_support_discrepancies.csv",
    SUPPORT_DISCREPANCIES,
    columns=[
        "family",
        "label",
        "codebook_support",
        "observed_support",
        "difference"
    ]
)

# ============================================================
# 3. IDENTIFY RELIABILITY ARTIFACTS
# ============================================================

log("\n3. RELIABILITY ARTIFACT INVENTORY")
log("-" * 80)

METRIC_FILES = {
    "irr_results_full.csv",
    "irr_results_nonpilot.csv",
    "sensitivity_analysis.csv",
    "expert_agreement.csv",
    "intra_rater_summary.csv",
    "delayed_inter_rater_secondary.csv",
    "text_version_sensitivity.csv",
    "label_counts.csv"
}

ANNOTATION_FILES = {
    "original_rater_annotations.csv",
    "paired_labels.csv",
    "expert_disagreements.csv",
    "changed_labels.csv",
    "ambiguity_reannotation_sample_key.csv",
    "sample_key.csv"
}

selected_artifacts = []

for archive_path in sorted(REPLICATION.glob("*.zip")):

    log(f"\nArchive: {archive_path.name}")

    with zipfile.ZipFile(archive_path) as archive:

        grouped = defaultdict(list)

        for item in archive.infolist():

            if item.is_dir():
                continue

            path = item.filename

            if (
                path.startswith("__MACOSX/")
                or Path(path).name.startswith("._")
                or Path(path).name == ".DS_Store"
            ):
                continue

            if "reliability" not in path.lower():
                continue

            grouped[path].append(item)

        log(f"Unique reliability paths: {len(grouped)}")

        for path, members in sorted(grouped.items()):

            name = Path(path).name

            hashes = {
                sha256(archive.read(member))
                for member in members
            }

            status = (
                "CONSISTENT"
                if len(hashes) == 1
                else "CONFLICTING"
            )

            ARTIFACT_INVENTORY.append({
                "archive": archive_path.name,
                "member_path": path,
                "file_name": name,
                "extension": Path(path).suffix,
                "occurrences": len(members),
                "size_bytes": members[0].file_size,
                "unique_hashes": len(hashes),
                "status": status
            })

            if status == "CONFLICTING":

                log(f"CONFLICTING ARTIFACT: {path}")
                continue

            if name in METRIC_FILES | ANNOTATION_FILES:

                selected_artifacts.append({
                    "archive": archive_path.name,
                    "member_path": path,
                    "file_name": name,
                    "sha256": next(iter(hashes)),
                    "data": archive.read(members[0])
                })

                log(f"  Selected: {path}")

log(
    f"\nSelected reliability artifacts: "
    f"{len(selected_artifacts)}"
)

# ============================================================
# 4. INSPECT PUBLISHED RELIABILITY RESULTS
# ============================================================

log("\n4. PUBLISHED RELIABILITY RESULTS")
log("-" * 80)

seen_content = set()

for artifact in selected_artifacts:

    name = artifact["file_name"]

    if name not in METRIC_FILES:
        continue

    content_hash = artifact["sha256"]

    if content_hash in seen_content:
        continue

    seen_content.add(content_hash)

    try:

        table, encoding_status = read_csv_bytes(
            artifact["data"]
        )

    except Exception as error:

        READ_ISSUES.append({
            "archive": artifact["archive"],
            "member_path": artifact["member_path"],
            "error": str(error)
        })

        log(f"ERROR reading {name}: {error}")
        continue

    log("\n" + "=" * 80)
    log(f"RELIABILITY TABLE: {name}")
    log("=" * 80)

    log(f"Archive : {artifact['archive']}")
    log(f"Path    : {artifact['member_path']}")
    log(f"Rows    : {len(table)}")
    log(f"Columns : {len(table.columns)}")
    log(f"Encoding: {encoding_status}")

    log(table.head(40).to_string(index=False))

    if len(table) > 40:
        log("Additional rows preserved in saved table.")

    exported = table.copy()

    exported.insert(
        0,
        "source_member_path",
        artifact["member_path"]
    )

    exported.insert(
        0,
        "source_archive",
        artifact["archive"]
    )

    exported.insert(
        0,
        "source_sha256",
        content_hash
    )

    RELIABILITY_TABLES.append(exported)

    save_table(
        f"07_source_{Path(name).stem}_"
        f"{content_hash[:8]}.csv",
        exported
    )

# ============================================================
# 5. ORIGINAL ANNOTATION SCHEMA INSPECTION
# ============================================================

log("\n5. ORIGINAL RATER ANNOTATION INSPECTION")
log("-" * 80)

seen_content = set()

for artifact in selected_artifacts:

    name = artifact["file_name"]

    if name not in ANNOTATION_FILES:
        continue

    content_hash = artifact["sha256"]

    if content_hash in seen_content:
        continue

    seen_content.add(content_hash)

    try:

        table, encoding_status = read_csv_bytes(
            artifact["data"]
        )

    except Exception as error:

        READ_ISSUES.append({
            "archive": artifact["archive"],
            "member_path": artifact["member_path"],
            "error": str(error)
        })

        log(f"ERROR reading {name}: {error}")
        continue

    log("\n" + "=" * 80)
    log(f"ANNOTATION ARTIFACT: {name}")
    log("=" * 80)

    log(f"Archive : {artifact['archive']}")
    log(f"Path    : {artifact['member_path']}")
    log(f"Rows    : {len(table)}")
    log(f"Columns : {len(table.columns)}")
    log(f"Encoding: {encoding_status}")

    for column in table.columns:

        values = table[column].str.strip()

        nonblank = values[values.ne("")]

        unique_count = nonblank.nunique()

        SCHEMA_PROFILES.append({
            "archive": artifact["archive"],
            "member_path": artifact["member_path"],
            "sha256": content_hash,
            "column": column,
            "rows": len(table),
            "blank_values": int(values.eq("").sum()),
            "unique_nonblank_values": unique_count,
            "encoding_status": encoding_status
        })

        log(
            f"  {column:35s} | "
            f"blank={int(values.eq('').sum()):5d} | "
            f"unique={unique_count:5d}"
        )

        # Show low-cardinality annotation domains.
        # Do not print full requirement texts.

        if unique_count <= 15:

            counts = values.value_counts(
                dropna=False
            )

            for value, count in counts.items():

                VALUE_PROFILES.append({
                    "archive": artifact["archive"],
                    "member_path": artifact["member_path"],
                    "column": column,
                    "value": value,
                    "count": int(count)
                })

            log(f"    Values: {counts.to_dict()}")

    # Inspect potential identifier coverage.

    for column in table.columns:

        normalized = re.sub(
            r"[^a-z0-9]",
            "",
            column.lower()
        )

        if normalized != "requirementid":
            continue

        ids = table[column].str.strip()

        dataset_ids = set(df["requirementID"])

        matched_ids = set(ids) & dataset_ids

        unknown_ids = set(ids) - dataset_ids - {""}

        log(f"\nIdentifier column: {column}")
        log(f"Matched requirement IDs: {len(matched_ids)}")
        log(f"Unknown requirement IDs: {len(unknown_ids)}")
        log(f"Duplicate ID rows: {int(ids.duplicated(keep=False).sum())}")

# ============================================================
# 6. RELIABILITY-RELEVANT DATASET POPULATIONS
# ============================================================

log("\n6. RELIABILITY-RELEVANT DATASET POPULATIONS")
log("-" * 80)

quality_columns = [
    "isConforming",
    "isAtomic",
    "isAmbiguous"
]

applicable = df[quality_columns].isin(
    ["0", "1"]
).all(axis=1)

pilot = df["pilotFlag"].eq("1")

quality_bearing = df["hasQualityProperty"].eq("1")

product_quality = child_sets.apply(bool)

population_masks = {
    "all_entries": pd.Series(True, index=df.index),
    "quality_assessed": applicable,
    "quality_assessed_nonpilot": applicable & ~pilot,
    "quality_assessed_pilot": applicable & pilot,
    "quality_bearing": applicable & quality_bearing,
    "product_quality": applicable & product_quality,
    "product_quality_nonpilot": (
        applicable & product_quality & ~pilot
    )
}

population_results = []

for name, mask in population_masks.items():

    subset = df.loc[mask]

    record = {
        "population": name,
        "records": len(subset),
        "projects": subset["projectID"].nunique(),
        "pilot_records": int(
            subset["pilotFlag"].eq("1").sum()
        )
    }

    for column in quality_columns:

        record[f"{column}_zero"] = int(
            subset[column].eq("0").sum()
        )

        record[f"{column}_one"] = int(
            subset[column].eq("1").sum()
        )

        record[f"{column}_blank"] = int(
            subset[column].eq("").sum()
        )

    population_results.append(record)

population_df = pd.DataFrame(population_results)

log(population_df.to_string(index=False))

# ============================================================
# 7. CODEBOOK VERSION PROVENANCE
# ============================================================

log("\n7. CODEBOOK VERSION PROVENANCE")
log("-" * 80)

archive_path = REPLICATION / "Archive.zip"

with zipfile.ZipFile(archive_path) as archive:

    members = [
        item
        for item in archive.infolist()
        if item.filename == "annotation_codebook/manifest.json"
    ]

    copies = [
        archive.read(item)
        for item in members
    ]

    if not copies:
        raise FileNotFoundError("Codebook manifest missing.")

    if len({sha256(data) for data in copies}) != 1:
        raise ValueError("Conflicting codebook manifests.")

    codebook_manifest = json.loads(
        copies[0].decode("utf-8-sig")
    )

expected_codebook_dataset_hash = (
    codebook_manifest.get("dataset_sha256", "")
)

known_hashes = {
    "zenodo_raw": manifest["source_sha256"],
    "utf8_candidate": actual_hash
}

source_summary_path = (
    TABLE_DIR / "01C_dataset_source_summary.csv"
)

if source_summary_path.exists():

    source_summary = pd.read_csv(
        source_summary_path,
        dtype=str,
        keep_default_na=False
    )

    for _, row in source_summary.iterrows():

        known_hashes[row["source"]] = row["sha256"]

matching_versions = [
    name
    for name, checksum in known_hashes.items()
    if checksum == expected_codebook_dataset_hash
]

log(
    "Codebook source dataset SHA-256: "
    f"{expected_codebook_dataset_hash}"
)

log(f"Matching known versions: {matching_versions}")

if not matching_versions:

    log(
        "REVIEW: Codebook source checksum does not "
        "match the three acquired dataset versions."
    )

    log(
        "Matching taxonomy support is useful evidence, "
        "but does not prove complete version equivalence."
    )

# ============================================================
# 8. SAVE RELIABILITY AUDIT OUTPUTS
# ============================================================

save_table(
    "07_reliability_artifact_inventory.csv",
    ARTIFACT_INVENTORY
)

save_table(
    "07_annotation_schema_profiles.csv",
    SCHEMA_PROFILES
)

save_table(
    "07_annotation_value_profiles.csv",
    VALUE_PROFILES
)

save_table(
    "07_reliability_population_support.csv",
    population_df
)

save_table(
    "07_reliability_artifact_read_issues.csv",
    READ_ISSUES,
    columns=[
        "archive",
        "member_path",
        "error"
    ]
)

if RELIABILITY_TABLES:

    combined = pd.concat(
        RELIABILITY_TABLES,
        ignore_index=True,
        sort=False
    )

    save_table(
        "07_combined_reported_reliability_results.csv",
        combined
    )

# ============================================================
# 9. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("07 | FINAL ANNOTATION RELIABILITY SUMMARY")
log("=" * 80)

log(f"Dataset records              : {len(df)}")
log(f"Quality-assessed requirements: {int(applicable.sum())}")
log(f"Reliability artifact paths   : {len(ARTIFACT_INVENTORY)}")
log(f"Selected artifacts           : {len(selected_artifacts)}")
log(f"Published metric tables      : {len(RELIABILITY_TABLES)}")
log(f"Annotation column profiles   : {len(SCHEMA_PROFILES)}")
log(f"Artifact read issues         : {len(READ_ISSUES)}")
log(f"Hierarchy violations         : {total_violations}")
log(f"Undocumented parent edges    : {undocumented_edges}")
log(f"Codebook support differences : {len(SUPPORT_DISCREPANCIES)}")

log(
    "\nTaxonomy verification: "
    + ("PASS" if taxonomy_pass else "REVIEW")
)

log(
    "Codebook version identity: "
    + ("MATCH" if matching_versions else "UNVERIFIED")
)

log("Published reliability extraction: COMPLETED")
log("Independent reliability recomputation: PENDING")
log("Annotation reliability approval: PENDING")
log("Dataset modeling approval: PENDING")
log("Original files modified: NO")
log("Records removed: 0")
log("Model training: NO")

report_path = (
    REPORT_DIR /
    "07_annotation_reliability_assessment_report.txt"
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED_PATHS + [report_path]:
    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("07 | ANNOTATION RELIABILITY ASSESSMENT COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
