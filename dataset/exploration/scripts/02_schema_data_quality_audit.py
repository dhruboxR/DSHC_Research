from pathlib import Path
from collections import Counter
from datetime import datetime
import hashlib
import json
import pandas as pd

# ============================================================
# 02 | SCHEMA AND DATA QUALITY AUDIT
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

REPORT_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_ROWS = 3650
EXPECTED_PROJECTS = 88

EXPECTED_SCHEMA = [
    "requirementID",
    "projectID",
    "requirementText",
    "_OriginalClass_",
    "pilotFlag",
    "requirementType",
    "constraintCategory",
    "isConforming",
    "isAtomic",
    "isAmbiguous",
    "hasQualityProperty",
    "characteristic",
    "subCharacteristic"
]

BINARY_COLUMNS = [
    "pilotFlag",
    "isConforming",
    "isAtomic",
    "isAmbiguous",
    "hasQualityProperty"
]

CORE_COLUMNS = [
    "requirementID",
    "projectID",
    "requirementText",
    "_OriginalClass_",
    "pilotFlag"
]

REPORT = []
SCHEMA_RESULTS = []
VALUE_RESULTS = []
ISSUES = []
APPLICABILITY_RESULTS = []


def log(message=""):
    print(message)
    REPORT.append(str(message))


def percentage(count, total):

    return round(
        100 * count / total, 4
    ) if total else 0.0


def register_issue(
    issue_type,
    severity,
    column,
    mask,
    description
):

    affected = df.loc[
        mask,
        ["requirementID", "projectID"]
    ]

    for index, row in affected.iterrows():

        ISSUES.append({
            "issue_type": issue_type,
            "severity": severity,
            "requirementID": row["requirementID"],
            "projectID": row["projectID"],
            "column": column,
            "observed_value": df.at[index, column],
            "description": description
        })


log("=" * 80)
log("02 | SCHEMA AND DATA QUALITY AUDIT")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")


# ============================================================
# 1. DATASET PROVENANCE VALIDATION
# ============================================================

log("\n1. DATASET PROVENANCE VALIDATION")
log("-" * 80)

manifest = json.loads(
    MANIFEST.read_text(encoding="utf-8")
)

actual_hash = hashlib.sha256(
    DATASET.read_bytes()
).hexdigest()

expected_hash = manifest["candidate_sha256"]

if actual_hash != expected_hash:

    raise ValueError(
        "Dataset checksum differs from the "
        "Script 01C provenance manifest."
    )

log(f"Dataset: {DATASET.name}")
log(f"SHA-256: {actual_hash}")
log("Provenance checksum: PASS")


# ============================================================
# 2. LOAD DATASET WITHOUT AUTOMATIC NA CONVERSION
# ============================================================

df = pd.read_csv(
    DATASET,
    encoding="utf-8",
    dtype=str,
    keep_default_na=False,
    na_filter=False
)

if list(df.columns) != EXPECTED_SCHEMA:

    raise ValueError(
        f"Unexpected schema: {list(df.columns)}"
    )

if len(df) != EXPECTED_ROWS:

    raise ValueError(
        f"Unexpected row count: {len(df)}"
    )

# Analytical view only.
# The validated dataset is not modified.

clean = df.apply(
    lambda column: column.str.strip()
)

N = len(df)

log("\n2. DATASET OVERVIEW")
log("-" * 80)

log(f"Rows                 : {N}")
log(f"Columns              : {df.shape[1]}")
log(
    "Unique requirement IDs: "
    f"{clean['requirementID'].nunique()}"
)
log(
    "Unique project IDs    : "
    f"{clean['projectID'].nunique()}"
)
log(
    "Expected project count: "
    f"{EXPECTED_PROJECTS}"
)

log("\nSchema verification: PASS")


# ============================================================
# 3. COLUMN-LEVEL DATA QUALITY
# ============================================================

log("\n3. COLUMN-LEVEL DATA QUALITY")
log("-" * 80)

for column in df.columns:

    values = df[column]
    normalized = clean[column]

    empty = values.eq("")
    blank = normalized.eq("")

    whitespace_only = (
        blank & ~empty
    )

    outer_whitespace = (
        values.ne(normalized)
    )

    nonblank = normalized[~blank]

    result = {
        "column": column,
        "total_rows": N,
        "empty_values": int(empty.sum()),
        "whitespace_only": int(
            whitespace_only.sum()
        ),
        "blank_values": int(blank.sum()),
        "blank_pct": percentage(
            blank.sum(), N
        ),
        "nonblank_values": len(nonblank),
        "unique_raw_values": values.nunique(),
        "unique_nonblank_stripped_values": (
            nonblank.nunique()
        ),
        "outer_whitespace_rows": int(
            outer_whitespace.sum()
        )
    }

    SCHEMA_RESULTS.append(result)

    if outer_whitespace.any():

        register_issue(
            "OUTER_WHITESPACE",
            "INFO",
            column,
            outer_whitespace,
            "Value contains leading or trailing whitespace."
        )

schema_df = pd.DataFrame(SCHEMA_RESULTS)

log(
    schema_df[
        [
            "column",
            "blank_values",
            "blank_pct",
            "unique_nonblank_stripped_values",
            "outer_whitespace_rows"
        ]
    ].to_string(index=False)
)


# ============================================================
# 4. CORE FIELD VALIDATION
# ============================================================

log("\n4. CORE FIELD VALIDATION")
log("-" * 80)

for column in CORE_COLUMNS:

    mask = clean[column].eq("")

    log(
        f"{column:25s} "
        f"blank={int(mask.sum())}"
    )

    if mask.any():

        register_issue(
            "BLANK_CORE_FIELD",
            "HIGH",
            column,
            mask,
            "Core field is blank."
        )

duplicate_ids = clean[
    "requirementID"
].duplicated(keep=False)

log(
    "Duplicate requirement ID rows: "
    f"{int(duplicate_ids.sum())}"
)

if duplicate_ids.any():

    register_issue(
        "DUPLICATE_REQUIREMENT_ID",
        "HIGH",
        "requirementID",
        duplicate_ids,
        "Requirement identifier is not unique."
    )

for column in [
    "requirementID",
    "projectID"
]:

    invalid_id = ~clean[column].str.fullmatch(
        r"\d+"
    )

    log(
        f"Non-numeric {column}: "
        f"{int(invalid_id.sum())}"
    )

    if invalid_id.any():

        register_issue(
            "INVALID_IDENTIFIER",
            "HIGH",
            column,
            invalid_id,
            "Identifier is not a numeric string."
        )


# ============================================================
# 5. BINARY ANNOTATION VALIDATION
# ============================================================

log("\n5. BINARY ANNOTATION VALIDATION")
log("-" * 80)

for column in BINARY_COLUMNS:

    values = clean[column]

    counts = values.value_counts(
        dropna=False
    )

    invalid = (
        ~values.isin(["0", "1", ""])
    )

    log(f"\nColumn: {column}")

    for value, count in counts.items():

        display_value = (
            value if value != ""
            else "<BLANK>"
        )

        log(
            f"  {display_value!r:15s}: "
            f"{count:5d} "
            f"({percentage(count, N):.2f}%)"
        )

    log(
        f"Unexpected values: "
        f"{int(invalid.sum())}"
    )

    if invalid.any():

        register_issue(
            "UNEXPECTED_BINARY_VALUE",
            "REVIEW",
            column,
            invalid,
            "Value falls outside the provisional "
            "binary domain {0, 1, blank}."
        )


# ============================================================
# 6. CATEGORICAL ANNOTATION PROFILES
# ============================================================

log("\n6. CATEGORICAL ANNOTATION PROFILES")
log("-" * 80)

CATEGORICAL_COLUMNS = [
    "_OriginalClass_",
    "pilotFlag",
    "requirementType",
    "constraintCategory",
    "isConforming",
    "isAtomic",
    "isAmbiguous",
    "hasQualityProperty",
    "characteristic",
    "subCharacteristic"
]

for column in CATEGORICAL_COLUMNS:

    counts = clean[column].value_counts(
        dropna=False
    )

    nonblank_total = int(
        clean[column].ne("").sum()
    )

    log(f"\nColumn: {column}")
    log(f"Observed value combinations: {len(counts)}")

    for value, count in counts.items():

        VALUE_RESULTS.append({
            "column": column,
            "value": (
                value if value != ""
                else "<BLANK>"
            ),
            "count": int(count),
            "pct_all_records": percentage(
                count, N
            ),
            "pct_nonblank_records": (
                percentage(count, nonblank_total)
                if value != ""
                else None
            )
        })

    # Full distributions are saved to CSV.
    # Limit terminal output to 15 combinations.

    for value, count in counts.head(15).items():

        display = value or "<BLANK>"

        log(f"  {display:45s}: {count}")

    if len(counts) > 15:

        log(
            f"  ... {len(counts) - 15} "
            "additional combinations saved to CSV."
        )


# ============================================================
# 7. ANNOTATION APPLICABILITY PROFILES
# ============================================================

log("\n7. ANNOTATION APPLICABILITY PROFILES")
log("-" * 80)

ANNOTATION_COLUMNS = [
    "constraintCategory",
    "isConforming",
    "isAtomic",
    "isAmbiguous",
    "hasQualityProperty",
    "characteristic",
    "subCharacteristic"
]

for gate_column in [
    "requirementType",
    "hasQualityProperty"
]:

    log(f"\nGrouping variable: {gate_column}")

    for group_value, group in clean.groupby(
        gate_column,
        sort=True
    ):

        group_size = len(group)

        display_group = (
            group_value or "<BLANK>"
        )

        log(
            f"\n  {display_group}: "
            f"{group_size} records"
        )

        for column in ANNOTATION_COLUMNS:

            if column == gate_column:
                continue

            blank_count = int(
                group[column].eq("").sum()
            )

            nonblank_count = (
                group_size - blank_count
            )

            APPLICABILITY_RESULTS.append({
                "grouping_column": gate_column,
                "group_value": display_group,
                "group_size": group_size,
                "annotation_column": column,
                "blank_count": blank_count,
                "nonblank_count": nonblank_count,
                "nonblank_pct": percentage(
                    nonblank_count,
                    group_size
                )
            })

            log(
                f"    {column:22s} "
                f"nonblank={nonblank_count:5d} "
                f"blank={blank_count:5d}"
            )


# ============================================================
# 8. PROVISIONAL ANNOTATION CONSISTENCY CHECKS
# ============================================================

# These are candidate anomalies, not confirmed errors.
# The annotation codebook must determine their validity.

log("\n8. PROVISIONAL ANNOTATION CONSISTENCY")
log("-" * 80)

quality_positive = clean[
    "hasQualityProperty"
].eq("1")

quality_negative = clean[
    "hasQualityProperty"
].eq("0")

has_parent = clean[
    "characteristic"
].ne("")

has_child = clean[
    "subCharacteristic"
].ne("")

checks = [
    (
        "QUALITY_POSITIVE_WITHOUT_PARENT",
        "characteristic",
        quality_positive & ~has_parent,
        "Quality property marked present but "
        "characteristic is blank."
    ),
    (
        "QUALITY_POSITIVE_WITHOUT_CHILD",
        "subCharacteristic",
        quality_positive & ~has_child,
        "Quality property marked present but "
        "subCharacteristic is blank."
    ),
    (
        "QUALITY_NEGATIVE_WITH_PARENT",
        "characteristic",
        quality_negative & has_parent,
        "Characteristic exists despite negative "
        "quality property indicator."
    ),
    (
        "QUALITY_NEGATIVE_WITH_CHILD",
        "subCharacteristic",
        quality_negative & has_child,
        "Sub-characteristic exists despite negative "
        "quality property indicator."
    ),
    (
        "CHILD_WITHOUT_PARENT",
        "subCharacteristic",
        has_child & ~has_parent,
        "Sub-characteristic exists without "
        "an explicit parent characteristic."
    )
]

for issue_type, column, mask, description in checks:

    count = int(mask.sum())

    log(f"{issue_type:35s}: {count}")

    if count:

        register_issue(
            issue_type,
            "REVIEW",
            column,
            mask,
            description
        )


# ============================================================
# 9. REQUIREMENT TEXT QUALITY
# ============================================================

log("\n9. REQUIREMENT TEXT QUALITY")
log("-" * 80)

texts = df["requirementText"]

text_stats = pd.DataFrame({
    "requirementID": clean["requirementID"],
    "projectID": clean["projectID"],
    "character_count": texts.str.len(),
    "word_count": texts.str.split().str.len(),
    "contains_non_ascii": texts.str.contains(
        r"[^\x00-\x7F]",
        regex=True
    ),
    "contains_replacement_character": (
        texts.str.contains(
            "\ufffd",
            regex=False
        )
    ),
    "contains_control_character": (
        texts.str.contains(
            r"[\x00-\x08\x0B\x0C\x0E-\x1F"
            r"\x7F-\x9F]",
            regex=True
        )
    )
})

length_summary = text_stats[
    ["character_count", "word_count"]
].describe(
    percentiles=[
        0.25, 0.50, 0.75, 0.90, 0.95, 0.99
    ]
)

log(length_summary.round(2).to_string())

for column in [
    "contains_non_ascii",
    "contains_replacement_character",
    "contains_control_character"
]:

    log(
        f"{column:32s}: "
        f"{int(text_stats[column].sum())}"
    )

for column in [
    "contains_replacement_character",
    "contains_control_character"
]:

    register_issue(
        column.upper(),
        "REVIEW",
        "requirementText",
        text_stats[column],
        "Text contains a character requiring review."
    )

# Previously documented uncertain character conversion.

known_encoding_issue = clean[
    "requirementID"
].eq("3234")

register_issue(
    "KNOWN_UNRESOLVED_CHARACTER",
    "REVIEW",
    "requirementText",
    known_encoding_issue,
    "Original byte 0xE2 provisionally represented "
    "as U+00E2 in Script 01C."
)

log("\nFive shortest records:")

for _, row in text_stats.nsmallest(
    5, "word_count"
).iterrows():

    log(
        f"  ID={row['requirementID']} | "
        f"words={row['word_count']}"
    )

log("\nFive longest records:")

for _, row in text_stats.nlargest(
    5, "word_count"
).iterrows():

    log(
        f"  ID={row['requirementID']} | "
        f"words={row['word_count']}"
    )


# ============================================================
# 10. PILOT ANNOTATION PROFILE
# ============================================================

log("\n10. PILOT ANNOTATION PROFILE")
log("-" * 80)

pilot_count = int(
    clean["pilotFlag"].eq("1").sum()
)

nonpilot_count = int(
    clean["pilotFlag"].eq("0").sum()
)

other_pilot_count = (
    N - pilot_count - nonpilot_count
)

log(f"Pilot records    : {pilot_count}")
log(f"Non-pilot records: {nonpilot_count}")
log(f"Other values     : {other_pilot_count}")

pilot_194 = clean.loc[
    clean["requirementID"].eq("194"),
    "pilotFlag"
].tolist()

log(
    f"Requirement 194 pilotFlag: {pilot_194}"
)

log(
    "Published retained pilot count: 199"
)

log(
    "Pilot count comparison: "
    + (
        "MATCH"
        if pilot_count == 199
        else "REVIEW"
    )
)


# ============================================================
# 11. SAVE OUTPUTS
# ============================================================

paths = []

tables = {
    "02_column_quality_profile.csv": schema_df,

    "02_annotation_value_distribution.csv":
        pd.DataFrame(VALUE_RESULTS),

    "02_annotation_applicability.csv":
        pd.DataFrame(APPLICABILITY_RESULTS),

    "02_requirement_text_statistics.csv":
        text_stats,

    "02_text_length_summary.csv":
        length_summary.reset_index(),

    "02_data_quality_issues.csv":
        pd.DataFrame(
            ISSUES,
            columns=[
                "issue_type",
                "severity",
                "requirementID",
                "projectID",
                "column",
                "observed_value",
                "description"
            ]
        )
}

for filename, table in tables.items():

    path = TABLE_DIR / filename

    table.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    paths.append(path)


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

log("\n11. FINAL DATA QUALITY SUMMARY")
log("-" * 80)

issue_counts = Counter(
    record["severity"]
    for record in ISSUES
)

affected_ids = {
    record["requirementID"]
    for record in ISSUES
}

review_ids = {
    record["requirementID"]
    for record in ISSUES
    if record["severity"] in [
        "HIGH", "REVIEW"
    ]
}

log(f"Records                  : {N}")
log(f"Columns                  : {df.shape[1]}")
log(
    "Projects                 : "
    f"{clean['projectID'].nunique()}"
)
log(f"Pilot records            : {pilot_count}")
log(f"Non-pilot records        : {nonpilot_count}")
log(f"Quality issue events     : {len(ISSUES)}")
log(f"High-severity events     : {issue_counts['HIGH']}")
log(f"Review events            : {issue_counts['REVIEW']}")
log(f"Informational events     : {issue_counts['INFO']}")
log(f"Records with any event   : {len(affected_ids)}")
log(f"Records requiring review : {len(review_ids)}")

log(
    "\nIssue events are not equivalent "
    "to confirmed annotation errors."
)

log("\nStructural schema validation: PASS")
log("Annotation semantics        : PENDING CODEBOOK AUDIT")
log("Dataset modeling approval   : PENDING")
log("Records removed             : 0")
log("Dataset modified            : NO")

report_path = (
    REPORT_DIR / "02_schema_data_quality_report.txt"
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in paths + [report_path]:

    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("02 | SCHEMA AND DATA QUALITY AUDIT COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
