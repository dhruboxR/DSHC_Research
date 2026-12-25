from pathlib import Path
from collections import Counter
from itertools import combinations
from datetime import datetime
import hashlib
import zipfile
import csv
import io
import json

# ============================================================
# 01C | DATASET RECONCILIATION AND UTF-8 CONVERSION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

RAW = ROOT / "dataset/raw/Promise++_full.csv"
REPLICATION = ROOT / "replication"

OUTPUT = ROOT / "dataset/exploration/outputs"
REPORT_DIR = OUTPUT / "reports"
TABLE_DIR = OUTPUT / "tables"
VALIDATED_DIR = OUTPUT / "validated"

for directory in [REPORT_DIR, TABLE_DIR, VALIDATED_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

EXPECTED_ROWS = 3650

SCHEMA = [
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

COLUMN_MAP = {
    "RequirementID": "requirementID",
    "ProjectID": "projectID",
    "RequirementText": "requirementText",
    "ReqType": "requirementType",
    "ConstraintCat": "constraintCategory",
    "hasQualityProperties": "hasQualityProperty",
    "SQuaRECharacteristic": "characteristic",
    "SQuaRESubcharacteristics": "subCharacteristic"
}

REPORT = []
REPAIR_LOG = []
DIFFERENCES = []
COMPARISON_SUMMARY = []
SOURCE_SUMMARY = []

DATASETS = {
    "ZENODO_RAW": RAW.read_bytes()
}


def log(message=""):
    print(message)
    REPORT.append(str(message))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def save_csv(filename, records, columns):

    path = TABLE_DIR / filename

    with path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(records)

    return path


# ============================================================
# 1. LOAD DATASET COPIES
# ============================================================

log("=" * 80)
log("01C | DATASET RECONCILIATION AND UTF-8 CONVERSION")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

archive_sources = [
    (
        "ARCHIVE_DATASET",
        REPLICATION / "Archive.zip",
        "outputs/reliability/inputs/Dataset.csv"
    ),
    (
        "REPLICATION_DATASET",
        REPLICATION / "replication_package.zip",
        "PROMISEpp_OSF_replication_package_2026-07-16/"
        "data/Promise_Plus_Plus_Final.csv"
    )
]

for source, archive_path, member_path in archive_sources:

    with zipfile.ZipFile(archive_path) as archive:

        members = [
            item
            for item in archive.infolist()
            if item.filename == member_path
        ]

        if not members:
            raise FileNotFoundError(member_path)

        copies = [
            archive.read(item)
            for item in members
        ]

        if len({sha256(data) for data in copies}) != 1:

            raise ValueError(
                f"Conflicting archive copies: {source}"
            )

        DATASETS[source] = copies[0]


# ============================================================
# 2. CONTROLLED CHARACTER CONVERSION
# ============================================================

def decode_mixed_utf8(source, data):

    text = data.decode(
        "utf-8",
        errors="surrogateescape"
    )

    converted = []
    position = 0

    for char in text:

        original = char.encode(
            "utf-8",
            errors="surrogateescape"
        )

        if 0xDC80 <= ord(char) <= 0xDCFF:

            byte_value = original[0]

            if byte_value not in {0xA9, 0xE2}:

                raise ValueError(
                    f"Unexpected invalid byte: "
                    f"{source}, {position}, "
                    f"0x{byte_value:02X}"
                )

            replacement = chr(byte_value)

            status = (
                "CONTEXT_SUPPORTED"
                if byte_value == 0xA9
                else "SEMANTICALLY_UNRESOLVED"
            )

            context = data[
                max(0, position - 50):
                min(len(data), position + 51)
            ]

            REPAIR_LOG.append({
                "source": source,
                "byte_offset": position,
                "original_byte": f"0x{byte_value:02X}",
                "converted_character": replacement,
                "unicode_codepoint": (
                    f"U+{ord(replacement):04X}"
                ),
                "status": status,
                "context": repr(
                    context.decode(
                        "utf-8",
                        errors="backslashreplace"
                    )
                )
            })

            converted.append(replacement)

        else:

            converted.append(char)

        position += len(original)

    result = "".join(converted)

    # Confirm that the result is valid UTF-8.
    result.encode("utf-8", errors="strict")

    return result


# ============================================================
# 3. PARSE AND STANDARDIZE COLUMN NAMES
# ============================================================

def parse_dataset(source, text):

    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=",",
        quotechar='"',
        strict=True
    )

    original_header = next(reader)

    header = [
        COLUMN_MAP.get(column, column)
        for column in original_header
    ]

    if header != SCHEMA:

        raise ValueError(
            f"Unexpected schema in {source}: {header}"
        )

    records = []

    for index, row in enumerate(reader, start=1):

        if len(row) != len(SCHEMA):

            raise ValueError(
                f"Malformed row in {source}: {index}"
            )

        records.append(
            dict(zip(SCHEMA, row))
        )

    if len(records) != EXPECTED_ROWS:

        raise ValueError(
            f"Unexpected row count in {source}: "
            f"{len(records)}"
        )

    ids = [
        row["requirementID"]
        for row in records
    ]

    if any(not value.strip() for value in ids):

        raise ValueError(
            f"Blank requirement ID in {source}"
        )

    if len(set(ids)) != len(ids):

        raise ValueError(
            f"Duplicate requirement IDs in {source}"
        )

    return records


log("\n1. DATASET PARSING AND SCHEMA VERIFICATION")
log("-" * 80)

PARSED = {}

for source, data in DATASETS.items():

    decoded = decode_mixed_utf8(source, data)
    records = parse_dataset(source, decoded)

    PARSED[source] = records

    projects = {
        row["projectID"]
        for row in records
    }

    conversions = sum(
        record["source"] == source
        for record in REPAIR_LOG
    )

    SOURCE_SUMMARY.append({
        "source": source,
        "sha256": sha256(data),
        "rows": len(records),
        "columns": len(SCHEMA),
        "unique_requirement_ids": len(records),
        "unique_project_values": len(projects),
        "character_conversions": conversions,
        "structural_status": "PASS"
    })

    log(f"\nSource: {source}")
    log(f"Rows                 : {len(records)}")
    log(f"Columns              : {len(SCHEMA)}")
    log(f"Unique requirement IDs: {len(records)}")
    log(f"Unique project values : {len(projects)}")
    log(f"Character conversions : {conversions}")
    log("Structural status     : PASS")


# ============================================================
# 4. REQUIREMENT-ID-BASED VERSION COMPARISON
# ============================================================

log("\n2. REQUIREMENT-ID-BASED VERSION COMPARISON")
log("-" * 80)

for source_a, source_b in combinations(PARSED, 2):

    rows_a = PARSED[source_a]
    rows_b = PARSED[source_b]

    indexed_a = {
        row["requirementID"]: row
        for row in rows_a
    }

    indexed_b = {
        row["requirementID"]: row
        for row in rows_b
    }

    ids_a = set(indexed_a)
    ids_b = set(indexed_b)

    common = ids_a & ids_b
    only_a = ids_a - ids_b
    only_b = ids_b - ids_a

    changed_fields = Counter()
    changed_ids = set()
    substantive_ids = set()

    whitespace_differences = 0
    substantive_differences = 0

    log(f"\n{source_a} vs {source_b}")

    log(f"Common IDs : {len(common)}")
    log(f"Only in A  : {len(only_a)}")
    log(f"Only in B  : {len(only_b)}")

    for requirement_id in sorted(common):

        record_a = indexed_a[requirement_id]
        record_b = indexed_b[requirement_id]

        for column in SCHEMA:

            value_a = record_a[column]
            value_b = record_b[column]

            if value_a == value_b:
                continue

            changed_ids.add(requirement_id)
            changed_fields[column] += 1

            if value_a.strip() == value_b.strip():

                difference_type = "OUTER_WHITESPACE"
                whitespace_differences += 1

            else:

                difference_type = "CONTENT_DIFFERENCE"
                substantive_differences += 1
                substantive_ids.add(requirement_id)

            DIFFERENCES.append({
                "source_a": source_a,
                "source_b": source_b,
                "requirementID": requirement_id,
                "column": column,
                "value_a": value_a,
                "value_b": value_b,
                "difference_type": difference_type
            })

    for requirement_id in sorted(only_a):

        DIFFERENCES.append({
            "source_a": source_a,
            "source_b": source_b,
            "requirementID": requirement_id,
            "column": "",
            "value_a": "PRESENT",
            "value_b": "ABSENT",
            "difference_type": "MISSING_IN_B"
        })

    for requirement_id in sorted(only_b):

        DIFFERENCES.append({
            "source_a": source_a,
            "source_b": source_b,
            "requirementID": requirement_id,
            "column": "",
            "value_a": "ABSENT",
            "value_b": "PRESENT",
            "difference_type": "MISSING_IN_A"
        })

    same_order = (
        [row["requirementID"] for row in rows_a]
        ==
        [row["requirementID"] for row in rows_b]
    )

    log(f"Same record order       : {same_order}")
    log(f"Changed records         : {len(changed_ids)}")
    log(f"Content-changed records : {len(substantive_ids)}")
    log(f"Whitespace differences  : {whitespace_differences}")
    log(f"Content differences     : {substantive_differences}")

    log("\nDifferences by column:")

    if changed_fields:

        for column, count in changed_fields.items():
            log(f"  {column:25s}: {count}")

    else:
        log("  None")

    COMPARISON_SUMMARY.append({
        "source_a": source_a,
        "source_b": source_b,
        "common_ids": len(common),
        "only_in_a": len(only_a),
        "only_in_b": len(only_b),
        "same_record_order": same_order,
        "changed_records": len(changed_ids),
        "content_changed_records": len(substantive_ids),
        "whitespace_differences": whitespace_differences,
        "content_differences": substantive_differences
    })


# ============================================================
# 5. DISPLAY IDENTIFIED CONTENT DIFFERENCES
# ============================================================

log("\n3. CONTENT DIFFERENCE DETAILS")
log("-" * 80)

content_differences = [
    row for row in DIFFERENCES
    if row["difference_type"] == "CONTENT_DIFFERENCE"
]

for record in content_differences[:25]:

    log(
        f"\n{record['source_a']} "
        f"vs {record['source_b']}"
    )

    log(f"Requirement ID: {record['requirementID']}")
    log(f"Column        : {record['column']}")
    log(f"Value A       : {record['value_a']!r}")
    log(f"Value B       : {record['value_b']!r}")

log(
    f"\nTotal pairwise content difference events: "
    f"{len(content_differences)}"
)


# ============================================================
# 6. LOCATE AFFECTED REQUIREMENT IDS
# ============================================================

log("\n4. CHARACTER CONVERSION REVIEW")
log("-" * 80)

raw_records = PARSED["ZENODO_RAW"]

affected_records = []

for row in raw_records:

    text = row["requirementText"]

    if "©" in text or "â" in text:

        affected_records.append({
            "requirementID": row["requirementID"],
            "projectID": row["projectID"],
            "contains_copyright": "©" in text,
            "contains_a_circumflex": "â" in text,
            "requirementText": text
        })

        log(f"\nRequirement ID: {row['requirementID']}")
        log(f"Project ID    : {row['projectID']}")
        log(f"Text          : {text}")

log(
    f"\nRecords containing review characters: "
    f"{len(affected_records)}"
)

log(
    "Note: character presence alone does not establish "
    "that a record was modified."
)


# ============================================================
# 7. CREATE UTF-8 DATASET CANDIDATE
# ============================================================

log("\n5. UTF-8 DATASET CANDIDATE")
log("-" * 80)

candidate_path = (
    VALIDATED_DIR / "Promise++_utf8_candidate.csv"
)

with candidate_path.open(
    "w",
    encoding="utf-8",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=SCHEMA
    )

    writer.writeheader()
    writer.writerows(raw_records)

# Strict UTF-8 and CSV round-trip validation.

candidate_text = candidate_path.read_bytes().decode(
    "utf-8",
    errors="strict"
)

roundtrip_records = parse_dataset(
    "UTF8_CANDIDATE",
    candidate_text
)

assert roundtrip_records == raw_records, (
    "Candidate round-trip comparison failed"
)

log("Source version       : ZENODO_RAW")
log(f"Rows                 : {len(roundtrip_records)}")
log(f"Columns              : {len(SCHEMA)}")
log("UTF-8 decoding       : PASS")
log("CSV structure        : PASS")
log("Round-trip comparison: PASS")
log("Records discarded    : 0")
log("Annotation changes   : 0")
log("Whitespace cleaned   : NO")
log("Record order changed : NO")

candidate_sha = sha256(
    candidate_path.read_bytes()
)

log(f"Candidate SHA-256    : {candidate_sha}")


# ============================================================
# 8. SAVE AUDIT TABLES
# ============================================================

paths = []

paths.append(save_csv(
    "01C_dataset_source_summary.csv",
    SOURCE_SUMMARY,
    list(SOURCE_SUMMARY[0].keys())
))

paths.append(save_csv(
    "01C_character_conversion_log.csv",
    REPAIR_LOG,
    [
        "source",
        "byte_offset",
        "original_byte",
        "converted_character",
        "unicode_codepoint",
        "status",
        "context"
    ]
))

paths.append(save_csv(
    "01C_dataset_version_comparison.csv",
    COMPARISON_SUMMARY,
    list(COMPARISON_SUMMARY[0].keys())
))

paths.append(save_csv(
    "01C_record_level_differences.csv",
    DIFFERENCES,
    [
        "source_a",
        "source_b",
        "requirementID",
        "column",
        "value_a",
        "value_b",
        "difference_type"
    ]
))

paths.append(save_csv(
    "01C_character_review_records.csv",
    affected_records,
    [
        "requirementID",
        "projectID",
        "contains_copyright",
        "contains_a_circumflex",
        "requirementText"
    ]
))


# ============================================================
# 9. DATASET PROVENANCE MANIFEST
# ============================================================

manifest = {
    "script": "01C_dataset_reconciliation.py",
    "execution_time": datetime.now().isoformat(),
    "source": str(RAW.relative_to(ROOT)),
    "source_sha256": sha256(DATASETS["ZENODO_RAW"]),
    "candidate": str(
        candidate_path.relative_to(ROOT)
    ),
    "candidate_sha256": candidate_sha,
    "rows": len(roundtrip_records),
    "columns": SCHEMA,
    "records_discarded": 0,
    "annotations_modified": 0,
    "original_files_modified": False,
    "utf8_validation": "PASS",
    "structural_validation": "PASS",
    "semantic_validation": "PENDING",
    "version_approval": "PENDING",
    "dataset_approval": "PENDING",
    "character_conversion_policy": {
        "valid_utf8": "Preserved",
        "0xA9": "U+00A9, context-supported",
        "0xE2": "U+00E2, provisional representation"
    }
}

manifest_path = (
    VALIDATED_DIR / "01C_dataset_provenance_manifest.json"
)

manifest_path.write_text(
    json.dumps(
        manifest,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

log("\n6. FINAL RECONCILIATION SUMMARY")
log("-" * 80)

log(f"Dataset copies inspected : {len(PARSED)}")
log(f"Pairwise comparisons     : {len(COMPARISON_SUMMARY)}")
log(f"Character conversions    : {len(REPAIR_LOG)}")
log(f"Candidate records        : {len(roundtrip_records)}")
log(f"Candidate columns        : {len(SCHEMA)}")

log("\nStructural validation : PASS")
log("UTF-8 validation      : PASS")
log("Semantic validation   : PENDING")
log("Version approval      : PENDING")
log("Dataset approval      : PENDING")
log("Original files changed: NO")

report_path = (
    REPORT_DIR / "01C_dataset_reconciliation_report.txt"
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in paths + [
    candidate_path,
    manifest_path,
    report_path
]:

    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("01C | DATASET RECONCILIATION COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
