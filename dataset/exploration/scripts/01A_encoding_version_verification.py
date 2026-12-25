from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import zipfile
import csv
import io
import json

# ============================================================
# 01A | DATASET ENCODING AND VERSION VERIFICATION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

RAW = ROOT / "dataset/raw/Promise++_full.csv"
REPLICATION = ROOT / "replication"

OUTPUT = ROOT / "dataset/exploration/outputs"
REPORT_DIR = OUTPUT / "reports"
TABLE_DIR = OUTPUT / "tables"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

ENCODINGS = [
    "utf-8-sig",
    "utf-8",
    "cp1252",
    "iso-8859-1",
    "mac_roman"
]

REPORT = []
ENCODING_RESULTS = []
VERSION_RESULTS = []
DUPLICATE_RESULTS = []

EXPECTED_ROWS = 3650


def log(message=""):
    print(message)
    REPORT.append(str(message))


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def save_csv(path, records, columns):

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


def inspect_encoding(data, encoding):

    result = {
        "encoding": encoding,
        "decode_status": "FAIL",
        "parse_status": "NOT_TESTED",
        "delimiter": "",
        "rows": None,
        "columns": None,
        "malformed_rows": None,
        "replacement_characters": None,
        "control_characters": None,
        "error": ""
    }

    try:
        text = data.decode(
            encoding,
            errors="strict"
        )

        result["decode_status"] = "PASS"

    except UnicodeError as error:

        result["error"] = str(error)

        return result, None

    try:

        try:
            dialect = csv.Sniffer().sniff(
                text[:32768],
                delimiters=",;\t"
            )
        except csv.Error:
            dialect = csv.excel

        reader = csv.reader(
            io.StringIO(text, newline=""),
            dialect=dialect,
            strict=True
        )

        rows = list(reader)

        if not rows:
            raise ValueError("Empty CSV")

        header = rows[0]
        records = rows[1:]

        malformed = sum(
            len(row) != len(header)
            for row in records
        )

        controls = sum(
            (
                ord(char) < 32
                and char not in "\n\r\t"
            )
            or 127 <= ord(char) <= 159
            for char in text
        )

        result.update({
            "parse_status": (
                "PASS" if malformed == 0
                else "MALFORMED"
            ),
            "delimiter": repr(dialect.delimiter),
            "rows": len(records),
            "columns": len(header),
            "malformed_rows": malformed,
            "replacement_characters": text.count("\ufffd"),
            "control_characters": controls
        })

        return result, rows

    except (csv.Error, ValueError) as error:

        result["parse_status"] = "FAIL"
        result["error"] = str(error)

        return result, None


def canonical_hash(rows):

    # Compare parsed content rather than file formatting.
    serialized = json.dumps(
        rows,
        ensure_ascii=False,
        separators=(",", ":")
    )

    return checksum(serialized.encode("utf-8"))


# ============================================================
# 1. RAW DATASET ENCODING
# ============================================================

log("=" * 80)
log("01A | DATASET ENCODING AND VERSION VERIFICATION")
log("=" * 80)

log(f"Execution time : {datetime.now().isoformat()}")
log(f"Dataset        : {RAW}")

raw_bytes = RAW.read_bytes()

log("\n1. RAW DATASET ENCODING")
log("-" * 80)

valid_candidates = {}

for encoding in ENCODINGS:

    result, rows = inspect_encoding(
        raw_bytes,
        encoding
    )

    ENCODING_RESULTS.append(result)

    log(f"\nEncoding   : {encoding}")
    log(f"Decoding   : {result['decode_status']}")
    log(f"CSV parsing: {result['parse_status']}")

    if rows is not None:

        log(f"Rows       : {result['rows']}")
        log(f"Columns    : {result['columns']}")
        log(f"Malformed  : {result['malformed_rows']}")
        log(f"Controls   : {result['control_characters']}")

        if result["parse_status"] == "PASS":
            valid_candidates[encoding] = rows

    if result["error"]:
        log(f"Error      : {result['error']}")


# ============================================================
# 2. ENCODING CANDIDATE COMPARISON
# ============================================================

log("\n2. ENCODING CANDIDATE COMPARISON")
log("-" * 80)

for encoding, rows in valid_candidates.items():

    log(f"\nEncoding: {encoding}")
    log(f"Canonical SHA-256: {canonical_hash(rows)}")

    log("Header:")

    for index, column in enumerate(rows[0], start=1):
        log(f"  {index:02d}. {column}")

    log("Non-ASCII text examples:")

    shown = 0

    for row in rows[1:]:

        for value in row:

            if any(ord(char) > 127 for char in value):

                log(f"  {value[:220]!r}")
                shown += 1

                if shown >= 5:
                    break

        if shown >= 5:
            break


# ============================================================
# 3. ARCHIVE DUPLICATE MEMBER AUDIT
# ============================================================

log("\n3. ARCHIVE DUPLICATE MEMBER AUDIT")
log("-" * 80)

dataset_copies = []

for path in sorted(REPLICATION.glob("*.zip")):

    with zipfile.ZipFile(path) as archive:

        members = [
            item for item in archive.infolist()
            if not item.is_dir()
        ]

        metadata = [
            item for item in members
            if item.filename.startswith("__MACOSX/")
            or Path(item.filename).name == ".DS_Store"
            or Path(item.filename).name.startswith("._")
        ]

        clean_members = [
            item for item in members
            if item not in metadata
        ]

        grouped = defaultdict(list)

        for item in clean_members:
            grouped[item.filename].append(item)

        repeated = {
            name: items
            for name, items in grouped.items()
            if len(items) > 1
        }

        log(f"\nArchive: {path.name}")
        log(f"Total entries       : {len(members)}")
        log(f"Metadata entries    : {len(metadata)}")
        log(f"Research entries    : {len(clean_members)}")
        log(f"Unique research paths: {len(grouped)}")
        log(f"Repeated paths      : {len(repeated)}")

        conflicting = 0

        for name, items in repeated.items():

            hashes = {
                checksum(archive.read(item))
                for item in items
            }

            status = (
                "IDENTICAL"
                if len(hashes) == 1
                else "CONFLICTING"
            )

            if status == "CONFLICTING":

                conflicting += 1
                log(f"  CONFLICTING: {name}")

            DUPLICATE_RESULTS.append({
                "archive": path.name,
                "member_path": name,
                "occurrences": len(items),
                "unique_content_hashes": len(hashes),
                "status": status
            })

        log(f"Conflicting paths   : {conflicting}")

        # Locate dataset copies without extracting archives.

        for item in clean_members:

            name = Path(item.filename).name.lower()

            if name in {
                "dataset.csv",
                "promise_plus_plus_final.csv",
                "promise++_full.csv"
            }:

                dataset_copies.append((
                    f"{path.name}::{item.filename}",
                    archive.read(item)
                ))


# ============================================================
# 4. DATASET VERSION COMPARISON
# ============================================================

log("\n4. DATASET VERSION COMPARISON")
log("-" * 80)

raw_sha = checksum(raw_bytes)

seen = set()

for source, data in dataset_copies:

    file_sha = checksum(data)

    key = (source, file_sha)

    if key in seen:
        continue

    seen.add(key)

    log(f"\nSource: {source}")
    log(f"Bytes : {len(data)}")
    log(f"SHA256: {file_sha}")

    byte_match = file_sha == raw_sha

    log(f"Exact byte match: {byte_match}")

    semantic_matches = []

    for copy_encoding in ENCODINGS:

        result, copy_rows = inspect_encoding(
            data,
            copy_encoding
        )

        if (
            copy_rows is None
            or result["parse_status"] != "PASS"
        ):
            continue

        copy_hash = canonical_hash(copy_rows)

        for raw_encoding, raw_rows in valid_candidates.items():

            if copy_hash == canonical_hash(raw_rows):

                semantic_matches.append(
                    f"{raw_encoding} <-> {copy_encoding}"
                )

    log(
        "Parsed content matches: "
        f"{len(semantic_matches)}"
    )

    for match in semantic_matches:
        log(f"  {match}")

    VERSION_RESULTS.append({
        "source": source,
        "size_bytes": len(data),
        "sha256": file_sha,
        "exact_byte_match": byte_match,
        "parsed_content_match": bool(semantic_matches),
        "matching_encodings": "; ".join(semantic_matches)
    })


# ============================================================
# 5. SAVE OUTPUTS
# ============================================================

encoding_path = (
    TABLE_DIR / "01A_encoding_candidates.csv"
)

version_path = (
    TABLE_DIR / "01A_dataset_version_comparison.csv"
)

duplicate_path = (
    TABLE_DIR / "01A_archive_duplicate_members.csv"
)

save_csv(
    encoding_path,
    ENCODING_RESULTS,
    list(ENCODING_RESULTS[0].keys())
)

save_csv(
    version_path,
    VERSION_RESULTS,
    [
        "source",
        "size_bytes",
        "sha256",
        "exact_byte_match",
        "parsed_content_match",
        "matching_encodings"
    ]
)

save_csv(
    duplicate_path,
    DUPLICATE_RESULTS,
    [
        "archive",
        "member_path",
        "occurrences",
        "unique_content_hashes",
        "status"
    ]
)


# ============================================================
# 6. FINAL SUMMARY
# ============================================================

log("\n5. FINAL SUMMARY")
log("-" * 80)

log(f"Compatible encodings : {len(valid_candidates)}")

for encoding, rows in valid_candidates.items():

    log(
        f"  {encoding}: "
        f"{len(rows) - 1} rows, "
        f"{len(rows[0])} columns"
    )

matching_rows = [
    encoding
    for encoding, rows in valid_candidates.items()
    if len(rows) - 1 == EXPECTED_ROWS
]

log(f"Published row count  : {EXPECTED_ROWS}")
log(f"Matching encodings   : {matching_rows}")
log(f"Dataset copies found : {len(VERSION_RESULTS)}")

log("\nEncoding approved    : PENDING REVIEW")
log("Dataset approved     : NO")
log("Original files changed: NO")
log("Archives extracted   : NO")

report_path = (
    REPORT_DIR / "01A_encoding_version_report.txt"
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in [
    encoding_path,
    version_path,
    duplicate_path,
    report_path
]:
    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("01A | ENCODING AND VERSION VERIFICATION COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
