from pathlib import Path
from collections import Counter
from datetime import datetime
from itertools import combinations
import hashlib
import zipfile
import csv
import io

# ============================================================
# 01B | FORENSIC CSV AND ENCODING DIAGNOSTICS
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

RAW = ROOT / "dataset/raw/Promise++_full.csv"
REPLICATION = ROOT / "replication"

OUTPUT = ROOT / "dataset/exploration/outputs"
REPORT_DIR = OUTPUT / "reports"
TABLE_DIR = OUTPUT / "tables"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_ROWS = 3650
EXPECTED_COLUMNS = 13

REPORT = []
ENCODING_RESULTS = []
INVALID_BYTES = []
MALFORMED_RECORDS = []
VERSION_DIFFERENCES = []
HEADER_RESULTS = []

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


log("=" * 80)
log("01B | FORENSIC CSV AND ENCODING DIAGNOSTICS")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")


# ============================================================
# 1. LOAD ARCHIVED DATASET COPIES
# ============================================================

log("\n1. DATASET COPY INVENTORY")
log("-" * 80)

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
            sha256(data)
            for data in versions
        }

        if len(hashes) != 1:
            raise ValueError(
                f"Conflicting archive members: {member_path}"
            )

        DATASETS[source] = versions[0]


for source, data in DATASETS.items():

    log(f"\nSource : {source}")
    log(f"Bytes  : {len(data)}")
    log(f"SHA256 : {sha256(data)}")
    log(f"BOM    : {data.startswith(bytes.fromhex('EFBBBF'))}")
    log(f"CRLF   : {data.count(b'\\r\\n')}")
    log(f"LF     : {data.count(b'\\n')}")
    log(f"NUL    : {data.count(bytes([0]))}")


# ============================================================
# 2. INVALID UTF-8 BYTE DIAGNOSTICS
# ============================================================

log("\n2. INVALID UTF-8 BYTE DIAGNOSTICS")
log("-" * 80)

for source, data in DATASETS.items():

    decoded = data.decode(
        "utf-8",
        errors="surrogateescape"
    )

    position = 0
    invalid_count = 0

    log(f"\nSource: {source}")

    for char in decoded:

        encoded = char.encode(
            "utf-8",
            errors="surrogateescape"
        )

        if 0xDC80 <= ord(char) <= 0xDCFF:

            invalid_count += 1

            start = max(0, position - 45)
            end = min(len(data), position + 46)

            context = data[start:end]

            physical_line = (
                data.count(b"\n", 0, position) + 1
            )

            record = {
                "source": source,
                "byte_offset": position,
                "physical_line": physical_line,
                "invalid_byte_hex": encoded.hex(),
                "context_hex": context.hex(" "),
                "context_utf8_escaped": repr(
                    context.decode(
                        "utf-8",
                        errors="backslashreplace"
                    )
                )
            }

            INVALID_BYTES.append(record)

            if invalid_count <= 15:

                log(
                    f"Offset={position}, "
                    f"line={physical_line}, "
                    f"byte=0x{encoded.hex()}"
                )

                log(
                    "Context: "
                    + record["context_utf8_escaped"]
                )

        position += len(encoded)

    log(f"Invalid UTF-8 bytes: {invalid_count}")


# ============================================================
# 3. EXPLICIT ENCODING AND DELIMITER TESTS
# ============================================================

log("\n3. ENCODING AND DELIMITER TESTS")
log("-" * 80)

ENCODINGS = [
    "utf-8-sig",
    "utf-8",
    "cp1252",
    "iso-8859-1",
    "mac_roman"
]

DELIMITERS = [",", ";", "\t", "|"]

STRUCTURAL_CANDIDATES = {}

for source, data in DATASETS.items():

    log(f"\nSource: {source}")

    for encoding in ENCODINGS:

        try:
            text = data.decode(
                encoding,
                errors="strict"
            )

        except UnicodeError as error:

            ENCODING_RESULTS.append({
                "source": source,
                "encoding": encoding,
                "delimiter": "",
                "status": "DECODE_FAIL",
                "rows": "",
                "columns": "",
                "malformed_rows": "",
                "error": str(error)
            })

            continue

        for delimiter in DELIMITERS:

            try:

                reader = csv.reader(
                    io.StringIO(text, newline=""),
                    delimiter=delimiter,
                    quotechar='"',
                    doublequote=True,
                    strict=True
                )

                header = next(reader, [])

                row_count = 0
                malformed = 0
                parsed_rows = []

                for row in reader:

                    row_count += 1
                    parsed_rows.append(row)

                    if len(row) != len(header):
                        malformed += 1

                structurally_valid = (
                    row_count == EXPECTED_ROWS
                    and len(header) == EXPECTED_COLUMNS
                    and malformed == 0
                )

                status = (
                    "STRUCTURAL_PASS"
                    if structurally_valid
                    else "STRUCTURAL_FAIL"
                )

                ENCODING_RESULTS.append({
                    "source": source,
                    "encoding": encoding,
                    "delimiter": repr(delimiter),
                    "status": status,
                    "rows": row_count,
                    "columns": len(header),
                    "malformed_rows": malformed,
                    "error": ""
                })

                if len(header) == EXPECTED_COLUMNS:

                    log(
                        f"{encoding:12s} "
                        f"delimiter={delimiter!r:5s} "
                        f"rows={row_count:5d} "
                        f"columns={len(header):2d} "
                        f"malformed={malformed:3d}"
                    )

                if structurally_valid:

                    STRUCTURAL_CANDIDATES[
                        (source, encoding, delimiter)
                    ] = [header] + parsed_rows

            except csv.Error as error:

                ENCODING_RESULTS.append({
                    "source": source,
                    "encoding": encoding,
                    "delimiter": repr(delimiter),
                    "status": "PARSE_FAIL",
                    "rows": "",
                    "columns": "",
                    "malformed_rows": "",
                    "error": str(error)
                })


# ============================================================
# 4. RAW CSV STRUCTURAL DIAGNOSTICS
# ============================================================

# Surrogateescape preserves undecodable bytes without
# replacing them. This is for diagnostics only.

log("\n4. RAW CSV STRUCTURAL DIAGNOSTICS")
log("-" * 80)

for source, data in DATASETS.items():

    log(f"\nSource: {source}")

    text = data.decode(
        "utf-8",
        errors="surrogateescape"
    )

    physical_lines = io.StringIO(
        text,
        newline=""
    ).readlines()

    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=",",
        quotechar='"',
        doublequote=True,
        strict=True
    )

    try:

        header = next(reader, [])
        previous_line = reader.line_num

        log(f"Header columns: {len(header)}")

        for index, column in enumerate(header, start=1):

            log(f"  {index:02d}. {column!r}")

            HEADER_RESULTS.append({
                "source": source,
                "column_index": index,
                "column_name": ascii(column)
            })

        field_counts = Counter()
        malformed_count = 0
        record_count = 0

        for index, row in enumerate(reader, start=1):

            start_line = previous_line + 1
            end_line = reader.line_num

            previous_line = end_line
            record_count += 1

            field_counts[len(row)] += 1

            if len(row) == len(header):
                continue

            malformed_count += 1

            raw_record = "".join(
                physical_lines[start_line - 1:end_line]
            )

            MALFORMED_RECORDS.append({
                "source": source,
                "record_number": index,
                "physical_start_line": start_line,
                "physical_end_line": end_line,
                "expected_fields": len(header),
                "actual_fields": len(row),
                "first_field": ascii(row[0]) if row else "",
                "parsed_fields": ascii(row),
                "raw_record": ascii(raw_record)
            })

            if malformed_count <= 8:

                log(
                    f"\nMalformed record {index}: "
                    f"{len(row)} fields"
                )

                log(
                    f"Physical lines: "
                    f"{start_line}-{end_line}"
                )

                log(f"Fields: {ascii(row)}")

        log(f"\nParsed records: {record_count}")
        log(f"Malformed records: {malformed_count}")
        log(f"Field count distribution: {dict(field_counts)}")

    except csv.Error as error:

        log(
            f"Strict parser error at "
            f"physical line {reader.line_num}: {error}"
        )


# ============================================================
# 5. DATASET BYTE-LEVEL COMPARISON
# ============================================================

log("\n5. DATASET BYTE-LEVEL COMPARISON")
log("-" * 80)

for (name_a, data_a), (name_b, data_b) in combinations(
    DATASETS.items(),
    2
):

    log(f"\n{name_a} vs {name_b}")

    exact_match = data_a == data_b

    normalized_a = data_a.replace(b"\r\n", b"\n")
    normalized_b = data_b.replace(b"\r\n", b"\n")

    newline_match = normalized_a == normalized_b

    aligned_differences = sum(
        a != b
        for a, b in zip(data_a, data_b)
    )

    log(f"Exact match: {exact_match}")
    log(f"Match after newline normalization: {newline_match}")
    log(f"Byte length difference: {len(data_a) - len(data_b)}")

    log(
        "Aligned byte mismatches: "
        f"{aligned_differences}"
    )

    log(
        "Note: aligned mismatches are not an "
        "edit-distance measurement."
    )

    # Compare physical lines only when their counts agree.

    lines_a = data_a.splitlines()
    lines_b = data_b.splitlines()

    log(
        f"Physical line counts: "
        f"{len(lines_a)} vs {len(lines_b)}"
    )

    if len(lines_a) == len(lines_b):

        differences = 0

        for index, (line_a, line_b) in enumerate(
            zip(lines_a, lines_b),
            start=1
        ):

            if line_a == line_b:
                continue

            differences += 1

            record = {
                "source_a": name_a,
                "source_b": name_b,
                "physical_line": index,
                "content_a": repr(line_a),
                "content_b": repr(line_b)
            }

            VERSION_DIFFERENCES.append(record)

            if differences <= 5:

                log(f"\nDifferent physical line: {index}")
                log(f"A: {repr(line_a)}")
                log(f"B: {repr(line_b)}")

        log(f"\nDifferent physical lines: {differences}")

    else:

        log(
            "Physical line comparison skipped: "
            "line counts differ."
        )


# ============================================================
# 6. SAVE DIAGNOSTIC OUTPUTS
# ============================================================

paths = []

paths.append(save_csv(
    "01B_encoding_delimiter_tests.csv",
    ENCODING_RESULTS,
    [
        "source", "encoding", "delimiter",
        "status", "rows", "columns",
        "malformed_rows", "error"
    ]
))

paths.append(save_csv(
    "01B_invalid_utf8_bytes.csv",
    INVALID_BYTES,
    [
        "source", "byte_offset", "physical_line",
        "invalid_byte_hex", "context_hex",
        "context_utf8_escaped"
    ]
))

paths.append(save_csv(
    "01B_malformed_records.csv",
    MALFORMED_RECORDS,
    [
        "source", "record_number",
        "physical_start_line", "physical_end_line",
        "expected_fields", "actual_fields",
        "first_field", "parsed_fields", "raw_record"
    ]
))

paths.append(save_csv(
    "01B_dataset_version_differences.csv",
    VERSION_DIFFERENCES,
    [
        "source_a", "source_b", "physical_line",
        "content_a", "content_b"
    ]
))

paths.append(save_csv(
    "01B_dataset_headers.csv",
    HEADER_RESULTS,
    [
        "source", "column_index", "column_name"
    ]
))


# ============================================================
# 7. FINAL SUMMARY
# ============================================================

log("\n6. FINAL DIAGNOSTIC SUMMARY")
log("-" * 80)

log(f"Dataset copies inspected : {len(DATASETS)}")
log(f"Invalid UTF-8 byte events: {len(INVALID_BYTES)}")
log(f"Malformed record events : {len(MALFORMED_RECORDS)}")
log(f"Version difference events: {len(VERSION_DIFFERENCES)}")

log(
    f"Structurally valid candidates: "
    f"{len(STRUCTURAL_CANDIDATES)}"
)

for source, encoding, delimiter in STRUCTURAL_CANDIDATES:

    log(
        f"  {source} | "
        f"{encoding} | "
        f"delimiter={delimiter!r}"
    )

log("\nEncoding approved      : PENDING")
log("Dataset version approved: PENDING")
log("Dataset repaired        : NO")
log("Original files modified : NO")
log("Archives extracted      : NO")

report_path = (
    REPORT_DIR / "01B_forensic_csv_diagnostics_report.txt"
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in paths + [report_path]:

    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("01B | FORENSIC CSV DIAGNOSTICS COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
