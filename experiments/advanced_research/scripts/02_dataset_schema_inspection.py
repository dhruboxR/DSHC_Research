from pathlib import Path
import hashlib
import json
import csv
import re
import zipfile

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

EXT = ROOT / "experiments/advanced_research"

T = EXT / "outputs/tables"
V = EXT / "outputs/validated"
R = EXT / "outputs/reports"

PREVIOUS = (
    V / "01_research_and_dataset_inventory_manifest.json"
)

EXPECTED_PREVIOUS = (
    "0dc91bc135914c6f1da08f83aa7b8d9df"
    "8619637427bedc840c6014965c54b48"
)

SCHEMA_PATH = T / "02_candidate_dataset_schemas.csv"

DETAIL_PATH = T / "02_dataset_schema_fields.csv"

REPORT_PATH = R / "02_dataset_schema_inspection.txt"

MANIFEST_PATH = (
    V / "02_dataset_schema_inspection_manifest.json"
)

for path in [
    SCHEMA_PATH,
    DETAIL_PATH,
    REPORT_PATH,
    MANIFEST_PATH
]:

    if path.exists():

        raise FileExistsError(
            f"Existing artifact: {path}"
        )


# ============================================================
# UTILITIES
# ============================================================

CHECKS = []


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed
    })

    if not passed:

        raise RuntimeError(name)


def decode_header(raw):

    for encoding in [
        "utf-8-sig",
        "utf-8",
        "cp1252",
        "iso-8859-1"
    ]:

        try:

            return raw.decode(encoding), encoding

        except UnicodeDecodeError:

            continue

    raise UnicodeError(
        "Unable to decode dataset header"
    )


# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("02 | MULTI-DATASET SCHEMA INSPECTION")
print("=" * 72)

check(
    "Previous manifest available",
    PREVIOUS.is_file()
)

check(
    "Previous manifest checksum",
    sha256(PREVIOUS) == EXPECTED_PREVIOUS
)

previous = json.loads(
    PREVIOUS.read_text()
)

for item in previous["exported_artifacts"]:

    path = ROOT / item["path"]

    check(
        f"Inventory artifact verified: {path.name}",
        path.is_file()
        and sha256(path) == item["sha256"]
    )

inventory = pd.read_csv(
    T / "01_candidate_dataset_inventory.csv"
)

check(
    "Complete candidate inventory recovered",
    len(inventory) == previous["candidate_files"]
)

print("Stage 01 provenance: PASS")


# ============================================================
# 2. FORMAT-SPECIFIC SCHEMA READERS
# ============================================================

def inspect_csv(path):

    with path.open("rb") as handle:

        raw = handle.readline()

    header, encoding = decode_header(raw)

    delimiter = (
        "\t"
        if path.suffix.lower() == ".tsv"
        else ","
    )

    columns = next(
        csv.reader(
            [header],
            delimiter=delimiter,
            strict=True
        )
    )

    return [{
        "sheet": "",
        "fields": [
            {
                "field": column,
                "declared_type": ""
            }

            for column in columns
        ]
    }], encoding


def inspect_arff(path):

    fields = []

    with path.open("rb") as handle:

        for raw in handle:

            line, _ = decode_header(raw)

            line = line.strip()

            if line.lower().startswith("@data"):

                break

            if not line.lower().startswith(
                "@attribute"
            ):

                continue

            match = re.match(
                r"""^@attribute\s+(?:"([^"]+)"|'([^']+)'|(\S+))\s+(.+)$""",
                line,
                flags=re.IGNORECASE
            )

            if match is None:

                raise ValueError(
                    f"Invalid ARFF attribute: {line}"
                )

            name = next(
                value
                for value in match.groups()[:3]
                if value is not None
            )

            fields.append({
                "field": name,
                "declared_type": match.group(4)
            })

    if not fields:

        raise ValueError(
            "No ARFF attributes recovered"
        )

    return [{
        "sheet": "",
        "fields": fields
    }], "ARFF_HEADER"


def inspect_excel(path):

    results = []

    if path.suffix.lower() == ".xlsx":

        from openpyxl import load_workbook

        workbook = load_workbook(
            path,
            read_only=True,
            data_only=True
        )

        try:

            for sheet in workbook.worksheets:

                row = next(
                    sheet.iter_rows(
                        min_row=1,
                        max_row=1,
                        values_only=True
                    ),
                    ()
                )

                results.append({
                    "sheet": sheet.title,
                    "fields": [
                        {
                            "field": str(value),
                            "declared_type": ""
                        }
                        for value in row
                        if value is not None
                    ]
                })

        finally:

            workbook.close()

    else:

        import xlrd

        workbook = xlrd.open_workbook(
            str(path),
            on_demand=True
        )

        try:

            for sheet_name in workbook.sheet_names():

                sheet = workbook.sheet_by_name(
                    sheet_name
                )

                row = (
                    sheet.row_values(0)
                    if sheet.nrows
                    else []
                )

                results.append({
                    "sheet": sheet_name,
                    "fields": [
                        {
                            "field": str(value),
                            "declared_type": ""
                        }
                        for value in row
                        if value not in ["", None]
                    ]
                })

        finally:

            workbook.release_resources()

    return results, "EXCEL_HEADER"


def inspect_parquet(path):

    import pyarrow.parquet as pq

    schema = pq.read_schema(path)

    return [{
        "sheet": "",
        "fields": [
            {
                "field": field.name,
                "declared_type": str(field.type)
            }
            for field in schema
        ]
    }], "PARQUET_METADATA"


def inspect_zip(path):

    with zipfile.ZipFile(path) as archive:

        entries = [
            info.filename
            for info in archive.infolist()
            if not info.is_dir()
        ]

    return [{
        "sheet": "ARCHIVE_CONTENTS",
        "fields": [
            {
                "field": entry,
                "declared_type": "ARCHIVE_MEMBER"
            }
            for entry in entries
        ]
    }], "ZIP_DIRECTORY_ONLY"


# ============================================================
# 3. CANDIDATE SCHEMA INSPECTION
# ============================================================

schema_records = []

field_records = []

for record in inventory.to_dict("records"):

    path = Path(
        record["path"]
    ).expanduser()

    source = record["source"]

    print(f"\nSOURCE: {source}")
    print("File:", path.name)

    result = {
        "source": source,
        "filename": path.name,
        "path": record["path"],
        "inspection_status": "PENDING",
        "header_encoding": "",
        "schema_units": 0,
        "fields": 0,
        "detail": ""
    }

    try:

        if not path.is_file():

            raise FileNotFoundError(
                str(path)
            )

        suffix = path.suffix.lower()

        if suffix in [".csv", ".tsv"]:

            units, encoding = inspect_csv(path)

        elif suffix == ".arff":

            units, encoding = inspect_arff(path)

        elif suffix in [".xlsx", ".xls"]:

            units, encoding = inspect_excel(path)

        elif suffix == ".parquet":

            units, encoding = inspect_parquet(path)

        elif suffix == ".zip":

            units, encoding = inspect_zip(path)

        else:

            result["inspection_status"] = (
                "SEPARATE_INSPECTION_REQUIRED"
            )

            schema_records.append(result)

            print("Status: SEPARATE INSPECTION REQUIRED")

            continue

        result["inspection_status"] = (
            "ARCHIVE_DIRECTORY_INSPECTED"
            if suffix == ".zip"
            else "SCHEMA_INSPECTED"
        )

        result["header_encoding"] = encoding

        result["schema_units"] = len(units)

        result["fields"] = sum(
            len(unit["fields"])
            for unit in units
        )

        for unit in units:

            for index, field in enumerate(
                unit["fields"],
                1
            ):

                field_records.append({

                    "source": source,

                    "filename": path.name,

                    "path": record["path"],

                    "sheet": unit["sheet"],

                    "field_position": index,

                    "field": field["field"],

                    "declared_type": field["declared_type"]

                })

        print(
            "Status:",
            result["inspection_status"]
        )

        print("Fields:", result["fields"])

        if suffix != ".zip":

            for unit in units:

                print(
                    "Columns:",
                    [
                        field["field"]
                        for field in unit["fields"]
                    ]
                )

        else:

            print(
                "Archive members listed:",
                result["fields"]
            )

    except ImportError as error:

        result["inspection_status"] = (
            "OPTIONAL_DEPENDENCY_MISSING"
        )

        result["detail"] = str(error)

        print("Status:", result["inspection_status"])

    except Exception as error:

        result["inspection_status"] = (
            "INSPECTION_REQUIRES_RECONCILIATION"
        )

        result["detail"] = (
            f"{type(error).__name__}: {error}"
        )

        print("Status:", result["inspection_status"])

        print("Details:", result["detail"])

    schema_records.append(result)


# ============================================================
# 4. VALIDATION
# ============================================================

schemas = pd.DataFrame(
    schema_records
)

fields = pd.DataFrame(
    field_records
)

check(
    "Every candidate received inspection status",
    len(schemas) == len(inventory)
)

check(
    "At least one schema recovered",
    schemas["inspection_status"]
    .eq("SCHEMA_INSPECTED")
    .any()
)

check(
    "Original PROMISE++ header recovered",
    (
        schemas["source"].eq("PROMISE_PLUS_PLUS")
        & schemas["inspection_status"].eq(
            "SCHEMA_INSPECTED"
        )
    ).any()
)

check(
    "Schema field records available",
    not fields.empty
)


# ============================================================
# 5. EXPORT RESULTS
# ============================================================

schemas.to_csv(
    SCHEMA_PATH,
    index=False
)

fields.to_csv(
    DETAIL_PATH,
    index=False
)

summary = (
    schemas.groupby(
        [
            "source",
            "inspection_status"
        ]
    )
    .size()
    .reset_index(name="files")
)

REPORT_PATH.write_text(

    "DSHC | MULTI-DATASET SCHEMA INSPECTION\n\n"

    + summary.to_string(index=False)

    + "\n\n"

    + "Taxonomy compatibility: PENDING\n"

    + "Cross-dataset independence: PENDING\n"

    + "External dataset selection: NOT PERFORMED\n"

    + "Model training: NO\n"

    + "Empirical outcome analysis: NO\n"
)

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "stage": "02",

    "status": "SCHEMA_INSPECTION_COMPLETED",

    "previous_manifest_sha256": sha256(PREVIOUS),

    "candidate_files": len(inventory),

    "schema_inspected_files": int(
        schemas["inspection_status"]
        .eq("SCHEMA_INSPECTED")
        .sum()
    ),

    "field_records": len(fields),

    "validation_checks": len(CHECKS),

    "failed_validation_checks": sum(
        not item["passed"]
        for item in CHECKS
    ),

    "empirical_outcome_analysis": False,

    "additional_model_training_performed": False,

    "external_dataset_selected": False,

    "exported_artifacts": [
        {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path)
        }

        for path in [
            SCHEMA_PATH,
            DETAIL_PATH,
            REPORT_PATH
        ]
    ]
}

MANIFEST_PATH.write_text(
    json.dumps(
        manifest,
        indent=2
    ) + "\n"
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("02 | FINAL DATASET SCHEMA SUMMARY")
print("=" * 72)

print(
    "Candidate files inspected :",
    len(schemas)
)

print(
    "Dataset schema fields     :",
    len(fields)
)

print(
    "Validation checks         :",
    len(CHECKS)
)

print(
    "Failed validation checks  :",
    manifest["failed_validation_checks"]
)

print("\nINSPECTION STATUS")

print(
    summary.to_string(
        index=False
    )
)

print("\nRESEARCH STATUS")

print("Original research preserved      : YES")
print("Dataset schema inspection        : COMPLETED")
print("Taxonomy compatibility           : PENDING")
print("Annotation compatibility         : PENDING")
print("Cross-dataset overlap audit      : PENDING")
print("External dataset selected        : NO")
print("Additional model training        : NO")
print("Empirical outcome analysis       : NO")

print("\nManifest checksum:")

print(
    sha256(MANIFEST_PATH)
)

print("=" * 72)
print("02 | MULTI-DATASET SCHEMA INSPECTION COMPLETED")
print("=" * 72)
