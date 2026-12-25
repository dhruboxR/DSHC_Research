from pathlib import Path
from datetime import datetime
import hashlib
import zipfile
import csv

# ============================================================
# 00 | DATASET AND REPLICATION PACKAGE INVENTORY
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

RAW_DIR = ROOT / "dataset" / "raw"
REPLICATION_DIR = ROOT / "replication"

OUTPUT_DIR = ROOT / "dataset" / "exploration" / "outputs"
REPORT_DIR = OUTPUT_DIR / "reports"
TABLE_DIR = OUTPUT_DIR / "tables"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

report_lines = []
inventory = []
archive_inventory = []


def log(message=""):
    print(message)
    report_lines.append(str(message))


def sha256_checksum(path):
    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def format_size(size):
    for unit in ["B", "KB", "MB", "GB"]:
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024

    return f"{size:.2f} TB"


log("=" * 80)
log("00 | DATASET AND REPLICATION PACKAGE INVENTORY")
log("=" * 80)

log(f"Execution time : {datetime.now().isoformat()}")
log(f"Research root  : {ROOT}")

# ============================================================
# 1. ORIGINAL FILE INVENTORY
# ============================================================

log("\n1. ORIGINAL FILE INVENTORY")
log("-" * 80)

files = sorted(
    path
    for directory in [RAW_DIR, REPLICATION_DIR]
    for path in directory.rglob("*")
    if path.is_file()
)

for path in files:

    size = path.stat().st_size
    checksum = sha256_checksum(path)

    record = {
        "file_name": path.name,
        "relative_path": str(path.relative_to(ROOT)),
        "extension": path.suffix.lower(),
        "size_bytes": size,
        "size_readable": format_size(size),
        "sha256": checksum
    }

    inventory.append(record)

    log(f"\nFile     : {record['relative_path']}")
    log(f"Size     : {record['size_readable']}")
    log(f"SHA-256  : {checksum}")


# ============================================================
# 2. ZIP ARCHIVE INSPECTION
# ============================================================

log("\n2. ZIP ARCHIVE INSPECTION")
log("-" * 80)

for path in files:

    if path.suffix.lower() != ".zip":
        continue

    log(f"\nArchive: {path.name}")

    try:
        with zipfile.ZipFile(path, "r") as archive:

            members = [
                item for item in archive.infolist()
                if not item.is_dir()
            ]

            corrupted = archive.testzip()

            log(
                f"Integrity : "
                f"{'PASS' if corrupted is None else 'FAIL'}"
            )

            if corrupted is not None:
                log(f"Corrupted member: {corrupted}")

            log(f"File count: {len(members)}")

            total_size = sum(
                item.file_size for item in members
            )

            log(f"Uncompressed size: {format_size(total_size)}")

            log("\nArchive contents:")

            for item in members:

                log(
                    f"  {item.filename} "
                    f"({format_size(item.file_size)})"
                )

                archive_inventory.append({
                    "archive": path.name,
                    "member_path": item.filename,
                    "extension": Path(
                        item.filename
                    ).suffix.lower(),
                    "size_bytes": item.file_size,
                    "compressed_bytes": item.compress_size,
                    "archive_integrity": (
                        "PASS" if corrupted is None else "FAIL"
                    )
                })

    except (
        zipfile.BadZipFile,
        RuntimeError,
        NotImplementedError,
        OSError
    ) as error:

        log(f"ERROR: {error}")


# ============================================================
# 3. DATASET FILE INSPECTION
# ============================================================

log("\n3. DATASET FILE INSPECTION")
log("-" * 80)

csv_files = sorted(RAW_DIR.rglob("*.csv"))

for path in csv_files:

    log(f"\nDataset: {path.name}")

    try:
        with path.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.reader(file, strict=True)
            header = next(reader, [])

            row_count = 0
            malformed_rows = 0

            for row in reader:

                row_count += 1

                if len(row) != len(header):
                    malformed_rows += 1

        log(f"Data rows      : {row_count}")
        log(f"Columns        : {len(header)}")
        log(f"Malformed rows : {malformed_rows}")

        log("\nColumn names:")

        for index, column in enumerate(header, start=1):
            log(f"  {index:02d}. {column}")

    except (UnicodeError, csv.Error, OSError) as error:
        log(f"ERROR: {error}")


# ============================================================
# 4. SAVE INVENTORY TABLES
# ============================================================

inventory_path = (
    TABLE_DIR / "00_dataset_file_inventory.csv"
)

archive_path = (
    TABLE_DIR / "00_replication_archive_inventory.csv"
)

if inventory:
    with inventory_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(inventory[0].keys())
        )

        writer.writeheader()
        writer.writerows(inventory)


if archive_inventory:
    with archive_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(archive_inventory[0].keys())
        )

        writer.writeheader()
        writer.writerows(archive_inventory)


# ============================================================
# 5. FINAL SUMMARY
# ============================================================

log("\n4. INVENTORY SUMMARY")
log("-" * 80)

log(f"Original files       : {len(files)}")
log(f"Raw CSV datasets     : {len(csv_files)}")
log(f"Archive member files : {len(archive_inventory)}")

log(
    f"Total original size  : "
    f"{format_size(sum(p.stat().st_size for p in files))}"
)

log("\nOriginal files modified : NO")
log("Archives extracted      : NO")

log("\nSAVED OUTPUTS")
log("-" * 80)

report_path = (
    REPORT_DIR / "00_dataset_inventory_report.txt"
)

log(str(report_path.relative_to(ROOT)))

if inventory:
    log(str(inventory_path.relative_to(ROOT)))

if archive_inventory:
    log(str(archive_path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("00 | DATASET INVENTORY COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(report_lines) + "\n",
    encoding="utf-8"
)
