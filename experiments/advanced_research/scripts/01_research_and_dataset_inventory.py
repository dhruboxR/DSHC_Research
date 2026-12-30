from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

EXT = ROOT / "experiments/advanced_research"

TABLE_DIR = EXT / "outputs/tables"
REPORT_DIR = EXT / "outputs/reports"
VALIDATED_DIR = EXT / "outputs/validated"

MANIFEST = (
    VALIDATED_DIR
    / "01_research_and_dataset_inventory_manifest.json"
)

INVENTORY = TABLE_DIR / "01_candidate_dataset_inventory.csv"

SUMMARY = TABLE_DIR / "01_dataset_source_summary.csv"

REPORT = REPORT_DIR / "01_research_and_dataset_inventory.txt"

FILES = [
    MANIFEST,
    INVENTORY,
    SUMMARY,
    REPORT
]

for path in FILES:

    if path.exists():

        raise FileExistsError(
            f"Existing inventory artifact: {path}"
        )


# ============================================================
# RESEARCH UTILITIES
# ============================================================

CHECKS = []


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed
    })

    if not passed:

        raise RuntimeError(name)


def display_path(path):

    try:

        return "~/" + str(
            path.relative_to(Path.home())
        )

    except ValueError:

        return str(path)


# ============================================================
# 1. INHERITED SCIENTIFIC CLOSURE
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("01 | RESEARCH AND DATASET INVENTORY")
print("=" * 72)

check(
    "Advanced research workspace available",
    EXT.is_dir()
)

historical = {
    "PHASE_10": {
        "directory": (
            ROOT
            / "experiments/independent_evaluation"
            / "outputs/validated"
        ),
        "pattern": "phase10_06*manifest.json",
        "expected_sha256": (
            "2968afebc1fc318c4548d101d42b08ccb"
            "3bdffc7a6bae5338d262a3a16699e12"
        )
    },

    "PHASE_11": {
        "directory": (
            ROOT
            / "experiments/research_extension"
            / "outputs/validated"
        ),
        "pattern": "11*manifest.json",
        "expected_sha256": (
            "cd01faefa33210b17403b186b98553ae"
            "eab99c85fe67063df6e3dcdba38e2934"
        )
    }
}

inherited = {}

for phase, specification in historical.items():

    matches = []

    for path in specification["directory"].glob(
        specification["pattern"]
    ):

        if sha256(path) == specification["expected_sha256"]:

            matches.append(path)

    check(
        f"{phase} original closure checksum",
        len(matches) == 1
    )

    inherited[phase] = {
        "path": str(matches[0].relative_to(ROOT)),
        "sha256": sha256(matches[0])
    }

    print(f"{phase} scientific closure: VERIFIED")


# ============================================================
# 2. CANDIDATE DATASET LOCATIONS
# ============================================================

sources = {

    "PROMISE_PLUS_PLUS": (
        ROOT / "dataset/raw"
    ),

    "PROMISE_PLUS": (
        Path.home() / "Unofficial Thesis"
    ),

    "HIERARCHICAL_REQUIREMENTS": (
        Path.home()
        / "HIERARCHICAL_REQUIREMENTS_RESEARCH"
    ),

    "UNIFIED_MULTI_SOURCE": (
        Path.home() / "THESIS_DATASET_2"
    )
}

extensions = {
    ".csv",
    ".arff",
    ".xlsx",
    ".xls",
    ".parquet",
    ".tsv",
    ".zip",
    ".json"
}

excluded_directories = {

    ".git",
    ".venv",
    ".venv-transformers",

    "__pycache__",
    "node_modules",

    "models",
    "checkpoints",
    "cache",

    "outputs",
    "figures",
    "reports",

    "manuscript",
    "manuscript_1",
    "manuscript_2",

    "experiments"
}

filename_indicators = {

    "promise",
    "requirement",
    "dataset",
    "taxonomy",
    "annotation",
    "processed",
    "preprocessing",
    "hierarchical",
    "mshd",
    "mendeley",
    "cchit",
    "split",
    "gold"
}

inventory_records = []

source_records = []


# ============================================================
# 3. FILE INVENTORY
# ============================================================

for source_id, directory in sources.items():

    print(f"\nDATASET SOURCE: {source_id}")

    print("Location:", display_path(directory))

    if not directory.is_dir():

        source_records.append({
            "source": source_id,
            "location": display_path(directory),
            "directory_available": False,
            "candidate_files": 0,
            "candidate_size_mib": 0,
            "suitability": "PENDING_SOURCE_RECOVERY"
        })

        print("Status: DIRECTORY NOT FOUND")

        continue

    records = []

    for current, dirs, files in os.walk(directory):

        current_path = Path(current)

        depth = len(
            current_path.relative_to(directory).parts
        )

        dirs[:] = [
            name for name in dirs
            if not name.startswith(".")
            and name.lower() not in excluded_directories
        ]

        if depth >= 5:

            dirs[:] = []

        for filename in files:

            path = current_path / filename

            if path.suffix.lower() not in extensions:

                continue

            if source_id == "PROMISE_PLUS":

                if "promise" not in filename.lower():

                    continue

            elif source_id != "PROMISE_PLUS_PLUS":

                relevant = any(
                    indicator in filename.lower()
                    for indicator in filename_indicators
                )

                if not relevant:

                    continue

            records.append({
                "source": source_id,
                "filename": filename,
                "path": display_path(path),
                "extension": path.suffix.lower(),
                "size_bytes": path.stat().st_size,
                "size_mib": round(
                    path.stat().st_size / (1024 ** 2),
                    4
                ),
                "schema_inspected": False,
                "outcomes_loaded": False,
                "independence_verified": False,
                "suitability_approved": False
            })

    records = sorted(
        records,
        key=lambda item: item["path"]
    )

    inventory_records.extend(records)

    source_records.append({
        "source": source_id,
        "location": display_path(directory),
        "directory_available": True,
        "candidate_files": len(records),
        "candidate_size_mib": round(
            sum(
                item["size_bytes"]
                for item in records
            ) / (1024 ** 2),
            4
        ),
        "suitability": "PENDING_SCHEMA_AND_OVERLAP_AUDIT"
    })

    print("Candidate files:", len(records))

    for item in records[:12]:

        print(
            f"  {item['filename']} | "
            f"{item['size_mib']:.2f} MiB"
        )

    if len(records) > 12:

        print(
            f"  Additional candidates: {len(records) - 12}"
        )


# ============================================================
# 4. VALIDATION AND SUITABILITY GATES
# ============================================================

inventory = pd.DataFrame(
    inventory_records
)

summary = pd.DataFrame(
    source_records
)

check(
    "Dataset sources registered",
    len(summary) == 4
)

check(
    "Original PROMISE++ source available",
    (
        summary["source"].eq("PROMISE_PLUS_PLUS")
        & summary["directory_available"]
        & summary["candidate_files"].gt(0)
    ).any()
)

check(
    "Candidate inventory recovered",
    not inventory.empty
)

check(
    "Candidate paths unique within sources",
    not inventory.duplicated(
        ["source", "path"]
    ).any()
)

check(
    "No empirical schemas inspected",
    not inventory["schema_inspected"].any()
)

check(
    "No outcomes loaded",
    not inventory["outcomes_loaded"].any()
)

check(
    "No external datasets prematurely approved",
    not inventory["suitability_approved"].any()
)


# ============================================================
# 5. EXPORT INVENTORY
# ============================================================

inventory.to_csv(
    INVENTORY,
    index=False
)

summary.to_csv(
    SUMMARY,
    index=False
)

external_available = int(
    (
        summary["source"].ne("PROMISE_PLUS_PLUS")
        & summary["directory_available"]
        & summary["candidate_files"].gt(0)
    ).sum()
)

report = [

    "DSHC RESEARCH",
    "PHASE 13 | ADVANCED DSHC RESEARCH",
    "01 | RESEARCH AND DATASET INVENTORY",

    "",

    summary.to_string(index=False),

    "",

    "SUITABILITY GATES",

    "Schema compatibility: PENDING",
    "Taxonomy compatibility: PENDING",
    "Annotation reliability: PENDING",
    "Duplicate and project overlap: PENDING",
    "Specification-defect availability: PENDING",
    "Independent evaluation feasibility: PENDING",

    "",

    "Original closure manifest checksums: VERIFIED",
    "External dataset selection: NOT PERFORMED",
    "New model training: NO",
    "Empirical outcomes loaded: NO"
]

REPORT.write_text(
    "\n".join(report) + "\n"
)

manifest = {
    "research_name": "DSHC",
    "phase": 13,
    "stage": "01",
    "status": "CANDIDATE_INVENTORY_COMPLETED",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "inherited_scientific_closures": inherited,

    "registered_dataset_sources": len(summary),

    "external_sources_available": external_available,

    "candidate_files": len(inventory),

    "dataset_selection_approved": False,

    "additional_model_training_performed": False,

    "empirical_outcomes_loaded": False,

    "dataset_independence_verified": False,

    "validation_checks": len(CHECKS),

    "failed_validation_checks": sum(
        not item["passed"]
        for item in CHECKS
    ),

    "exported_artifacts": [
        {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path)
        }

        for path in [
            INVENTORY,
            SUMMARY,
            REPORT
        ]
    ]
}

MANIFEST.write_text(
    json.dumps(
        manifest,
        indent=2
    ) + "\n"
)


# ============================================================
# 6. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("01 | FINAL RESEARCH INVENTORY SUMMARY")
print("=" * 72)

print(
    "Historical closure manifests :",
    len(inherited)
)

print(
    "Registered dataset sources   :",
    len(summary)
)

print(
    "External sources available   :",
    external_available
)

print(
    "Candidate files discovered   :",
    len(inventory)
)

print(
    "Validation checks            :",
    len(CHECKS)
)

print(
    "Failed validation checks     :",
    manifest["failed_validation_checks"]
)

print("\nDATASET SOURCE SUMMARY")

print(
    summary[
        [
            "source",
            "directory_available",
            "candidate_files",
            "candidate_size_mib"
        ]
    ].to_string(index=False)
)

print("\nRESEARCH STATUS")

print("Original scientific closure  : PRESERVED")
print("Advanced research workspace  : INITIALIZED")
print("Candidate dataset inventory  : COMPLETED")
print("External dataset selection   : PENDING")
print("Taxonomy compatibility       : PENDING")
print("Cross-dataset overlap audit  : PENDING")
print("Advanced model training      : NOT STARTED")
print("Empirical outcomes loaded    : NO")

print("\nManifest checksum:")

print(
    sha256(MANIFEST)
)

print("=" * 72)
print("01 | RESEARCH AND DATASET INVENTORY COMPLETED")
print("=" * 72)
