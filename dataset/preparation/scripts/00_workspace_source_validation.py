from pathlib import Path
from datetime import datetime
from importlib.metadata import version, PackageNotFoundError
import hashlib
import platform
import json
import sys

import pandas as pd

# ============================================================
# DSHC RESEARCH
# PHASE 3 | DATASET PREPARATION
# 00 | WORKSPACE AND SOURCE INTEGRITY VALIDATION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

EXPLORATION = ROOT / "dataset/exploration"
PREPARATION = ROOT / "dataset/preparation"

EXP_OUTPUT = EXPLORATION / "outputs"
PREP_OUTPUT = PREPARATION / "outputs"

REPORT_DIR = PREP_OUTPUT / "reports"
TABLE_DIR = PREP_OUTPUT / "tables"
VALIDATED_DIR = PREP_OUTPUT / "validated"

DATASET = (
    EXP_OUTPUT / "validated/Promise++_utf8_candidate.csv"
)

PROVENANCE_MANIFEST = (
    EXP_OUTPUT / "validated/01C_dataset_provenance_manifest.json"
)

SUITABILITY_MANIFEST = (
    EXP_OUTPUT / "validated/14_final_dataset_suitability_manifest.json"
)

EXPECTED_HASH = (
    "898dff50c9bbf7de1a6a48ba90fdf6d313"
    "59bcdf7a111e374d40262a283afb70"
)

REPORT = []
ISSUES = []


def log(message=""):
    print(message)
    REPORT.append(str(message))


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def read_csv(path):

    return pd.read_csv(
        path,
        encoding="utf-8",
        dtype=str,
        keep_default_na=False,
        na_filter=False
    )


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


def register_issue(issue, severity, description):

    ISSUES.append({
        "issue": issue,
        "severity": severity,
        "description": description
    })


log("=" * 80)
log("DSHC RESEARCH")
log("PHASE 3 | DATASET PREPARATION")
log("00 | WORKSPACE AND SOURCE INTEGRITY VALIDATION")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. WORKSPACE VALIDATION
# ============================================================

log("\n1. WORKSPACE VALIDATION")
log("-" * 80)

required_directories = [
    PREPARATION / "scripts",
    PREP_OUTPUT / "reports",
    PREP_OUTPUT / "tables",
    PREP_OUTPUT / "figures",
    PREP_OUTPUT / "validated",
    PREP_OUTPUT / "splits",
    ROOT / "documentation/experimental_protocol",
    ROOT / "dataset/raw",
    ROOT / "replication"
]

workspace_results = []

for directory in required_directories:

    exists = directory.is_dir()

    workspace_results.append({
        "directory": str(directory.relative_to(ROOT)),
        "status": "PASS" if exists else "MISSING"
    })

    log(
        f"{'PASS' if exists else 'MISSING':8s} | "
        f"{directory.relative_to(ROOT)}"
    )

    if not exists:

        register_issue(
            "WORKSPACE_DIRECTORY_MISSING",
            "BLOCKING",
            str(directory)
        )

if any(
    item["status"] == "MISSING"
    for item in workspace_results
):
    raise RuntimeError("Required workspace directories missing.")

# ============================================================
# 2. SOURCE FILE INVENTORY
# ============================================================

log("\n2. REQUIRED SOURCE ARTIFACTS")
log("-" * 80)

required_files = [
    DATASET,
    PROVENANCE_MANIFEST,
    SUITABILITY_MANIFEST,

    ROOT / "dataset/raw/Promise++_full.csv",
    ROOT / "replication/Archive.zip",
    ROOT / "replication/replication_package.zip",

    EXP_OUTPUT / "tables/05_original_annotation_codebook.csv",
    EXP_OUTPUT / "tables/05_original_coding_examples.csv",
    EXP_OUTPUT / "tables/07_corrected_taxonomy_edges.csv",
    EXP_OUTPUT / "tables/07B_recomputed_reliability.csv",
    EXP_OUTPUT / "tables/07B_ambiguity_annotation_versions.csv",
    EXP_OUTPUT / "tables/08_requirement_provenance_profile.csv",
    EXP_OUTPUT / "tables/09_duplicate_groups.csv",
    EXP_OUTPUT / "tables/09_duplicate_records.csv",
    EXP_OUTPUT / "tables/09_near_duplicate_candidates.csv",
    EXP_OUTPUT / "tables/09_leakage_group_assignments.csv",
    EXP_OUTPUT / "tables/11_requirement_shortcut_profile.csv",
    EXP_OUTPUT / "tables/12_candidate_partition_assignments.csv",
    EXP_OUTPUT / "tables/12_reference_leakage_groups.csv",
    EXP_OUTPUT / "tables/13_reference_group_compatibility.csv",
    EXP_OUTPUT / "tables/14_final_taxonomy_support.csv",
    EXP_OUTPUT / "tables/14_quality_annotation_suitability.csv",
    EXP_OUTPUT / "tables/14_methodological_risk_register.csv",
    EXP_OUTPUT / "tables/14_dataset_suitability_gates.csv"
]

source_inventory = []

for path in required_files:

    exists = path.is_file()

    record = {
        "path": str(path.relative_to(ROOT)),
        "status": "PASS" if exists else "MISSING",
        "size_bytes": path.stat().st_size if exists else None,
        "sha256": sha256(path) if exists else None
    }

    source_inventory.append(record)

    log(
        f"{record['status']:8s} | "
        f"{path.name}"
    )

    if not exists:

        register_issue(
            "SOURCE_ARTIFACT_MISSING",
            "BLOCKING",
            str(path.relative_to(ROOT))
        )

missing_sources = sum(
    item["status"] == "MISSING"
    for item in source_inventory
)

log(
    f"\nAvailable artifacts: "
    f"{len(required_files) - missing_sources}/"
    f"{len(required_files)}"
)

pd.DataFrame(source_inventory).to_csv(
    TABLE_DIR / "00_source_artifact_inventory.csv",
    index=False
)

if missing_sources:

    raise RuntimeError(
        "Required source artifacts missing. "
        "Review source artifact inventory."
    )

# ============================================================
# 3. DATASET CHECKSUM VERIFICATION
# ============================================================

log("\n3. DATASET CHECKSUM VERIFICATION")
log("-" * 80)

provenance = json.loads(
    PROVENANCE_MANIFEST.read_text(encoding="utf-8")
)

suitability = json.loads(
    SUITABILITY_MANIFEST.read_text(encoding="utf-8")
)

actual_hash = sha256(DATASET)

hash_checks = {
    "phase2_expected_checksum": (
        actual_hash == EXPECTED_HASH
    ),

    "provenance_manifest_checksum": (
        actual_hash == provenance["candidate_sha256"]
    ),

    "suitability_manifest_checksum": (
        actual_hash == suitability["dataset_sha256"]
    )
}

log(f"Actual SHA-256: {actual_hash}")

for name, passed in hash_checks.items():

    log(
        f"{name:35s}: "
        f"{'PASS' if passed else 'FAIL'}"
    )

if not all(hash_checks.values()):

    raise RuntimeError(
        "Source dataset checksum verification failed."
    )

# ============================================================
# 4. DATASET STRUCTURAL VALIDATION
# ============================================================

log("\n4. DATASET STRUCTURAL VALIDATION")
log("-" * 80)

df = read_csv(DATASET)

EXPECTED_COLUMNS = [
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

structural_checks = {
    "expected_row_count": len(df) == 3650,

    "expected_column_count": len(df.columns) == 13,

    "expected_schema": (
        list(df.columns) == EXPECTED_COLUMNS
    ),

    "unique_requirement_ids": (
        df["requirementID"].is_unique
    ),

    "expected_project_count": (
        df["projectID"].nunique() == 88
    ),

    "nonblank_requirement_ids": (
        df["requirementID"].str.strip().ne("").all()
    ),

    "nonblank_project_ids": (
        df["projectID"].str.strip().ne("").all()
    ),

    "nonblank_requirement_texts": (
        df["requirementText"].str.strip().ne("").all()
    ),

    "valid_pilot_flags": (
        df["pilotFlag"].isin(["0", "1"]).all()
    )
}

for name, passed in structural_checks.items():

    log(
        f"{name:35s}: "
        f"{'PASS' if passed else 'FAIL'}"
    )

if not all(structural_checks.values()):

    raise RuntimeError(
        "Dataset structural verification failed."
    )

# ============================================================
# 5. PHASE 2 RESEARCH POPULATION RECONCILIATION
# ============================================================

log("\n5. RESEARCH POPULATION RECONCILIATION")
log("-" * 80)

quality_assessed = df[
    [
        "isConforming",
        "isAtomic",
        "isAmbiguous"
    ]
].isin(["0", "1"]).all(axis=1)

pilot = df["pilotFlag"].eq("1")

product_quality = (
    df["subCharacteristic"].str.strip().ne("")
)

candidate_mask = (
    quality_assessed
    & product_quality
    & ~pilot
)

candidate = df.loc[candidate_mask]

population_checks = {
    "total_records": len(df),

    "total_projects": df["projectID"].nunique(),

    "quality_assessed": int(quality_assessed.sum()),

    "pilot_records": int(pilot.sum()),

    "product_quality": int(product_quality.sum()),

    "candidate_records": len(candidate),

    "candidate_projects": candidate["projectID"].nunique()
}

for name, value in population_checks.items():

    log(f"{name:30s}: {value}")

expected_population = suitability["candidate_population"]

assert len(candidate) == expected_population["records"]
assert candidate["projectID"].nunique() == (
    expected_population["projects"]
)

assert len(candidate) == 1726
assert candidate["projectID"].nunique() == 82

log("\nPopulation reconciliation: PASS")
log("Final population selection: PENDING")

# ============================================================
# 6. PHASE 2 REPORT COMPLETION
# ============================================================

log("\n6. PHASE 2 AUDIT REPORTS")
log("-" * 80)

EXPECTED_REPORTS = [
    "00", "01A", "01B", "01C",
    "02", "03", "04", "05", "06",
    "07", "07B", "08", "09", "10",
    "11", "12", "13", "14"
]

audit_inventory = []

for script_id in EXPECTED_REPORTS:

    matches = sorted(
        (EXP_OUTPUT / "reports").glob(
            f"{script_id}_*.txt"
        )
    )

    status = "PASS" if matches else "MISSING"

    audit_inventory.append({
        "script_id": script_id,
        "status": status,
        "reports": "; ".join(
            path.name for path in matches
        ),
        "report_sha256": "; ".join(
            sha256(path) for path in matches
        )
    })

    log(f"{script_id:4s} | {status}")

completed = sum(
    item["status"] == "PASS"
    for item in audit_inventory
)

log(
    f"\nPhase 2 reports: "
    f"{completed}/{len(EXPECTED_REPORTS)}"
)

if completed != len(EXPECTED_REPORTS):

    raise RuntimeError("Incomplete Phase 2 audit reports.")

# ============================================================
# 7. ENVIRONMENT INVENTORY
# ============================================================

log("\n7. ENVIRONMENT INVENTORY")
log("-" * 80)

environment = {
    "python_version": sys.version,
    "python_executable": sys.executable,
    "virtual_environment_active": (
        sys.prefix != sys.base_prefix
    ),
    "platform": platform.platform(),
    "architecture": platform.machine()
}

for name, value in environment.items():

    log(f"{name:30s}: {value}")

packages = [
    "pandas",
    "numpy",
    "scipy",
    "scikit-learn",
    "matplotlib",
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "statsmodels"
]

package_inventory = []

for package in packages:

    try:

        package_version = version(package)
        status = "AVAILABLE"

    except PackageNotFoundError:

        package_version = None
        status = "NOT_INSTALLED"

    package_inventory.append({
        "package": package,
        "version": package_version,
        "status": status
    })

    log(
        f"{package:20s} | "
        f"{package_version or status}"
    )

# No packages are installed automatically.
# No model architecture is selected.

# ============================================================
# 8. INHERITED RESEARCH GATES
# ============================================================

log("\n8. INHERITED RESEARCH GATES")
log("-" * 80)

gates = read_csv(
    EXP_OUTPUT / "tables/14_dataset_suitability_gates.csv"
)

log(gates.to_string(index=False))

assert suitability["suitability"] == (
    "CONDITIONALLY_SUITABLE"
)

assert suitability["modeling_approved"] is False

pending_requirements = [
    {
        "item": "Annotation semantics",
        "status": "REVIEW_REQUIRED"
    },
    {
        "item": "Source-version discrepancies",
        "status": "UNRESOLVED"
    },
    {
        "item": "Final research population",
        "status": "PROVISIONAL"
    },
    {
        "item": "Hierarchy and target encoding",
        "status": "PENDING"
    },
    {
        "item": "Final leakage-controlled partitions",
        "status": "PENDING"
    },
    {
        "item": "Experimental protocol",
        "status": "PENDING"
    },
    {
        "item": "Modeling approval",
        "status": "PENDING"
    }
]

for item in pending_requirements:

    log(
        f"{item['item']:40s}: "
        f"{item['status']}"
    )

# ============================================================
# 9. SAVE INITIALIZATION OUTPUTS
# ============================================================

tables = {
    "00_workspace_validation.csv":
        workspace_results,

    "00_phase2_report_inventory.csv":
        audit_inventory,

    "00_environment_packages.csv":
        package_inventory,

    "00_inherited_suitability_gates.csv":
        gates,

    "00_pending_requirements.csv":
        pending_requirements
}

for filename, records in tables.items():

    table = (
        records
        if isinstance(records, pd.DataFrame)
        else pd.DataFrame(records)
    )

    table.to_csv(
        TABLE_DIR / filename,
        index=False
    )

initialization_manifest = {
    "research_name": "DSHC",
    "research_full_name": (
        "Defect-Informed Selective "
        "Hierarchical Classification"
    ),
    "phase": 3,
    "script": "00",
    "created_at": datetime.now().isoformat(),
    "source_dataset": str(DATASET.relative_to(ROOT)),
    "source_dataset_sha256": actual_hash,
    "source_artifacts_verified": len(source_inventory),
    "phase2_reports_available": completed,
    "dataset_suitability": suitability["suitability"],
    "dataset_profile": {
        key: int(value)
        for key, value in population_checks.items()
    },
    "environment": environment,
    "packages": package_inventory,
    "source_inventory": source_inventory,
    "pending_requirements": pending_requirements,
    "workspace_validated": True,
    "source_integrity_verified": True,
    "population_finalized": False,
    "partitions_finalized": False,
    "experimental_protocol_finalized": False,
    "dataset_frozen": False,
    "modeling_approved": False,
    "model_training_performed": False,
    "records_removed": 0,
    "labels_modified": 0
}

manifest_path = (
    VALIDATED_DIR /
    "00_phase3_initialization_manifest.json"
)

save_json(
    manifest_path,
    initialization_manifest
)

# ============================================================
# 10. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("00 | FINAL WORKSPACE VALIDATION SUMMARY")
log("=" * 80)

log(f"Research name          : DSHC")
log(f"Research phase         : 3")
log(f"Source artifacts       : {len(source_inventory)}")
log(f"Phase 2 reports        : {completed}/18")
log(f"Dataset records        : {len(df)}")
log(f"Dataset projects       : {df['projectID'].nunique()}")
log(f"Candidate requirements : {len(candidate)}")
log(f"Candidate projects     : {candidate['projectID'].nunique()}")

log("\nWorkspace validation    : PASS")
log("Source integrity        : PASS")
log("Dataset reconciliation  : PASS")
log("Dataset suitability     : CONDITIONAL")
log("Annotation verification : PENDING")
log("Dataset freeze          : PENDING")
log("Modeling approval       : PENDING")
log("Model training          : NO")
log("Records removed         : 0")
log("Labels modified         : 0")
log("Exploration modified    : NO")

report_path = (
    REPORT_DIR /
    "00_workspace_source_validation_report.txt"
)

log("\nSAVED OUTPUTS")
log("-" * 80)

log("tables/00_source_artifact_inventory.csv")

for filename in tables:

    log(f"tables/{filename}")

log(str(manifest_path.relative_to(PREP_OUTPUT)))
log(str(report_path.relative_to(PREP_OUTPUT)))

log("\n" + "=" * 80)
log("00 | WORKSPACE AND SOURCE VALIDATION COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
