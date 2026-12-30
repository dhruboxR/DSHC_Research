from pathlib import Path
import hashlib
import json
import zipfile

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

EXT = ROOT / "experiments/advanced_research"

T = EXT / "outputs/tables"
V = EXT / "outputs/validated"

PREVIOUS = (
    V / "04C_near_duplicate_manifest.json"
)

EXPECTED_PREVIOUS = (
    "25d699b2e6bc14ce0a6ef5fc37801388"
    "a0fa2a1ec92004753ca0b74beb9edad9"
)

EXPORTS = {

    "sources":
        T / "04D_source_project_profiles.csv",

    "projects":
        T / "04D_project_source_register.csv",

    "archive":
        T / "04D_original_archive_inventory.csv",

    "evidence":
        T / "04D_previous_provenance_evidence.csv",

    "manifest":
        V / "04D_source_project_provenance_manifest.json"
}

for path in EXPORTS.values():

    if path.exists():

        raise FileExistsError(path)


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


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("04D | SOURCE AND PROJECT PROVENANCE")
print("=" * 72)


# ============================================================
# 1. INHERITED PROVENANCE
# ============================================================

check(
    "Stage 04C manifest checksum",
    sha256(PREVIOUS) == EXPECTED_PREVIOUS
)

previous = json.loads(
    PREVIOUS.read_text()
)

for item in previous["exported_artifacts"]:

    path = ROOT / item["path"]

    check(
        f"Verified artifact: {path.name}",
        path.is_file()
        and sha256(path) == item["sha256"]
    )

manifest_04b_path = (
    V / "04B_promise_plus_overlap_manifest.json"
)

check(
    "Stage 04B checksum verified",
    sha256(manifest_04b_path)

    == previous["previous_manifest_sha256"]
)

manifest_04b = json.loads(
    manifest_04b_path.read_text()
)

inventory = pd.read_csv(
    T / "01_candidate_dataset_inventory.csv"
)


def locate(filename):

    matches = inventory.loc[

        inventory["filename"].eq(filename),

        "path"
    ]

    check(
        f"Unique source: {filename}",
        len(matches) == 1
    )

    return Path(
        matches.iloc[0]
    ).expanduser()


unified_path = locate(

    "Software Requirement Dataset (SR vs NSR)"
    " - After the Preprocessing.csv"
)

check(
    "Unified source checksum verified",

    sha256(unified_path)

    == manifest_04b[
        "comparison_source_sha256"
    ][
        "unified_external"
    ]
)

print("Inherited research integrity: PASS")


# ============================================================
# 2. RECOVER PROJECT METADATA
# ============================================================

for encoding in [
    "utf-8-sig",
    "cp1252",
    "iso-8859-1"
]:

    try:

        metadata = pd.read_csv(

            unified_path,

            encoding=encoding,

            dtype=str,

            keep_default_na=False,

            usecols=[
                "Requirement ID",
                "Project ID",
                "Project Name",
                "Datasets"
            ]
        )

        break

    except UnicodeDecodeError:

        continue

else:

    raise UnicodeError(unified_path)

metadata = metadata.rename(

    columns={

        "Requirement ID": "requirement_id",

        "Project ID": "original_project_id",

        "Project Name": "project_name",

        "Datasets": "original_dataset_source"
    }
)

profiles = pd.read_csv(

    T / "04C_near_duplicate_profiles.csv",

    dtype=str,

    keep_default_na=False
)

check(
    "Unique metadata requirement IDs",
    metadata["requirement_id"].is_unique
)

check(
    "Unique screening requirement IDs",
    profiles["requirement_id"].is_unique
)

check(
    "Complete metadata-screening alignment",

    set(metadata["requirement_id"])

    == set(profiles["requirement_id"])
)

frame = metadata.merge(

    profiles,

    on="requirement_id",

    validate="one_to_one"
)

check(
    "Project metadata reproduced",

    frame["original_project_id"]

    .eq(frame["project_id"])

    .all()
)

check(
    "Source metadata reproduced",

    frame["original_dataset_source"]

    .eq(frame["dataset_source"])

    .all()
)

for column in [

    "passes_text_screen",

    "exact_overlap_either_reference",

    "near_duplicate_candidate"
]:

    values = frame[column].str.lower()

    check(

        f"Boolean field valid: {column}",

        values.isin(["true", "false"]).all()
    )

    frame[column] = values.eq("true")


# ============================================================
# 3. PROJECT-SOURCE RELATIONSHIPS
# ============================================================

frame["project_id"] = (

    frame["project_id"]

    .str.strip()
)

frame["normalized_project_name"] = (

    frame["project_name"]

    .map(
        lambda value:
            " ".join(value.casefold().split())
    )
)

valid_projects = frame.loc[

    frame["project_id"].ne("")

].copy()

project_source_counts = (

    valid_projects.groupby("project_id")

    ["dataset_source"]

    .nunique()
)

shared_project_ids = set(

    project_source_counts.loc[

        project_source_counts.gt(1)

    ].index
)

valid_names = frame.loc[

    frame["normalized_project_name"].ne("")

].copy()

name_source_counts = (

    valid_names.groupby(
        "normalized_project_name"
    )

    ["dataset_source"]

    .nunique()
)

shared_project_names = set(

    name_source_counts.loc[

        name_source_counts.gt(1)

    ].index
)

frame["shared_project_id_candidate"] = (

    frame["project_id"]

    .isin(shared_project_ids)
)

frame["shared_project_name_candidate"] = (

    frame["normalized_project_name"]

    .isin(shared_project_names)
)

print("\nPROJECT RELATIONSHIPS")

print(
    "Nonblank project IDs:",
    valid_projects["project_id"].nunique()
)

print(
    "Records with blank project IDs:",
    int(frame["project_id"].eq("").sum())
)

print(
    "Cross-source shared project ID candidates:",
    len(shared_project_ids)
)

print(
    "Cross-source shared project name candidates:",
    len(shared_project_names)
)


# ============================================================
# 4. SOURCE-SPECIFIC PROJECT PROFILES
# ============================================================

source_records = []

for source, group in frame.groupby(
    "dataset_source"
):

    screened = group.loc[
        group["passes_text_screen"]
    ]

    nonblank = group.loc[
        group["project_id"].ne("")
    ]

    screened_projects = screened.loc[
        screened["project_id"].ne("")
    ]

    source_records.append({

        "dataset_source": source,

        "records": len(group),

        "nonblank_project_ids":

            nonblank["project_id"].nunique(),

        "missing_project_id_records":

            int(group["project_id"].eq("").sum()),

        "exact_overlap_records":

            int(
                group[
                    "exact_overlap_either_reference"
                ].sum()
            ),

        "near_duplicate_candidates":

            int(
                group["near_duplicate_candidate"].sum()
            ),

        "records_passing_text_screen":

            len(screened),

        "projects_passing_text_screen":

            screened_projects["project_id"].nunique(),

        "shared_project_id_candidate_records":

            int(
                group[
                    "shared_project_id_candidate"
                ].sum()
            ),

        "shared_project_name_candidate_records":

            int(
                group[
                    "shared_project_name_candidate"
                ].sum()
            )
    })

sources = pd.DataFrame(
    source_records
)

projects = (

    frame.groupby(

        [
            "dataset_source",
            "project_id"
        ],

        dropna=False
    )

    .agg(

        records=(
            "requirement_id",
            "size"
        ),

        project_name_variants=(
            "normalized_project_name",
            "nunique"
        ),

        records_passing_text_screen=(
            "passes_text_screen",
            "sum"
        ),

        shared_project_id_candidate=(
            "shared_project_id_candidate",
            "max"
        ),

        shared_project_name_candidate=(
            "shared_project_name_candidate",
            "max"
        )
    )

    .reset_index()
)

print("\nSOURCE-SPECIFIC PROJECT PROFILES")

print(
    sources.to_string(index=False)
)


# ============================================================
# 5. ORIGINAL ARCHIVE SOURCE EVIDENCE
# ============================================================

archive_path = locate(
    "Original Datasets.zip"
)

archive_records = []

with zipfile.ZipFile(
    archive_path
) as archive:

    for item in archive.infolist():

        if item.is_dir():

            continue

        archive_records.append({

            "archive_member": item.filename,

            "size_bytes": item.file_size,

            "compressed_size_bytes":
                item.compress_size,

            "source_mapping_verified": False
        })

archive_inventory = pd.DataFrame(
    archive_records
)

print("\nORIGINAL SOURCE ARCHIVE MEMBERS")

for item in archive_records:

    print(
        item["archive_member"]
    )


# ============================================================
# 6. RECOVER PREVIOUS SOURCE AUDIT EVIDENCE
# ============================================================

historical_root = (

    Path.home()

    / "THESIS_DATASET_2"

    / "dataset_exploration"

    / "outputs"
)

evidence_records = []

indicators = [
    "provenance",
    "source",
    "mapping",
    "overlap",
    "suitability"
]

if historical_root.is_dir():

    for path in sorted(
        historical_root.rglob("*")
    ):

        if not path.is_file():

            continue

        if path.suffix.lower() not in [
            ".csv",
            ".json",
            ".txt",
            ".md"
        ]:

            continue

        if not any(

            term in path.name.lower()

            for term in indicators
        ):

            continue

        evidence_records.append({

            "filename": path.name,

            "path": "~/" + str(

                path.relative_to(Path.home())
            ),

            "size_bytes": path.stat().st_size,

            "sha256": sha256(path),

            "source_mapping_verified": False
        })

evidence = pd.DataFrame(

    evidence_records,

    columns=[

        "filename",

        "path",

        "size_bytes",

        "sha256",

        "source_mapping_verified"
    ]
)

print("\nPREVIOUS SOURCE AUDIT EVIDENCE")

print(
    "Candidate records recovered:",
    len(evidence)
)

for item in evidence_records[:20]:

    print(
        item["filename"]
    )


# ============================================================
# 7. VALIDATION
# ============================================================

check(
    "Original population preserved",
    len(frame) == 8854
)

check(
    "Text-screening population reproduced",
    int(frame["passes_text_screen"].sum()) == 7483
)

check(
    "Complete source profile population",
    sources["records"].sum() == len(frame)
)

check(
    "Complete project register population",
    projects["records"].sum() == len(frame)
)

check(
    "Source archive inventory recovered",
    len(archive_inventory) > 0
)


# ============================================================
# 8. EXPORT
# ============================================================

sources.to_csv(
    EXPORTS["sources"],
    index=False
)

projects.to_csv(
    EXPORTS["projects"],
    index=False
)

archive_inventory.to_csv(
    EXPORTS["archive"],
    index=False
)

evidence.to_csv(
    EXPORTS["evidence"],
    index=False
)

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "stage": "04D",

    "status": "SOURCE_PROVENANCE_EVIDENCE_RECOVERED",

    "previous_manifest_sha256": sha256(PREVIOUS),

    "external_records": len(frame),

    "source_populations": len(sources),

    "records_passing_text_screen":

        int(
            frame["passes_text_screen"].sum()
        ),

    "shared_project_id_candidates":
        len(shared_project_ids),

    "shared_project_name_candidates":
        len(shared_project_names),

    "original_archive_sha256":
        sha256(archive_path),

    "archive_members":
        len(archive_inventory),

    "previous_source_audit_artifacts":
        len(evidence),

    "source_mapping_verified": False,

    "external_project_independence_established": False,

    "external_dataset_approved": False,

    "model_training_performed": False,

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

        for name, path in EXPORTS.items()

        if name != "manifest"
    ]
}

EXPORTS["manifest"].write_text(

    json.dumps(
        manifest,
        indent=2
    ) + "\n"
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("04D | FINAL SOURCE PROVENANCE SUMMARY")
print("=" * 72)

print("External records            :", len(frame))

print("Source populations          :", len(sources))

print("Project register entries    :", len(projects))

print("Shared project ID candidates:", len(shared_project_ids))

print("Shared project name candidates:", len(shared_project_names))

print("Original archive members    :", len(archive_inventory))

print("Historical evidence files    :", len(evidence))

print("Validation checks            :", len(CHECKS))

print(
    "Failed validation checks     :",

    manifest["failed_validation_checks"]
)

print("\nRESEARCH STATUS")

print("Source evidence recovery    : COMPLETED")
print("Project relationship audit  : COMPLETED")
print("D1-D5 provenance mapping    : PENDING")
print("External independence       : UNVERIFIED")
print("External dataset approval   : NO")
print("Model training              : NO")

print("\nManifest checksum:")

print(
    sha256(EXPORTS["manifest"])
)

print("=" * 72)
print("04D | SOURCE PROVENANCE INVESTIGATION COMPLETED")
print("=" * 72)
