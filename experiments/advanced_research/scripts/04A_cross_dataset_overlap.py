from pathlib import Path
import hashlib
import json
import unicodedata
from collections import Counter

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

EXT = ROOT / "experiments/advanced_research"

T = EXT / "outputs/tables"
V = EXT / "outputs/validated"

PREVIOUS = (
    V / "03_dataset_annotation_suitability_manifest.json"
)

EXPECTED_PREVIOUS = (
    "179ec50911ec7cc3ed4b257077d8b69d"
    "4517b658269c157ce36dd9d52d7f6fc1"
)

EXPORTS = {
    "records": T / "04A_cross_dataset_overlap_records.csv",

    "sources": T / "04A_cross_dataset_overlap_by_source.csv",

    "summary": T / "04A_cross_dataset_overlap_summary.csv",

    "manifest": V / "04A_cross_dataset_overlap_manifest.json"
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


def normalize_text(value):

    value = unicodedata.normalize(
        "NFKC",
        str(value)
    )

    return " ".join(
        value.casefold().split()
    )


def locate_verified_copy(directory, filename):

    matches = sorted(
        directory.rglob(filename)
    )

    check(
        f"Source recovered: {filename}",
        len(matches) > 0
    )

    hashes = {
        sha256(path)
        for path in matches
    }

    check(
        f"Source copies consistent: {filename}",
        len(hashes) == 1
    )

    return matches[0]


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("04A | CROSS-DATASET EXACT OVERLAP")
print("=" * 72)


# ============================================================
# 1. INHERITED PROVENANCE
# ============================================================

check(
    "Stage 03 manifest checksum",
    sha256(PREVIOUS) == EXPECTED_PREVIOUS
)

previous = json.loads(
    PREVIOUS.read_text()
)

check(
    "Stage 03 validation passed",
    previous["failed_validation_checks"] == 0
)

for item in previous["exported_artifacts"]:

    path = ROOT / item["path"]

    check(
        f"Verified source artifact: {path.name}",
        path.is_file()
        and sha256(path) == item["sha256"]
    )

crosswalk_path = T / "03B_verified_requirement_crosswalk.csv"

crosswalk_manifest_path = (
    V / "03B_dataset_crosswalk_manifest.json"
)

check(
    "Verified crosswalk provenance",
    sha256(crosswalk_manifest_path)
    == previous["crosswalk_manifest_sha256"]
)

crosswalk_manifest = json.loads(
    crosswalk_manifest_path.read_text()
)

for item in crosswalk_manifest["exported_artifacts"]:

    path = ROOT / item["path"]

    check(
        f"Verified crosswalk artifact: {path.name}",
        path.is_file()
        and sha256(path) == item["sha256"]
    )

print("Inherited research integrity: PASS")


# ============================================================
# 2. RECOVER DATASET SOURCES
# ============================================================

full_path = locate_verified_copy(

    ROOT / "dataset/exploration",

    "Promise++_utf8_candidate.csv"
)

primary_path = locate_verified_copy(

    ROOT / "dataset/preparation",

    "02_primary_population_candidate.csv"
)

inventory = pd.read_csv(
    T / "01_candidate_dataset_inventory.csv"
)

matches = inventory.loc[

    inventory["filename"].eq(

        "Software Requirement Dataset (SR vs NSR)"
        " - After the Preprocessing.csv"
    ),

    "path"
]

check(
    "Unified preprocessing source identified",
    len(matches) == 1
)

external_path = Path(
    matches.iloc[0]
).expanduser()

check(
    "Unified source checksum",
    sha256(external_path)
    == previous["unified_source_hashes"]["preprocessing"]
)

print("\nDATASET SOURCES")

print("PROMISE++ full:", full_path.name)

print("PROMISE++ primary:", primary_path.name)

print("Unified external:", external_path.name)


# ============================================================
# 3. LOAD IDENTITY AND TEXT ONLY
# ============================================================

def read_selected(path, columns):

    for encoding in [
        "utf-8-sig",
        "cp1252",
        "iso-8859-1"
    ]:

        try:

            return pd.read_csv(
                path,

                encoding=encoding,

                dtype=str,

                keep_default_na=False,

                usecols=columns
            )

        except UnicodeDecodeError:

            continue

    raise UnicodeError(path)


promise_columns = [
    "requirementID",
    "projectID",
    "requirementText"
]

full = read_selected(
    full_path,
    promise_columns
)

primary = read_selected(
    primary_path,
    promise_columns
)

external = read_selected(

    external_path,

    [
        "Requirement ID",
        "Project ID",
        "Datasets",
        "Requirement Text (Original Requirement)"
    ]
)

crosswalk = pd.read_csv(

    crosswalk_path,

    dtype=str,

    keep_default_na=False
)

check(
    "Original full population",
    len(full) == 3650
)

check(
    "Original primary population",
    len(primary) == 1726
)

check(
    "Unified population",
    len(external) == 8854
)

check(
    "Primary IDs belong to original population",
    set(primary["requirementID"])
    <= set(full["requirementID"])
)

check(
    "Verified crosswalk population",
    len(crosswalk) == 8843
)

for frame, column in [
    (full, "requirementID"),
    (primary, "requirementID"),
    (external, "Requirement ID")
]:

    frame[column] = frame[column].str.strip()

    check(
        f"Requirement IDs unique: {column}",
        frame[column].is_unique
    )

print("\nPopulation checks: PASS")


# ============================================================
# 4. EXACT AND NORMALIZED TEXT OVERLAP
# ============================================================

full_text = full["requirementText"]

primary_text = primary["requirementText"]

external_text = external[
    "Requirement Text (Original Requirement)"
]

full_norm = full_text.map(normalize_text)

primary_norm = primary_text.map(normalize_text)

external_norm = external_text.map(normalize_text)

check(
    "Original full text nonblank",
    full_norm.ne("").all()
)

check(
    "Primary text nonblank",
    primary_norm.ne("").all()
)

check(
    "External text nonblank",
    external_norm.ne("").all()
)

full_raw_counts = Counter(full_text)

primary_raw_counts = Counter(primary_text)

full_norm_counts = Counter(full_norm)

primary_norm_counts = Counter(primary_norm)

external_norm_counts = Counter(external_norm)

paired_ids = set(
    crosswalk["preprocessing_requirement_id"]
)

records = pd.DataFrame({

    "requirement_id":
        external["Requirement ID"],

    "project_id":
        external["Project ID"],

    "dataset_source":
        external["Datasets"],

    "verified_annotation_pair":
        external["Requirement ID"].isin(paired_ids),

    "full_exact_matches":
        external_text.map(full_raw_counts).astype(int),

    "primary_exact_matches":
        external_text.map(primary_raw_counts).astype(int),

    "full_normalized_matches":
        external_norm.map(full_norm_counts).astype(int),

    "primary_normalized_matches":
        external_norm.map(primary_norm_counts).astype(int),

    "external_normalized_text_frequency":
        external_norm.map(external_norm_counts).astype(int)
})

records["full_overlap"] = (
    records["full_normalized_matches"].gt(0)
)

records["primary_overlap"] = (
    records["primary_normalized_matches"].gt(0)
)

records["external_duplicate_group"] = (
    records["external_normalized_text_frequency"].gt(1)
)

check(
    "Primary overlaps contained within full overlaps",
    (
        ~records["primary_overlap"]
        | records["full_overlap"]
    ).all()
)

check(
    "Exact primary matches contained in normalized matches",
    (
        records["primary_exact_matches"]
        <= records["primary_normalized_matches"]
    ).all()
)

check(
    "Verified annotation pairs reproduced",
    int(records["verified_annotation_pair"].sum())
    == 8843
)


# ============================================================
# 5. SOURCE-SPECIFIC OVERLAP
# ============================================================

source_profiles = []

for source, frame in records.groupby(
    "dataset_source"
):

    paired = frame.loc[
        frame["verified_annotation_pair"]
    ]

    source_profiles.append({

        "dataset_source": source,

        "records": len(frame),

        "full_overlap_records":
            int(frame["full_overlap"].sum()),

        "primary_overlap_records":
            int(frame["primary_overlap"].sum()),

        "full_overlap_percentage":
            100 * frame["full_overlap"].mean(),

        "primary_overlap_percentage":
            100 * frame["primary_overlap"].mean(),

        "verified_annotation_pairs":
            len(paired),

        "verified_pairs_without_exact_full_overlap":

            int(
                (~paired["full_overlap"]).sum()
            ),

        "duplicate_group_records":

            int(
                frame["external_duplicate_group"].sum()
            )
    })

sources = pd.DataFrame(
    source_profiles
)

paired = records.loc[
    records["verified_annotation_pair"]
]

summary = pd.DataFrame([

    {
        "comparison": "UNIFIED_VS_FULL_PROMISE_PLUS_PLUS",

        "external_records": len(records),

        "raw_exact_overlap_records":
            int(records["full_exact_matches"].gt(0).sum()),

        "normalized_exact_overlap_records":
            int(records["full_overlap"].sum()),

        "no_normalized_exact_overlap_records":
            int((~records["full_overlap"]).sum())
    },

    {
        "comparison": "UNIFIED_VS_PRIMARY_DSHC",

        "external_records": len(records),

        "raw_exact_overlap_records":
            int(records["primary_exact_matches"].gt(0).sum()),

        "normalized_exact_overlap_records":
            int(records["primary_overlap"].sum()),

        "no_normalized_exact_overlap_records":
            int((~records["primary_overlap"]).sum())
    },

    {
        "comparison": "VERIFIED_PAIRED_VS_FULL_PROMISE_PLUS_PLUS",

        "external_records": len(paired),

        "raw_exact_overlap_records":
            int(paired["full_exact_matches"].gt(0).sum()),

        "normalized_exact_overlap_records":
            int(paired["full_overlap"].sum()),

        "no_normalized_exact_overlap_records":
            int((~paired["full_overlap"]).sum())
    }
])

check(
    "Source profiles cover external population",
    sources["records"].sum() == len(records)
)

check(
    "Overlap summary reconciled",
    (
        summary["normalized_exact_overlap_records"]
        + summary["no_normalized_exact_overlap_records"]
        == summary["external_records"]
    ).all()
)


# ============================================================
# 6. EXPORT ARTIFACTS
# ============================================================

records.to_csv(
    EXPORTS["records"],
    index=False
)

sources.to_csv(
    EXPORTS["sources"],
    index=False
)

summary.to_csv(
    EXPORTS["summary"],
    index=False
)

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "stage": "04A",

    "status": "EXACT_OVERLAP_AUDIT_COMPLETED",

    "previous_manifest_sha256": sha256(PREVIOUS),

    "source_sha256": {

        "promise_plus_plus_full": sha256(full_path),

        "promise_plus_plus_primary": sha256(primary_path),

        "unified_external": sha256(external_path)
    },

    "full_promise_records": len(full),

    "primary_promise_records": len(primary),

    "external_records": len(external),

    "verified_annotation_pairs": len(paired),

    "full_normalized_overlap_records":
        int(records["full_overlap"].sum()),

    "primary_normalized_overlap_records":
        int(records["primary_overlap"].sum()),

    "near_duplicate_overlap_audited": False,

    "cross_dataset_project_provenance_verified": False,

    "external_independence_established": False,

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
print("04A | FINAL CROSS-DATASET OVERLAP SUMMARY")
print("=" * 72)

print(
    "Full PROMISE++ records   :",
    len(full)
)

print(
    "Primary DSHC records     :",
    len(primary)
)

print(
    "Unified external records :",
    len(external)
)

print(
    "Verified annotation pairs:",
    len(paired)
)

print(
    "Validation checks        :",
    len(CHECKS)
)

print(
    "Failed validation checks :",
    manifest["failed_validation_checks"]
)

print("\nOVERLAP SUMMARY")

print(
    summary.to_string(index=False)
)

print("\nOVERLAP BY DATASET SOURCE")

print(
    sources.to_string(index=False)
)

print("\nRESEARCH STATUS")

print("Exact text overlap audit       : COMPLETED")
print("Normalized text overlap audit  : COMPLETED")
print("Near-duplicate audit           : PENDING")
print("Cross-dataset project mapping  : PENDING")
print("External independence          : UNVERIFIED")
print("External dataset approved      : NO")
print("Model training                 : NO")

print("\nManifest checksum:")

print(
    sha256(EXPORTS["manifest"])
)

print("=" * 72)
print("04A | CROSS-DATASET EXACT OVERLAP COMPLETED")
print("=" * 72)
