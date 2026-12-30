from pathlib import Path
from collections import Counter
import hashlib
import json
import unicodedata

import pandas as pd
import arff


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

EXT = ROOT / "experiments/advanced_research"

T = EXT / "outputs/tables"
V = EXT / "outputs/validated"

PREVIOUS = (
    V / "04A_cross_dataset_overlap_manifest.json"
)

EXPECTED_PREVIOUS = (
    "25cafc4ed13ccffac087ed45ca2830d28"
    "088d699af7063134f086f805dd51caf"
)

EXPORTS = {

    "records":
        T / "04B_promise_plus_overlap_records.csv",

    "summary":
        T / "04B_promise_plus_overlap_summary.csv",

    "sources":
        T / "04B_unified_overlap_with_promise_plus.csv",

    "manifest":
        V / "04B_promise_plus_overlap_manifest.json"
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

    return " ".join(

        unicodedata.normalize(
            "NFKC", str(value)
        )

        .casefold()
        .split()
    )


def locate(directory, filename):

    matches = sorted(
        directory.rglob(filename)
    )

    check(
        f"Source recovered: {filename}",
        len(matches) > 0
    )

    check(
        f"Source copies consistent: {filename}",
        len({
            sha256(path)
            for path in matches
        }) == 1
    )

    return matches[0]


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("04B | PROMISE+ CROSS-DATASET OVERLAP")
print("=" * 72)


# ============================================================
# 1. INHERITED RESEARCH PROVENANCE
# ============================================================

check(
    "Stage 04A manifest checksum",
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

print("Stage 04A provenance: PASS")


# ============================================================
# 2. RECOVER DATASET SOURCES
# ============================================================

full_path = locate(

    ROOT / "dataset/exploration",

    "Promise++_utf8_candidate.csv"
)

primary_path = locate(

    ROOT / "dataset/preparation",

    "02_primary_population_candidate.csv"
)

inventory = pd.read_csv(
    T / "01_candidate_dataset_inventory.csv"
)

unified_rows = inventory.loc[

    inventory["filename"].eq(

        "Software Requirement Dataset (SR vs NSR)"
        " - After the Preprocessing.csv"
    ),

    "path"
]

check(
    "Unified dataset source unique",
    len(unified_rows) == 1
)

unified_path = Path(
    unified_rows.iloc[0]
).expanduser()

for name, path in [

    ("promise_plus_plus_full", full_path),

    ("promise_plus_plus_primary", primary_path),

    ("unified_external", unified_path)

]:

    check(
        f"Dataset checksum verified: {name}",
        sha256(path)
        == previous["source_sha256"][name]
    )

# Prefer the previously repaired PROMISE+ dataset.
# Do not silently substitute the original malformed ARFF.

promise_path = (

    Path.home()

    / "Unofficial Thesis"

    / "promise_exploration_p1"

    / "outputs/validated/Promise+_repaired.arff"
)

if not promise_path.is_file():

    matches = list(

        (
            Path.home()
            / "Unofficial Thesis"
        ).rglob(
            "Promise+_repaired.arff"
        )
    )

    check(
        "Previously repaired PROMISE+ source recovered",
        len(matches) > 0
    )

    check(
        "Repaired PROMISE+ copies consistent",
        len({
            sha256(path)
            for path in matches
        }) == 1
    )

    promise_path = matches[0]

promise_hash = sha256(promise_path)

print("\nPROMISE+ source:", promise_path.name)

print("PROMISE+ checksum:", promise_hash)


# ============================================================
# 3. READ PROMISE+ ARFF
# ============================================================

with promise_path.open(
    "r",
    encoding="utf-8-sig"
) as handle:

    document = arff.load(handle)

attributes = [
    name
    for name, _ in document["attributes"]
]

check(
    "PROMISE+ expected schema",
    attributes == [
        "ProjectID",
        "RequirementText",
        "_class_"
    ]
)

promise = pd.DataFrame(
    document["data"],
    columns=attributes
)[[
    "ProjectID",
    "RequirementText"
]].copy()

del document

promise = promise.fillna("").astype(str)

check(
    "PROMISE+ expected population",
    len(promise) == 3677
)

check(
    "PROMISE+ expected project count",
    promise["ProjectID"].nunique() == 88
)

print("PROMISE+ records:", len(promise))


# ============================================================
# 4. LOAD COMPARISON TEXT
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


full = read_selected(
    full_path,
    ["requirementText"]
)

primary = read_selected(
    primary_path,
    ["requirementText"]
)

unified = read_selected(

    unified_path,

    [
        "Requirement ID",
        "Datasets",
        "Requirement Text (Original Requirement)"
    ]
)

check(
    "Full PROMISE++ population",
    len(full) == 3650
)

check(
    "Primary DSHC population",
    len(primary) == 1726
)

check(
    "Unified population",
    len(unified) == 8854
)


# ============================================================
# 5. EXACT TEXT COMPARISONS
# ============================================================

promise_raw = promise["RequirementText"]

promise_norm = promise_raw.map(normalize_text)

check(
    "PROMISE+ normalized texts nonblank",
    promise_norm.ne("").all()
)

comparison_sources = {

    "FULL_PROMISE_PLUS_PLUS":
        full["requirementText"],

    "PRIMARY_DSHC":
        primary["requirementText"],

    "UNIFIED_MULTI_SOURCE":
        unified[
            "Requirement Text (Original Requirement)"
        ]
}

records = pd.DataFrame({

    "promise_plus_record_position":
        range(1, len(promise) + 1),

    "project_id":
        promise["ProjectID"]
})

summary_records = []

for name, values in comparison_sources.items():

    raw_counts = Counter(values)

    norm_counts = Counter(
        values.map(normalize_text)
    )

    exact = promise_raw.map(
        raw_counts
    ).astype(int)

    normalized = promise_norm.map(
        norm_counts
    ).astype(int)

    records[f"{name}_exact_matches"] = exact

    records[f"{name}_normalized_matches"] = normalized

    check(
        f"Exact overlap bounded: {name}",
        (exact <= normalized).all()
    )

    overlap = int(
        normalized.gt(0).sum()
    )

    summary_records.append({

        "comparison": name,

        "promise_plus_records": len(promise),

        "raw_exact_overlap_records":
            int(exact.gt(0).sum()),

        "normalized_exact_overlap_records":
            overlap,

        "no_normalized_exact_overlap_records":
            len(promise) - overlap,

        "normalized_overlap_percentage":
            100 * overlap / len(promise)
    })

check(
    "Primary overlap contained in full overlap",
    (

        records["PRIMARY_DSHC_normalized_matches"].eq(0)

        | records["FULL_PROMISE_PLUS_PLUS_normalized_matches"].gt(0)

    ).all()
)


# ============================================================
# 6. UNIFIED SOURCE-SPECIFIC OVERLAP
# ============================================================

promise_set = set(promise_norm)

unified["promise_plus_overlap"] = (

    unified[
        "Requirement Text (Original Requirement)"
    ]

    .map(normalize_text)

    .isin(promise_set)
)

sources = (

    unified.groupby("Datasets")

    .agg(

        records=(
            "Requirement ID",
            "size"
        ),

        promise_plus_overlap_records=(
            "promise_plus_overlap",
            "sum"
        )
    )

    .reset_index()
)

sources["overlap_percentage"] = (

    sources["promise_plus_overlap_records"]

    / sources["records"]

    * 100
)

summary = pd.DataFrame(summary_records)

check(
    "Source profiles reconcile",
    sources["records"].sum() == len(unified)
)

check(
    "PROMISE+ source unchanged",
    sha256(promise_path) == promise_hash
)


# ============================================================
# 7. EXPORT
# ============================================================

records.to_csv(
    EXPORTS["records"],
    index=False
)

summary.to_csv(
    EXPORTS["summary"],
    index=False
)

sources.to_csv(
    EXPORTS["sources"],
    index=False
)

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "stage": "04B",

    "status": "PROMISE_PLUS_EXACT_OVERLAP_COMPLETED",

    "previous_manifest_sha256": sha256(PREVIOUS),

    "promise_plus_repaired_source":

        "~/" + str(
            promise_path.relative_to(Path.home())
        ),

    "promise_plus_repaired_sha256": promise_hash,

    "promise_plus_records": len(promise),

    "comparison_source_sha256":
        previous["source_sha256"],

    "overlap_summary":
        summary.to_dict("records"),

    "near_duplicate_audit_performed": False,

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
print("04B | FINAL PROMISE+ OVERLAP SUMMARY")
print("=" * 72)

print("PROMISE+ requirements    :", len(promise))

print("Validation checks        :", len(CHECKS))

print(
    "Failed validation checks:",
    manifest["failed_validation_checks"]
)

print("\nPROMISE+ OVERLAP COMPARISONS")

print(
    summary.to_string(index=False)
)

print("\nUNIFIED DATASET OVERLAP WITH PROMISE+")

print(
    sources.to_string(index=False)
)

print("\nRESEARCH STATUS")

print("Exact overlap investigation : COMPLETED")
print("Near-duplicate investigation: PENDING")
print("External independence       : UNVERIFIED")
print("External dataset approval   : NO")
print("Model training              : NO")

print("\nManifest checksum:")

print(
    sha256(EXPORTS["manifest"])
)

print("=" * 72)
print("04B | PROMISE+ OVERLAP INVESTIGATION COMPLETED")
print("=" * 72)
