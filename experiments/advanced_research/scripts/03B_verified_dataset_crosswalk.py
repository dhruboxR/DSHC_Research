from pathlib import Path
import hashlib
import json

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

EXT = ROOT / "experiments/advanced_research"

T = EXT / "outputs/tables"
V = EXT / "outputs/validated"

PREVIOUS = (
    V / "02_dataset_schema_inspection_manifest.json"
)

EXPECTED_PREVIOUS = (
    "2a118d1fe0aff08464a7098c158e1e9b7"
    "562acbfea7eeeb00c81639deb75e8a7"
)

CROSSWALK = T / "03B_verified_requirement_crosswalk.csv"

QUARANTINE = T / "03B_unreconciled_requirement_register.csv"

MANIFEST = V / "03B_dataset_crosswalk_manifest.json"

for path in [
    CROSSWALK,
    QUARANTINE,
    MANIFEST
]:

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
print("03B | VERIFIED DATASET CROSSWALK")
print("=" * 72)

check(
    "Stage 02 manifest checksum",
    sha256(PREVIOUS) == EXPECTED_PREVIOUS
)

previous = json.loads(
    PREVIOUS.read_text()
)

for artifact in previous["exported_artifacts"]:

    path = ROOT / artifact["path"]

    check(
        f"Verified artifact: {path.name}",
        path.is_file()
        and sha256(path) == artifact["sha256"]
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


pre_path = locate(
    "Software Requirement Dataset (SR vs NSR)"
    " - After the Preprocessing.csv"
)

post_path = locate(
    "Software Requirement Dataset (SR vs NSR)"
    " - After the Processing.csv"
)

original_hashes = {

    "preprocessing": sha256(pre_path),

    "processing": sha256(post_path)
}


# ============================================================
# 1. LOAD IDENTITY METADATA
# ============================================================

ID = "Requirement ID"

TEXT = "Requirement Text (Original Requirement)"

KEYS = [
    "Datasets",
    "Project ID",
    TEXT,
    "Class"
]

columns = [
    ID,
    *KEYS
]


def read(path):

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


pre = read(pre_path)
post = read(post_path)

for frame in [pre, post]:

    frame[ID] = frame[ID].str.strip()

    frame["record_position"] = (
        range(1, len(frame) + 1)
    )

    check(
        "Requirement IDs nonblank",
        frame[ID].ne("").all()
    )

    check(
        "Requirement IDs unique",
        frame[ID].is_unique
    )


# ============================================================
# 2. STRICT EXACT-CONTENT MATCHING
# ============================================================

def eligible(frame):

    required = [
        "Datasets",
        "Project ID",
        TEXT
    ]

    complete = (
        frame[required]
        .apply(
            lambda column: column.str.strip().ne("")
        )
        .all(axis=1)
    )

    unique = ~frame.duplicated(
        KEYS,
        keep=False
    )

    return frame.loc[
        complete & unique
    ].copy()


pre_unique = eligible(pre)

post_unique = eligible(post)

matched = pre_unique.merge(

    post_unique,

    on=KEYS,

    how="inner",

    suffixes=("_pre", "_post"),

    validate="one_to_one"
)

check(
    "Verified matches recovered",
    len(matched) > 0
)

check(
    "Preprocessing crosswalk IDs unique",
    matched[f"{ID}_pre"].is_unique
)

check(
    "Processing crosswalk IDs unique",
    matched[f"{ID}_post"].is_unique
)

same_id = matched[
    f"{ID}_pre"
].eq(
    matched[f"{ID}_post"]
)

same_position = matched[
    "record_position_pre"
].eq(
    matched["record_position_post"]
)

crosswalk = pd.DataFrame({

    "preprocessing_requirement_id":
        matched[f"{ID}_pre"],

    "processing_requirement_id":
        matched[f"{ID}_post"],

    "preprocessing_record_position":
        matched["record_position_pre"],

    "processing_record_position":
        matched["record_position_post"],

    "same_original_id":
        same_id,

    "same_record_position":
        same_position,

    "matching_method":
        "EXACT_UNIQUE_CONTENT_KEY",

    "verified_identity":
        True
})


# ============================================================
# 3. QUARANTINE UNRESOLVED IDENTITIES
# ============================================================

quarantine_records = []

mapped_pre = set(
    crosswalk["preprocessing_requirement_id"]
)

mapped_post = set(
    crosswalk["processing_requirement_id"]
)


def quarantine(frame, other, mapped, version):

    other_counts = (
        other.groupby(
            KEYS,
            dropna=False
        )
        .size()
        .to_dict()
    )

    own_counts = (
        frame.groupby(
            KEYS,
            dropna=False
        )
        .size()
        .to_dict()
    )

    for row in frame.to_dict("records"):

        if row[ID] in mapped:

            continue

        key = tuple(
            row[column]
            for column in KEYS
        )

        if any(
            not row[column].strip()
            for column in [
                "Datasets",
                "Project ID",
                TEXT
            ]
        ):

            reason = "MISSING_IDENTITY_METADATA"

        elif (
            own_counts.get(key, 0) > 1
            or other_counts.get(key, 0) > 1
        ):

            reason = "AMBIGUOUS_DUPLICATE_CONTENT"

        else:

            reason = "NO_EXACT_CONTENT_MATCH"

        quarantine_records.append({

            "dataset_version": version,

            "requirement_id": row[ID],

            "record_position": row["record_position"],

            "reason": reason,

            "annotation_transfer_authorized": False

        })


quarantine(
    pre,
    post,
    mapped_pre,
    "PREPROCESSING"
)

quarantine(
    post,
    pre,
    mapped_post,
    "PROCESSING"
)

unresolved = pd.DataFrame(

    quarantine_records,

    columns=[
        "dataset_version",
        "requirement_id",
        "record_position",
        "reason",
        "annotation_transfer_authorized"
    ]
)

pre_unresolved = unresolved.loc[
    unresolved["dataset_version"].eq(
        "PREPROCESSING"
    )
]

post_unresolved = unresolved.loc[
    unresolved["dataset_version"].eq(
        "PROCESSING"
    )
]


# ============================================================
# 4. CROSSWALK VALIDATION
# ============================================================

check(
    "Preprocessing population reconciled",
    len(crosswalk) + len(pre_unresolved)
    == len(pre)
)

check(
    "Processing population reconciled",
    len(crosswalk) + len(post_unresolved)
    == len(post)
)

check(
    "No mapped preprocessing IDs quarantined",
    mapped_pre.isdisjoint(
        pre_unresolved["requirement_id"]
    )
)

check(
    "No mapped processing IDs quarantined",
    mapped_post.isdisjoint(
        post_unresolved["requirement_id"]
    )
)

check(
    "Original preprocessing source unchanged",
    sha256(pre_path)
    == original_hashes["preprocessing"]
)

check(
    "Original processing source unchanged",
    sha256(post_path)
    == original_hashes["processing"]
)


# ============================================================
# 5. EXPORT VERIFIED CROSSWALK
# ============================================================

crosswalk.to_csv(
    CROSSWALK,
    index=False
)

unresolved.to_csv(
    QUARANTINE,
    index=False
)

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "stage": "03B",

    "status": "VERIFIED_CROSSWALK_COMPLETED",

    "previous_manifest_sha256": sha256(PREVIOUS),

    "source_sha256": original_hashes,

    "preprocessing_records": len(pre),

    "processing_records": len(post),

    "verified_matches": len(crosswalk),

    "same_original_ids": int(same_id.sum()),

    "reassigned_ids": int((~same_id).sum()),

    "same_record_positions": int(
        same_position.sum()
    ),

    "preprocessing_unresolved": len(pre_unresolved),

    "processing_unresolved": len(post_unresolved),

    "matching_fields": KEYS,

    "row_position_used_as_matching_key": False,

    "ambiguous_matches_accepted": False,

    "classification_or_defect_annotations_modified": False,

    "annotation_transfer_performed": False,

    "external_dataset_approved": False,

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
            CROSSWALK,
            QUARANTINE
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
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("03B | FINAL DATASET CROSSWALK SUMMARY")
print("=" * 72)

print("Preprocessing records      :", len(pre))

print("Processing records         :", len(post))

print("Verified one-to-one matches:", len(crosswalk))

print("Original IDs preserved     :", int(same_id.sum()))

print("Reassigned IDs reconciled  :", int((~same_id).sum()))

print("Matching record positions  :", int(same_position.sum()))

print("Preprocessing unresolved   :", len(pre_unresolved))

print("Processing unresolved      :", len(post_unresolved))

print("Validation checks          :", len(CHECKS))

print("Failed validation checks   :", manifest[
    "failed_validation_checks"
])

print("\nQUARANTINE REASONS")

if not unresolved.empty:

    print(
        unresolved.groupby(
            ["dataset_version", "reason"]
        )
        .size()
        .reset_index(name="records")
        .to_string(index=False)
    )

print("\nRESEARCH STATUS")

print("Verified content-based crosswalk : COMPLETED")
print("Row-order matching used          : NO")
print("Ambiguous identities accepted    : NO")
print("Defect annotations transferred    : NO")
print("Original source files modified   : NO")
print("External dataset approved        : NO")
print("Model training                   : NO")

print("\nManifest checksum:")

print(
    sha256(MANIFEST)
)

print("=" * 72)
print("03B | VERIFIED DATASET CROSSWALK COMPLETED")
print("=" * 72)
