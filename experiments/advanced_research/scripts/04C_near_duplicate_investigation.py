from pathlib import Path
import hashlib
import json
import unicodedata

import arff
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

EXT = ROOT / "experiments/advanced_research"

T = EXT / "outputs/tables"
V = EXT / "outputs/validated"

PREVIOUS = (
    V / "04B_promise_plus_overlap_manifest.json"
)

EXPECTED_PREVIOUS = (
    "bb3fff3fc49ca9294f7d69580485c3276"
    "ebde303d1d4dcac35123de185e2c3e7"
)

SCREENING_THRESHOLDS = [
    0.80,
    0.85,
    0.90,
    0.95
]

CONSERVATIVE_THRESHOLD = 0.85

BATCH_SIZE = 128

EXPORTS = {

    "records":
        T / "04C_near_duplicate_profiles.csv",

    "sources":
        T / "04C_near_duplicate_source_summary.csv",

    "thresholds":
        T / "04C_similarity_threshold_sensitivity.csv",

    "manifest":
        V / "04C_near_duplicate_manifest.json"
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
            "NFKC",
            str(value)
        )

        .casefold()
        .split()
    )


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("04C | CROSS-DATASET NEAR-DUPLICATE INVESTIGATION")
print("=" * 72)


# ============================================================
# 1. INHERITED PROVENANCE
# ============================================================

check(
    "Stage 04B manifest checksum",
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

check(
    "Previous validation passed",
    previous["failed_validation_checks"] == 0
)

print("Inherited research integrity: PASS")


# ============================================================
# 2. RECOVER ORIGINAL DATASETS
# ============================================================

matches = sorted(

    (
        ROOT / "dataset/exploration"
    ).rglob(

        "Promise++_utf8_candidate.csv"
    )
)

check(
    "Original PROMISE++ dataset recovered",
    len(matches) > 0
)

expected_full = previous[
    "comparison_source_sha256"
][
    "promise_plus_plus_full"
]

check(
    "All recovered copies checksum verified",
    all(
        sha256(path) == expected_full

        for path in matches
    )
)

full_path = matches[0]

promise_path = Path(

    previous["promise_plus_repaired_source"]

).expanduser()

check(
    "PROMISE+ repaired source verified",
    sha256(promise_path)
    == previous["promise_plus_repaired_sha256"]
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
    "Unified dataset source unique",
    len(matches) == 1
)

unified_path = Path(
    matches.iloc[0]
).expanduser()

check(
    "Unified dataset checksum verified",
    sha256(unified_path)

    == previous["comparison_source_sha256"][
        "unified_external"
    ]
)


# ============================================================
# 3. LOAD TEXT AND PROVENANCE METADATA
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

    [
        "requirementID",
        "projectID",
        "requirementText"
    ]
)

with promise_path.open(
    encoding="utf-8-sig"
) as handle:

    document = arff.load(handle)

promise = pd.DataFrame(

    document["data"],

    columns=[
        name
        for name, _ in document["attributes"]
    ]

)[[
    "ProjectID",
    "RequirementText"
]].fillna("").astype(str)

del document

promise["reference_position"] = range(
    1,
    len(promise) + 1
)

unified = read_selected(

    unified_path,

    [
        "Requirement ID",
        "Project ID",
        "Datasets",
        "Requirement Text (Original Requirement)"
    ]
)

check(
    "Full PROMISE++ records",
    len(full) == 3650
)

check(
    "PROMISE+ records",
    len(promise) == 3677
)

check(
    "Unified records",
    len(unified) == 8854
)

full_text = full["requirementText"].map(
    normalize_text
)

promise_text = promise["RequirementText"].map(
    normalize_text
)

unified_text = unified[
    "Requirement Text (Original Requirement)"
].map(
    normalize_text
)

check(
    "All normalized texts nonblank",
    full_text.ne("").all()

    and promise_text.ne("").all()

    and unified_text.ne("").all()
)

print("Dataset population checks: PASS")


# ============================================================
# 4. CONSTRUCT SIMILARITY REPRESENTATION
# ============================================================

print("\nConstructing character TF-IDF representation")

reference_texts = sorted(

    set(full_text)

    | set(promise_text)
)

vectorizer = TfidfVectorizer(

    analyzer="char",

    ngram_range=(3, 4),

    min_df=1,

    sublinear_tf=True,

    norm="l2",

    dtype=np.float32
)

# Fit only the unsupervised reference-text
# similarity representation. No labels are used.

vectorizer.fit(reference_texts)

X_full = vectorizer.transform(full_text)

X_promise = vectorizer.transform(promise_text)

X_unified = vectorizer.transform(unified_text)

print(
    "Similarity vocabulary:",
    len(vectorizer.vocabulary_)
)

print("PROMISE++ matrix:", X_full.shape)

print("PROMISE+ matrix :", X_promise.shape)

print("Unified matrix  :", X_unified.shape)


# ============================================================
# 5. BATCHED MAXIMUM COSINE SIMILARITY
# ============================================================

def nearest_neighbors(query, reference, label):

    best_scores = np.zeros(

        query.shape[0],

        dtype=np.float32
    )

    best_indices = np.zeros(

        query.shape[0],

        dtype=np.int64
    )

    for start in range(
        0,
        query.shape[0],
        BATCH_SIZE
    ):

        end = min(

            start + BATCH_SIZE,

            query.shape[0]
        )

        similarities = (

            query[start:end]

            @ reference.T

        ).toarray()

        local_indices = similarities.argmax(
            axis=1
        )

        local_scores = similarities[

            np.arange(end - start),

            local_indices
        ]

        best_scores[start:end] = np.clip(

            local_scores,

            0,

            1
        )

        best_indices[start:end] = local_indices

        if (
            end % 1024 == 0
            or end == query.shape[0]
        ):

            print(
                f"{label}: {end}/{query.shape[0]}"
            )

    return best_scores, best_indices


print("\nComparing unified data against PROMISE++")

full_scores, full_index = nearest_neighbors(

    X_unified,

    X_full,

    "PROMISE++"
)

print("\nComparing unified data against PROMISE+")

promise_scores, promise_index = nearest_neighbors(

    X_unified,

    X_promise,

    "PROMISE+"
)

check(
    "All similarity scores finite",
    np.isfinite(full_scores).all()

    and np.isfinite(promise_scores).all()
)


# ============================================================
# 6. EXACT AND NEAR-DUPLICATE FLAGS
# ============================================================

full_exact = unified_text.isin(
    set(full_text)
)

promise_exact = unified_text.isin(
    set(promise_text)
)

check(
    "PROMISE++ exact overlap reproduced",
    int(full_exact.sum()) == 1116
)

check(
    "PROMISE+ exact overlap reproduced",
    int(promise_exact.sum()) == 1178
)

exact_union = (

    full_exact

    | promise_exact
)

maximum_similarity = np.maximum(

    full_scores,

    promise_scores
)

query_nonzero = np.asarray(

    X_unified.getnnz(axis=1)

).ravel().gt(0) if hasattr(

    np.asarray(X_unified.getnnz(axis=1)).ravel(),

    "gt"

) else (

    np.asarray(
        X_unified.getnnz(axis=1)
    ).ravel() > 0
)

profiles = pd.DataFrame({

    "requirement_id":
        unified["Requirement ID"],

    "project_id":
        unified["Project ID"],

    "dataset_source":
        unified["Datasets"],

    "exact_overlap_promise_plus_plus":
        full_exact,

    "exact_overlap_promise_plus":
        promise_exact,

    "exact_overlap_either_reference":
        exact_union,

    "maximum_similarity_promise_plus_plus":
        full_scores,

    "nearest_promise_plus_plus_id":
        full.iloc[full_index]["requirementID"].to_numpy(),

    "nearest_promise_plus_plus_project":
        full.iloc[full_index]["projectID"].to_numpy(),

    "maximum_similarity_promise_plus":
        promise_scores,

    "nearest_promise_plus_position":
        promise.iloc[promise_index][
            "reference_position"
        ].to_numpy(),

    "nearest_promise_plus_project":
        promise.iloc[promise_index][
            "ProjectID"
        ].to_numpy(),

    "maximum_reference_similarity":
        maximum_similarity,

    "similarity_representation_available":
        query_nonzero
})

for score_column, reference_columns in [

    (
        "maximum_similarity_promise_plus_plus",

        [
            "nearest_promise_plus_plus_id",

            "nearest_promise_plus_plus_project"
        ]
    ),

    (
        "maximum_similarity_promise_plus",

        [
            "nearest_promise_plus_position",

            "nearest_promise_plus_project"
        ]
    )
]:

    for column in reference_columns:

        profiles[column] = profiles[column].astype(
            "string"
        )

        profiles.loc[
            profiles[score_column].eq(0),
            column
        ] = pd.NA

profiles["near_duplicate_candidate"] = (

    ~profiles["exact_overlap_either_reference"]

    & profiles["maximum_reference_similarity"].ge(
        CONSERVATIVE_THRESHOLD
    )
)

profiles["screening_exclusion_candidate"] = (

    profiles["exact_overlap_either_reference"]

    | profiles["near_duplicate_candidate"]

    | ~profiles["similarity_representation_available"]
)

profiles["passes_text_screen"] = (

    ~profiles["screening_exclusion_candidate"]
)


# ============================================================
# 7. THRESHOLD SENSITIVITY
# ============================================================

threshold_records = []

for threshold in SCREENING_THRESHOLDS:

    near = (

        ~profiles["exact_overlap_either_reference"]

        & profiles["maximum_reference_similarity"].ge(
            threshold
        )
    )

    threshold_records.append({

        "similarity_threshold": threshold,

        "exact_overlap_records":
            int(exact_union.sum()),

        "additional_near_duplicate_candidates":
            int(near.sum()),

        "unavailable_representation_records":

            int(
                (
                    ~profiles[
                        "similarity_representation_available"
                    ]

                    & ~profiles[
                        "exact_overlap_either_reference"
                    ]
                ).sum()
            ),

        "records_passing_text_screen":

            int(

                (

                    ~exact_union

                    & ~near

                    & profiles[
                        "similarity_representation_available"
                    ]

                ).sum()
            )
    })

thresholds = pd.DataFrame(
    threshold_records
)


# ============================================================
# 8. SOURCE-SPECIFIC RESULTS
# ============================================================

sources = (

    profiles.groupby("dataset_source")

    .agg(

        records=(
            "requirement_id",
            "size"
        ),

        exact_overlap_records=(
            "exact_overlap_either_reference",
            "sum"
        ),

        near_duplicate_candidates=(
            "near_duplicate_candidate",
            "sum"
        ),

        unavailable_representation_records=(
            "similarity_representation_available",
            lambda values: int((~values).sum())
        ),

        records_passing_text_screen=(
            "passes_text_screen",
            "sum"
        )
    )

    .reset_index()
)

sources["passing_percentage"] = (

    sources["records_passing_text_screen"]

    / sources["records"]

    * 100
)

check(
    "All external records profiled",
    len(profiles) == len(unified)
)

check(
    "Source aggregation reconciled",
    sources["records"].sum() == len(unified)
)

check(
    "Candidate screening counts reconciled",
    int(
        profiles["passes_text_screen"].sum()
    )

    + int(
        profiles["screening_exclusion_candidate"].sum()
    )

    == len(profiles)
)

check(
    "Threshold sensitivity monotonic",

    thresholds[
        "additional_near_duplicate_candidates"
    ]

    .is_monotonic_decreasing
)


# ============================================================
# 9. EXPORT
# ============================================================

profiles.to_csv(
    EXPORTS["records"],
    index=False
)

sources.to_csv(
    EXPORTS["sources"],
    index=False
)

thresholds.to_csv(
    EXPORTS["thresholds"],
    index=False
)

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "stage": "04C",

    "status": "NEAR_DUPLICATE_SCREENING_COMPLETED",

    "previous_manifest_sha256": sha256(PREVIOUS),

    "method": "CHARACTER_TFIDF_COSINE_SIMILARITY",

    "ngram_range": [3, 4],

    "similarity_thresholds": SCREENING_THRESHOLDS,

    "conservative_screening_threshold":
        CONSERVATIVE_THRESHOLD,

    "external_records": len(profiles),

    "exact_overlap_records":
        int(exact_union.sum()),

    "near_duplicate_candidates":

        int(
            profiles["near_duplicate_candidate"].sum()
        ),

    "records_passing_text_screen":

        int(
            profiles["passes_text_screen"].sum()
        ),

    "predictive_model_training_performed": False,

    "class_or_defect_labels_used_for_similarity": False,

    "external_project_independence_verified": False,

    "near_duplicate_candidates_manually_verified": False,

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
print("04C | FINAL NEAR-DUPLICATE SUMMARY")
print("=" * 72)

print("External requirements:", len(profiles))

print(
    "Exact overlaps:",
    manifest["exact_overlap_records"]
)

print(
    "Additional near-duplicate candidates:",
    manifest["near_duplicate_candidates"]
)

print(
    "Records passing text screen:",
    manifest["records_passing_text_screen"]
)

print("Validation checks:", len(CHECKS))

print(
    "Failed validation checks:",
    manifest["failed_validation_checks"]
)

print("\nSOURCE-SPECIFIC SCREENING")

print(
    sources.to_string(index=False)
)

print("\nSIMILARITY THRESHOLD SENSITIVITY")

print(
    thresholds.to_string(index=False)
)

print("\nRESEARCH STATUS")

print("Exact overlap audit          : COMPLETED")
print("Near-duplicate screening     : COMPLETED")
print("Project provenance mapping   : PENDING")
print("External independence        : UNVERIFIED")
print("External dataset approval    : NO")
print("Predictive model training    : NO")

print("\nManifest checksum:")

print(
    sha256(EXPORTS["manifest"])
)

print("=" * 72)
print("04C | NEAR-DUPLICATE INVESTIGATION COMPLETED")
print("=" * 72)
