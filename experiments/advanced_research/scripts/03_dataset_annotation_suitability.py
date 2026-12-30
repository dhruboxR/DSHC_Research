from pathlib import Path
import hashlib
import json
import csv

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
    V / "02_dataset_schema_inspection_manifest.json"
)

EXPECTED_PREVIOUS = (
    "2a118d1fe0aff08464a7098c158e1e9b7"
    "562acbfea7eeeb00c81639deb75e8a7"
)

EXPORTS = {
    "classification": (
        T / "03_unified_classification_distribution.csv"
    ),
    "defects": (
        T / "03_unified_problem_type_distribution.csv"
    ),
    "sources": (
        T / "03_unified_source_distribution.csv"
    ),
    "compatibility": (
        T / "03_dataset_compatibility_register.csv"
    ),
    "report": (
        R / "03_dataset_annotation_suitability.txt"
    ),
    "manifest": (
        V / "03_dataset_annotation_suitability_manifest.json"
    )
}

for path in EXPORTS.values():

    if path.exists():

        raise FileExistsError(
            f"Existing artifact: {path}"
        )


# ============================================================
# UTILITIES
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


def distribution(values, column):

    values = values.astype(str).str.strip()

    values = values.replace(
        "",
        "<MISSING>"
    )

    counts = (
        values.value_counts(dropna=False)
        .rename_axis(column)
        .reset_index(name="records")
    )

    counts["percentage"] = (
        counts["records"]
        / len(values)
        * 100
    )

    return counts


# ============================================================
# 1. INHERITED RESEARCH VERIFICATION
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("03 | DATASET ANNOTATION SUITABILITY")
print("=" * 72)

check(
    "Stage 02 manifest available",
    PREVIOUS.is_file()
)

check(
    "Stage 02 manifest checksum",
    sha256(PREVIOUS) == EXPECTED_PREVIOUS
)

previous = json.loads(
    PREVIOUS.read_text()
)

for item in previous["exported_artifacts"]:

    path = ROOT / item["path"]

    check(
        f"Verified inherited artifact: {path.name}",
        path.is_file()
        and sha256(path) == item["sha256"]
    )

inventory = pd.read_csv(
    T / "01_candidate_dataset_inventory.csv"
)

schema_fields = pd.read_csv(
    T / "02_dataset_schema_fields.csv",
    keep_default_na=False
)

print("Stage 02 provenance: PASS")


def candidate(filename):

    matches = inventory.loc[
        inventory["filename"].eq(filename),
        "path"
    ]

    check(
        f"Unique candidate source: {filename}",
        len(matches) == 1
    )

    return Path(
        matches.iloc[0]
    ).expanduser()


# ============================================================
# 2. PROMISE++ TAXONOMY METADATA
# ============================================================

print("\nPROMISE++ TAXONOMY METADATA")

taxonomy_candidates = sorted(
    (
        ROOT / "dataset/preparation"
    ).rglob(
        "03_hierarchical_taxonomy.json"
    )
)

taxonomy = None

taxonomy_hash = None

if taxonomy_candidates:

    hashes = {
        sha256(path)
        for path in taxonomy_candidates
    }

    check(
        "Taxonomy copies consistent",
        len(hashes) == 1
    )

    taxonomy_path = taxonomy_candidates[0]

    taxonomy = json.loads(
        taxonomy_path.read_text()
    )

    taxonomy_hash = sha256(
        taxonomy_path
    )

    parents = taxonomy.get(
        "parent_labels",
        []
    )

    children = taxonomy.get(
        "child_labels",
        []
    )

    print("Parent categories:", len(parents))

    print("Child categories :", len(children))

    print("Parent labels:", parents)

    print("Child labels :", children)

else:

    print(
        "Frozen taxonomy location requires reconciliation."
    )


# ============================================================
# 3. PROMISE+ DECLARED CLASS TAXONOMY
# ============================================================

print("\nPROMISE+ CLASS TAXONOMY")

promise_class = schema_fields.loc[

    schema_fields["source"].eq("PROMISE_PLUS")

    & schema_fields["filename"].eq("Promise+.arff")

    & schema_fields["field"].str.lower().eq("_class_")

]

check(
    "PROMISE+ declared class recovered",
    len(promise_class) == 1
)

declaration = (
    promise_class.iloc[0]["declared_type"]
    .strip()
)

promise_labels = []

if declaration.startswith("{") and declaration.endswith("}"):

    promise_labels = [
        value.strip().strip("'\"")
        for value in next(
            csv.reader(
                [declaration[1:-1]]
            )
        )
    ]

print("Declared class count:", len(promise_labels))

print("Declared classes:", promise_labels)


# ============================================================
# 4. UNIFIED MULTI-SOURCE DATASET
# ============================================================

print("\nUNIFIED MULTI-SOURCE DATASET")

pre_path = candidate(
    "Software Requirement Dataset (SR vs NSR)"
    " - After the Preprocessing.csv"
)

post_path = candidate(
    "Software Requirement Dataset (SR vs NSR)"
    " - After the Processing.csv"
)

original_hashes = {
    "preprocessing": sha256(pre_path),
    "processing": sha256(post_path)
}

base_columns = [
    "Requirement ID",
    "Project ID",
    "Datasets",
    "Class",
    "Requirement Text (Original Requirement)"
]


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

    raise UnicodeError(
        f"Unable to read {path.name}"
    )


pre = read_selected(
    pre_path,
    base_columns
)

post = read_selected(

    post_path,

    base_columns + [
        "Problem Type",
        "Problem Description",
        "Improvement Suggestion",
        "Improved Requirement"
    ]
)

for frame in [pre, post]:

    frame["Requirement ID"] = (
        frame["Requirement ID"]
        .str.strip()
    )

check(
    "Preprocessing requirement IDs nonblank",
    pre["Requirement ID"].ne("").all()
)

check(
    "Processing requirement IDs nonblank",
    post["Requirement ID"].ne("").all()
)

check(
    "Preprocessing requirement IDs unique",
    pre["Requirement ID"].is_unique
)

check(
    "Processing requirement IDs unique",
    post["Requirement ID"].is_unique
)



# ============================================================
# VERIFIED STAGE 03B CROSSWALK
# ============================================================

CROSSWALK_MANIFEST = (
    V / "03B_dataset_crosswalk_manifest.json"
)

check(
    "Stage 03B manifest checksum",
    sha256(CROSSWALK_MANIFEST)
    == "2b11d3b6a490e7418830e46457e59119a3268a993a04325d8a3a00e8981db5a7"
)

crosswalk_manifest = json.loads(
    CROSSWALK_MANIFEST.read_text()
)

check(
    "Stage 03B completed",
    crosswalk_manifest["status"]
    == "VERIFIED_CROSSWALK_COMPLETED"
)

check(
    "Stage 03B validation passed",
    crosswalk_manifest["failed_validation_checks"] == 0
)

check(
    "Original dataset source checksums",
    crosswalk_manifest["source_sha256"]
    == original_hashes
)

check(
    "Ambiguous identities excluded",
    crosswalk_manifest["ambiguous_matches_accepted"]
    is False
)

check(
    "Row position not used for matching",
    crosswalk_manifest[
        "row_position_used_as_matching_key"
    ] is False
)

for item in crosswalk_manifest["exported_artifacts"]:

    artifact = ROOT / item["path"]

    check(
        f"Verified crosswalk artifact: {artifact.name}",
        artifact.is_file()
        and sha256(artifact) == item["sha256"]
    )

crosswalk = pd.read_csv(

    T / "03B_verified_requirement_crosswalk.csv",

    dtype=str,

    keep_default_na=False
)

check(
    "Crosswalk record count",
    len(crosswalk)
    == crosswalk_manifest["verified_matches"]
)

check(
    "Verified identity flags",
    crosswalk["verified_identity"]
    .str.lower().eq("true").all()
)

check(
    "Exact content matching method",
    crosswalk["matching_method"]
    .eq("EXACT_UNIQUE_CONTENT_KEY").all()
)

check(
    "Unique preprocessing crosswalk IDs",
    crosswalk["preprocessing_requirement_id"].is_unique
)

check(
    "Unique processing crosswalk IDs",
    crosswalk["processing_requirement_id"].is_unique
)

check(
    "Preprocessing crosswalk IDs available",
    set(crosswalk["preprocessing_requirement_id"])
    <= set(pre["Requirement ID"])
)

check(
    "Processing crosswalk IDs available",
    set(crosswalk["processing_requirement_id"])
    <= set(post["Requirement ID"])
)

aligned = crosswalk.merge(

    pre.rename(columns={
        "Requirement ID":
            "preprocessing_requirement_id"
    }),

    on="preprocessing_requirement_id",

    validate="one_to_one"

).merge(

    post.rename(columns={
        "Requirement ID":
            "processing_requirement_id"
    }),

    on="processing_requirement_id",

    suffixes=("_pre", "_post"),

    validate="one_to_one"
)

check(
    "Complete verified population",
    len(aligned) == len(crosswalk)
)

for column in [
    "Project ID",
    "Datasets",
    "Class",
    "Requirement Text (Original Requirement)"
]:

    check(
        f"Exact content agreement: {column}",
        aligned[f"{column}_pre"]
        .eq(aligned[f"{column}_post"])
        .all()
    )

print("Verified crosswalk integration: PASS")

print("Paired records:", len(aligned))

print(
    "Preprocessing unresolved:",
    len(pre) - len(aligned)
)

print(
    "Processing unresolved:",
    len(post) - len(aligned)
)

print("Mismatch checks scope: VERIFIED CROSSWALK")

project_mismatches = int(
    aligned["Project ID_pre"]
    .ne(aligned["Project ID_post"])
    .sum()
)

source_mismatches = int(
    aligned["Datasets_pre"]
    .ne(aligned["Datasets_post"])
    .sum()
)

class_mismatches = int(
    aligned["Class_pre"]
    .ne(aligned["Class_post"])
    .sum()
)

print("Preprocessing records:", len(pre))

print("Processing records   :", len(post))

print("Unique projects      :", pre["Project ID"].nunique())

print("Project mismatches   :", project_mismatches)

print("Source mismatches    :", source_mismatches)

print("Class mismatches     :", class_mismatches)


# ============================================================
# 5. CLASSIFICATION AND DEFECT DISTRIBUTIONS
# ============================================================

print("Classification distribution: FULL PREPROCESSING VERSION")
print("Defect distribution: FULL PROCESSING VERSION")

classification = distribution(
    pre["Class"],
    "classification_label"
)

defects = distribution(
    post["Problem Type"],
    "problem_type"
)

source_dist = distribution(
    pre["Datasets"],
    "dataset_source"
)

print("\nCLASSIFICATION LABEL DISTRIBUTION")

print(
    classification.head(30).to_string(
        index=False
    )
)

print("\nPROBLEM TYPE DISTRIBUTION")

print(
    defects.head(20).to_string(
        index=False
    )
)

print("\nDATASET SOURCE DISTRIBUTION")

print(
    source_dist.to_string(
        index=False
    )
)

annotation_availability = {}

for column in [
    "Problem Type",
    "Problem Description",
    "Improvement Suggestion",
    "Improved Requirement"
]:

    populated = int(
        post[column]
        .astype(str)
        .str.strip()
        .ne("")
        .sum()
    )

    annotation_availability[column] = populated

    print(
        f"{column:25s}: "
        f"{populated}/{len(post)} populated"
    )

print(
    "\nDistinct problem-type values:",
    post["Problem Type"].str.strip().nunique()
)


# ============================================================
# 6. CANDIDATE COMPATIBILITY REGISTER
# ============================================================

compatibility = pd.DataFrame([

    {
        "dataset": "PROMISE_PLUS_PLUS",
        "role": "ORIGINAL_BENCHMARK",
        "classification_labels": "AVAILABLE",
        "hierarchical_taxonomy": "AVAILABLE",
        "defect_annotations": "AVAILABLE",
        "semantic_mapping": "ORIGINAL_PROTOCOL",
        "external_independence": "NOT_APPLICABLE",
        "suitability": "ORIGINAL_BENCHMARK"
    },

    {
        "dataset": "PROMISE_PLUS",
        "role": "EXTERNAL_CANDIDATE",
        "classification_labels": "AVAILABLE",
        "hierarchical_taxonomy": "NOT_EXPLICIT",
        "defect_annotations": "LIMITED_AUDIT_FILE",
        "semantic_mapping": "REQUIRES_VERIFICATION",
        "external_independence": "UNVERIFIED",
        "suitability": "PENDING_OVERLAP_AUDIT"
    },

    {
        "dataset": "UNIFIED_MULTI_SOURCE",
        "role": "EXTERNAL_CANDIDATE",
        "classification_labels": "AVAILABLE",
        "hierarchical_taxonomy": "REQUIRES_MAPPING",
        "defect_annotations": "PROBLEM_TYPE_AVAILABLE",
        "semantic_mapping": "REQUIRES_VERIFICATION",
        "external_independence": "UNVERIFIED",
        "suitability": "PENDING_OVERLAP_AND_ANNOTATION_AUDIT"
    },

    {
        "dataset": "HIERARCHICAL_REQUIREMENTS",
        "role": "POTENTIAL_EXTERNAL_CANDIDATE",
        "classification_labels": "NOT_REINSPECTED",
        "hierarchical_taxonomy": "NOT_REINSPECTED",
        "defect_annotations": "UNKNOWN",
        "semantic_mapping": "UNVERIFIED",
        "external_independence": "UNVERIFIED",
        "suitability": "SOURCE_RECOVERY_REQUIRED"
    }

])


# ============================================================
# 7. VALIDATION AND EXPORT
# ============================================================

check(
    "Classification distribution totals",
    classification["records"].sum() == len(pre)
)

check(
    "Problem type distribution totals",
    defects["records"].sum() == len(post)
)

check(
    "Source distribution totals",
    source_dist["records"].sum() == len(pre)
)

check(
    "Preprocessing source unchanged",
    sha256(pre_path)
    == original_hashes["preprocessing"]
)

check(
    "Processing source unchanged",
    sha256(post_path)
    == original_hashes["processing"]
)

classification.to_csv(
    EXPORTS["classification"],
    index=False
)

defects.to_csv(
    EXPORTS["defects"],
    index=False
)

source_dist.to_csv(
    EXPORTS["sources"],
    index=False
)

compatibility.to_csv(
    EXPORTS["compatibility"],
    index=False
)

report = [

    "DSHC | DATASET ANNOTATION SUITABILITY",

    "",

    f"Unified dataset records: {len(pre)}",

    f"Verified paired records: {len(aligned)}",

    f"Preprocessing unresolved: {len(pre) - len(aligned)}",

    f"Processing unresolved: {len(post) - len(aligned)}",

    "Classification distribution: FULL PREPROCESSING VERSION",

    "Problem type distribution: FULL PROCESSING VERSION",

    "Mismatch checks: VERIFIED CROSSWALK POPULATION",

    f"Class mismatches: {class_mismatches}",

    f"Project mismatches: {project_mismatches}",

    f"Source mismatches: {source_mismatches}",

    "",

    classification.to_string(index=False),

    "",

    defects.to_string(index=False),

    "",

    source_dist.to_string(index=False),

    "",

    compatibility.to_string(index=False)

]

EXPORTS["report"].write_text(
    "\n".join(report) + "\n"
)

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "stage": "03",

    "status": "ANNOTATION_SUITABILITY_AUDIT_COMPLETED",

    "previous_manifest_sha256": sha256(PREVIOUS),

    "unified_records": len(pre),

    "verified_paired_records": len(aligned),

    "preprocessing_unresolved_records":
        len(pre) - len(aligned),

    "processing_unresolved_records":
        len(post) - len(aligned),

    "crosswalk_manifest_sha256":
        sha256(CROSSWALK_MANIFEST),

    "classification_distribution_scope":
        "FULL_PREPROCESSING_VERSION",

    "defect_distribution_scope":
        "FULL_PROCESSING_VERSION",

    "mismatch_check_scope":
        "VERIFIED_CROSSWALK_POPULATION",

    "project_mismatches": project_mismatches,

    "classification_mismatches": class_mismatches,

    "source_mismatches": source_mismatches,

    "annotation_availability": annotation_availability,

    "unified_source_hashes": original_hashes,

    "original_taxonomy_sha256": taxonomy_hash,

    "promise_plus_declared_labels": promise_labels,

    "dataset_level_annotation_audit_performed": True,

    "model_training_performed": False,

    "heldout_model_evaluation_performed": False,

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
print("03 | FINAL ANNOTATION SUITABILITY SUMMARY")
print("=" * 72)

print("Unified dataset records   :", len(pre))

print("Classification label types:", len(classification))

print("Problem type categories   :", len(defects))

print("Dataset sources           :", len(source_dist))

print("Classification mismatches :", class_mismatches)

print("Validation checks         :", len(CHECKS))

print("Failed validation checks  :", manifest[
    "failed_validation_checks"
])

print("\nRESEARCH STATUS")

print("Annotation suitability audit : COMPLETED")
print("Defect annotation equivalence: UNVERIFIED")
print("Taxonomy harmonization       : PENDING")
print("Cross-dataset overlap        : PENDING")
print("External dataset approval    : PENDING")
print("Model training               : NO")
print("Held-out model evaluation    : NO")

print("\nManifest checksum:")

print(
    sha256(EXPORTS["manifest"])
)

print("=" * 72)
print("03 | DATASET ANNOTATION SUITABILITY COMPLETED")
print("=" * 72)
