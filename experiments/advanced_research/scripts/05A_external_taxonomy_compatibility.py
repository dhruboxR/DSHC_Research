from pathlib import Path
from datetime import datetime, timezone

import hashlib
import json
import pandas as pd


ROOT = Path.cwd()

ADV = ROOT / "experiments/advanced_research"

T = ADV / "outputs/tables"
V = ADV / "outputs/validated"

EXTERNAL = Path.home() / "THESIS_DATASET_2"

MANIFEST = (
    V / "05A_external_taxonomy_compatibility_manifest.json"
)

CHECKS = []
SOURCES = {}
SAVED = []


def check(name, condition):

    CHECKS.append({
        "check": name,
        "passed": bool(condition)
    })

    if not condition:
        raise RuntimeError(name)


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def register(path):

    path = path.resolve()

    check(
        f"Source exists: {path.name}",
        path.is_file()
    )

    SOURCES[str(path)] = sha256(path)

    return path


def verify_manifest(prefix, expected):

    matches = sorted(
        V.glob(f"{prefix}*manifest.json")
    )

    check(
        f"Unique manifest: {prefix}",
        len(matches) == 1
    )

    path = register(matches[0])

    check(
        f"Manifest checksum: {prefix}",
        sha256(path) == expected
    )

    return json.loads(path.read_text())


def recover_inventory(document):

    inventory = {}

    def walk(value):

        if isinstance(value, dict):

            if (
                isinstance(value.get("path"), str)
                and isinstance(value.get("sha256"), str)
            ):

                inventory[value["path"]] = (
                    value["sha256"]
                )

            for key, item in value.items():

                if (
                    isinstance(item, str)
                    and len(item) == 64
                    and key.startswith(
                        ("experiments/", "dataset/")
                    )
                ):

                    inventory[key] = item

                elif isinstance(item, (dict, list)):

                    walk(item)

        elif isinstance(value, list):

            for item in value:
                walk(item)

    walk(document)

    return inventory


def verified_artifact(path, document):

    inventory = recover_inventory(document)

    expected = {
        digest

        for name, digest in inventory.items()

        if Path(name).name == path.name
    }

    check(
        f"Unique registered checksum: {path.name}",
        len(expected) == 1
    )

    check(
        f"Verified artifact: {path.name}",
        path.is_file()
        and sha256(path) == next(iter(expected))
    )

    return register(path)


def locate_source(filename, expected):

    candidates = sorted(
        EXTERNAL.rglob(filename)
    )

    verified = [

        path

        for path in candidates

        if sha256(path) == expected
    ]

    check(
        f"Checksum-verified dataset: {filename}",
        len(verified) >= 1
    )

    return register(verified[0])


def read_csv(path):

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )


def as_boolean(values):

    normalized = (
        values.astype(str)
        .str.strip()
        .str.lower()
    )

    check(
        "Valid boolean representation",
        set(normalized) <= {
            "true", "false", "1", "0"
        }
    )

    return normalized.isin(["true", "1"])


def save_csv(path, frame):

    check(
        f"Output does not already exist: {path.name}",
        not path.exists()
    )

    frame.to_csv(path, index=False)

    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("05A | EXTERNAL TAXONOMY COMPATIBILITY")
print("=" * 72)

check(
    "Stage not previously completed",
    not MANIFEST.exists()
)


# ============================================================
# 1. INHERITED ARTIFACT PROVENANCE
# ============================================================

stage03 = verify_manifest(

    "03_",

    "179ec50911ec7cc3ed4b257077d8b69d"
    "4517b658269c157ce36dd9d52d7f6fc1"
)

stage04c = verify_manifest(

    "04C",

    "25d699b2e6bc14ce0a6ef5fc3780138"
    "8a0fa2a1ec92004753ca0b74beb9edad9"
)

stage04d = verify_manifest(

    "04D",

    "3f151ffab2c8c0cda6df211568625a92c"
    "87d163bef20f77ad5049882f3138d7e"
)

print("Inherited research provenance: PASS")


# ============================================================
# 2. LOAD ORIGINAL DATASET VERSIONS
# ============================================================

hashes = stage03["unified_source_hashes"]

pre_path = locate_source(

    "Software Requirement Dataset (SR vs NSR) "
    "- After the Preprocessing.csv",

    hashes["preprocessing"]
)

post_path = locate_source(

    "Software Requirement Dataset (SR vs NSR) "
    "- After the Processing.csv",

    hashes["processing"]
)

pre = read_csv(pre_path)

post = read_csv(post_path)

check(
    "Original preprocessing population",
    len(pre) == 8854
)

check(
    "Original processing population",
    len(post) == 8854
)

check(
    "Unique preprocessing IDs",
    pre["Requirement ID"].is_unique
)

check(
    "Unique processing IDs",
    post["Requirement ID"].is_unique
)

print("Original external dataset versions: VERIFIED")


# ============================================================
# 3. LOAD VERIFIED TEXT SCREENING
# ============================================================

screen = read_csv(

    verified_artifact(

        T / "04C_near_duplicate_profiles.csv",

        stage04c
    )
)

check(
    "Text screening population",
    len(screen) == 8854
)

check(
    "Unique screening IDs",
    screen["requirement_id"].is_unique
)

check(
    "Screening requirement identity alignment",
    set(screen["requirement_id"])
    == set(pre["Requirement ID"])
)

screen["passes_text_screen"] = as_boolean(
    screen["passes_text_screen"]
)

screen["exact_overlap_either_reference"] = as_boolean(
    screen["exact_overlap_either_reference"]
)

screen["near_duplicate_candidate"] = as_boolean(
    screen["near_duplicate_candidate"]
)

check(
    "Original passing population reproduced",
    int(screen["passes_text_screen"].sum())
    == 7483
)

check(
    "Original exact overlap reproduced",
    int(
        screen["exact_overlap_either_reference"].sum()
    ) == 1184
)

check(
    "Original near-duplicate count reproduced",
    int(
        screen["near_duplicate_candidate"].sum()
    ) == 187
)

print("Cross-dataset text screening: REPRODUCED")


# ============================================================
# 4. RECONSTRUCT UNAMBIGUOUS CONTENT PAIRS
# ============================================================

KEYS = [

    "Datasets",

    "Project ID",

    "Requirement Text (Original Requirement)",

    "Class"
]

for frame in [pre, post]:

    check(
        "Identity fields available",
        set(KEYS) <= set(frame.columns)
    )


def unique_content_population(frame):

    available = frame.loc[

        frame["Datasets"].str.strip().ne("")

        & frame["Project ID"].str.strip().ne("")

        & frame[
            "Requirement Text (Original Requirement)"
        ].str.strip().ne("")

    ].copy()

    return available.loc[

        ~available.duplicated(

            subset=KEYS,

            keep=False
        )

    ].copy()


left = unique_content_population(pre)

right = unique_content_population(post)

pairs = left[
    ["Requirement ID", *KEYS]
].merge(

    right[
        [
            "Requirement ID",
            *KEYS,
            "Problem Type"
        ]
    ],

    on=KEYS,

    how="inner",

    suffixes=("_pre", "_post"),

    validate="one_to_one"
)

check(
    "Unambiguous content-pair count reproduced",
    len(pairs) == 8843
)

print("Content-based annotation pairs:", len(pairs))


# ============================================================
# 5. ALIGN SCREENING AND ANNOTATION AVAILABILITY
# ============================================================

population = pre.merge(

    screen[
        [
            "requirement_id",
            "passes_text_screen",
            "dataset_source"
        ]
    ],

    left_on="Requirement ID",

    right_on="requirement_id",

    how="left",

    validate="one_to_one"
)

check(
    "Source identity alignment",
    population["Datasets"].eq(
        population["dataset_source"]
    ).all()
)

population = population.merge(

    pairs[
        [
            "Requirement ID_pre",
            "Requirement ID_post",
            "Problem Type"
        ]
    ],

    left_on="Requirement ID",

    right_on="Requirement ID_pre",

    how="left",

    validate="one_to_one"
)

population["verified_annotation_pair"] = (
    population["Requirement ID_post"].notna()
)

population["classification_available"] = (
    population["Class"].str.strip().ne("")
)

population["problem_annotation_available"] = (

    population["verified_annotation_pair"]

    & population["Problem Type"]
        .fillna("")
        .str.strip()
        .ne("")
)

population["project_available"] = (
    population["Project ID"].str.strip().ne("")
)


# ============================================================
# 6. ANALYTICAL CANDIDATE POPULATION
# ============================================================

population["candidate_available"] = (

    population["passes_text_screen"]

    & population["verified_annotation_pair"]

    & population["classification_available"]

    & population["problem_annotation_available"]

    & population["project_available"]
)

candidates = population.loc[
    population["candidate_available"]
].copy()

check(
    "No screened overlap in candidate population",
    candidates["passes_text_screen"].all()
)

check(
    "All candidate records have annotation pairs",
    candidates["verified_annotation_pair"].all()
)


# ============================================================
# 7. SOURCE-SPECIFIC SUITABILITY PROFILES
# ============================================================

source_records = []

for source, subset in population.groupby("Datasets"):

    selected = candidates.loc[
        candidates["Datasets"].eq(source)
    ]

    source_records.append({

        "dataset_source": source,

        "original_records": len(subset),

        "text_screen_passed": int(
            subset["passes_text_screen"].sum()
        ),

        "verified_annotation_pairs": int(
            subset["verified_annotation_pair"].sum()
        ),

        "candidate_records": len(selected),

        "candidate_projects": (
            selected["Project ID"].nunique()
        ),

        "candidate_class_labels": (
            selected["Class"].nunique()
        ),

        "candidate_problem_types": (
            selected["Problem Type"].nunique()
        ),

        "explicit_FR_records": int(
            selected["Class"].eq("FR").sum()
        ),

        "explicit_NFR_records": int(
            selected["Class"].eq("NFR").sum()
        ),

        "hierarchical_taxonomy_equivalence":
            "NOT_ESTABLISHED",

        "defect_annotation_equivalence":
            "NOT_ESTABLISHED",

        "external_independence":
            "UNVERIFIED",

        "external_dataset_approved": False
    })

source_profile = pd.DataFrame(source_records)

print("\nSOURCE-SPECIFIC CANDIDATE PROFILES")

print(
    source_profile[
        [
            "dataset_source",
            "original_records",
            "text_screen_passed",
            "candidate_records",
            "candidate_projects",
            "candidate_class_labels",
            "candidate_problem_types",
            "explicit_FR_records",
            "explicit_NFR_records"
        ]
    ].to_string(index=False)
)


# ============================================================
# 8. CLASSIFICATION LABEL DISTRIBUTIONS
# ============================================================

classification = (

    candidates.groupby(
        ["Datasets", "Class"]
    )

    .size()

    .reset_index(name="records")
)

classification["percentage"] = (

    classification["records"]

    / classification.groupby("Datasets")[
        "records"
    ].transform("sum")

    * 100
)

print("\nCANDIDATE CLASSIFICATION DISTRIBUTION")

print(
    classification.sort_values(
        ["Datasets", "records"],
        ascending=[True, False]
    ).to_string(index=False)
)


# ============================================================
# 9. EXTERNAL PROBLEM ANNOTATIONS
# ============================================================

problems = (

    candidates.groupby(
        ["Datasets", "Problem Type"]
    )

    .size()

    .reset_index(name="records")
)

problems["percentage"] = (

    problems["records"]

    / problems.groupby("Datasets")[
        "records"
    ].transform("sum")

    * 100
)

print("\nTOP PROBLEM ANNOTATIONS BY SOURCE")

print(

    problems.sort_values(

        ["Datasets", "records"],

        ascending=[True, False]

    ).groupby(
        "Datasets"
    ).head(5).to_string(index=False)
)


# ============================================================
# 10. PRELIMINARY RESEARCH ROLE REGISTER
# ============================================================

roles = pd.DataFrame([

    {
        "dataset_source": "D1",
        "candidate_role":
            "EXCLUDE_FROM_PRIMARY_EXTERNAL_VALIDATION",
        "reason":
            "Extensive historical PROMISE overlap"
    },

    {
        "dataset_source": "D2",
        "candidate_role":
            "BINARY_CLASSIFICATION_CANDIDATE",
        "reason":
            "Predominantly explicit FR/NFR labels"
    },

    {
        "dataset_source": "D3",
        "candidate_role":
            "SEPARATE_CLASSIFICATION_CANDIDATE",
        "reason":
            "Distinct taxonomy and unresolved source origin"
    },

    {
        "dataset_source": "D4",
        "candidate_role":
            "SYNTHETIC_ROBUSTNESS_CANDIDATE",
        "reason":
            "Historical AI-generated requirement evidence"
    },

    {
        "dataset_source": "D5",
        "candidate_role":
            "EXCLUDE_FROM_PRIMARY_EXTERNAL_VALIDATION",
        "reason":
            "Extensive historical PROMISE overlap"
    }

])

roles["approved"] = False

print("\nPRELIMINARY RESEARCH ROLES")

print(
    roles[
        [
            "dataset_source",
            "candidate_role"
        ]
    ].to_string(index=False)
)


# ============================================================
# 11. EXPORT ARTIFACTS
# ============================================================

save_csv(

    T / "05A_external_source_suitability.csv",

    source_profile
)

save_csv(

    T / "05A_candidate_classification_distribution.csv",

    classification
)

save_csv(

    T / "05A_candidate_problem_distribution.csv",

    problems
)

save_csv(

    T / "05A_preliminary_dataset_roles.csv",

    roles
)

save_csv(

    T / "05A_validation_checks.csv",

    pd.DataFrame(CHECKS)
)

check(
    "No failed validation checks",
    all(record["passed"] for record in CHECKS)
)

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "script": "05A_external_taxonomy_compatibility",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "original_external_records": len(pre),

    "verified_content_pairs": len(pairs),

    "text_screen_passed": int(
        population["passes_text_screen"].sum()
    ),

    "candidate_records": len(candidates),

    "candidate_sources": (
        candidates["Datasets"].nunique()
    ),

    "taxonomy_harmonization_performed": False,

    "defect_equivalence_established": False,

    "external_independence_established": False,

    "external_dataset_approved": False,

    "model_training_performed": False,

    "original_artifacts_modified": False,

    "validation_checks": len(CHECKS),

    "failed_validation_checks": 0,

    "source_artifacts": SOURCES,

    "exported_artifacts": [

        {
            "path": str(path.relative_to(ROOT)),

            "sha256": sha256(path)
        }

        for path in SAVED
    ]
}


MANIFEST.write_text(

    json.dumps(
        manifest,
        indent=2
    ) + "\n"
)


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("05A | FINAL TAXONOMY COMPATIBILITY SUMMARY")
print("=" * 72)

print("Original external records    :", len(pre))
print("Verified content pairs       :", len(pairs))
print("Text-screened records        :", 7483)
print("Analytical candidate records :", len(candidates))
print("Candidate source populations :", candidates["Datasets"].nunique())
print("Exported result tables       :", len(SAVED))
print("Validation checks            :", len(CHECKS))
print("Failed validation checks     : 0")

print("\nRESEARCH STATUS")

print("Annotation availability audit : COMPLETED")
print("Preliminary dataset roles     : DOCUMENTED")
print("Hierarchical label mapping    : NOT ESTABLISHED")
print("Defect annotation equivalence : NOT ESTABLISHED")
print("External independence         : UNVERIFIED")
print("External dataset approval     : NO")
print("Model training                : NO")
print("Original artifacts modified   : NO")

print("\nManifest checksum:")

print(sha256(MANIFEST))

print("=" * 72)
print("05A | EXTERNAL TAXONOMY COMPATIBILITY COMPLETED")
print("=" * 72)
