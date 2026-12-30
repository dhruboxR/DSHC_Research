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
    V / "06_external_dataset_suitability_manifest.json"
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

    return json.loads(
        path.read_text()
    )


def save_csv(path, frame):

    check(

        f"Output does not already exist: {path.name}",

        not path.exists()
    )

    frame.to_csv(
        path,
        index=False
    )

    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("06 | FINAL EXTERNAL DATASET SUITABILITY")
print("=" * 72)

check(

    "Stage not previously completed",

    not MANIFEST.exists()
)


# ============================================================
# 1. VERIFY INHERITED RESEARCH PROVENANCE
# ============================================================

stage05a = verify_manifest(

    "05A",

    "8372129ec853673342d3c361ba9a29f7de"
    "4c9094657f72881b832121472f3b0d"
)

verify_manifest(

    "04D",

    "3f151ffab2c8c0cda6df211568625a92c"
    "87d163bef20f77ad5049882f3138d7e"
)

verify_manifest(

    "04C",

    "25d699b2e6bc14ce0a6ef5fc3780138"
    "8a0fa2a1ec92004753ca0b74beb9edad9"
)

for name, digest in stage05a[
    "source_artifacts"
].items():

    path = Path(name)

    if not path.is_absolute():

        path = ROOT / path

    check(

        f"Inherited source verified: {path.name}",

        path.is_file()

        and sha256(path) == digest
    )

    register(path)

for artifact in stage05a[
    "exported_artifacts"
]:

    path = ROOT / artifact["path"]

    check(

        f"Stage 05A artifact verified: {path.name}",

        path.is_file()

        and sha256(path) == artifact["sha256"]
    )

    register(path)

print("Inherited dataset investigation: VERIFIED")


# ============================================================
# 2. VERIFY ORIGINAL DATASET ARCHIVE
# ============================================================

expected_archive = (

    "1ce075a3f58d61a692197106e960f58d8"
    "60e2091528327678721d3208b64061b"
)

archives = [

    path

    for path in EXTERNAL.rglob(
        "Original Datasets.zip"
    )

    if sha256(path) == expected_archive
]

check(

    "Checksum-verified original archive available",

    len(archives) >= 1
)

register(archives[0])

print("Original source archive: VERIFIED")


# ============================================================
# 3. REPRODUCE CANDIDATE POPULATIONS
# ============================================================

profiles = pd.read_csv(

    T / "05A_external_source_suitability.csv"
)

check(

    "Five external source populations",

    set(profiles["dataset_source"])

    == {"D1", "D2", "D3", "D4", "D5"}
)

check(

    "Original population reproduced",

    profiles["original_records"].sum()
    == 8854
)

check(

    "Text-screened population reproduced",

    profiles["text_screen_passed"].sum()
    == 7483
)

check(

    "Candidate population reproduced",

    profiles["candidate_records"].sum()
    == 7461
)

profiles = profiles.set_index(
    "dataset_source"
)

expected_candidates = {

    "D1": 2,

    "D2": 4633,

    "D3": 1291,

    "D4": 1520,

    "D5": 15
}

for source, expected in expected_candidates.items():

    check(

        f"{source} candidate population reproduced",

        int(
            profiles.loc[
                source,
                "candidate_records"
            ]
        ) == expected
    )

d2_binary = int(

    profiles.loc[
        "D2",
        "explicit_FR_records"
    ]

    + profiles.loc[
        "D2",
        "explicit_NFR_records"
    ]
)

check(

    "D2 explicit binary population",

    d2_binary == 4620
)

check(

    "D3 project diversity reproduced",

    int(
        profiles.loc[
            "D3",
            "candidate_projects"
        ]
    ) == 104
)

print("Candidate population reconciliation: PASS")


# ============================================================
# 4. FINAL DATASET SUITABILITY REGISTER
# ============================================================

decisions = pd.DataFrame([

    {
        "dataset": "PROMISE_PLUS_PLUS",
        "reference_records": 3650,
        "candidate_records": 1726,
        "research_role": "MAIN_DSHC_BENCHMARK",
        "decision": "RETAIN_EXISTING_POPULATION",
        "full_dshc_external_validation": False,
        "reason":
            "Original hierarchical taxonomy and defect annotations"
    },

    {
        "dataset": "PROMISE_PLUS",
        "reference_records": 3677,
        "candidate_records": None,
        "research_role": "HISTORICAL_COMPARISON",
        "decision": "EXCLUDE_AS_INDEPENDENT_VALIDATION",
        "full_dshc_external_validation": False,
        "reason":
            "Extensive normalized overlap with PROMISE++"
    },

    {
        "dataset": "UNIFIED_D1",
        "reference_records": 979,
        "candidate_records": 2,
        "research_role": "NONE",
        "decision": "EXCLUDE",
        "full_dshc_external_validation": False,
        "reason":
            "Extensive PROMISE overlap and insufficient candidates"
    },

    {
        "dataset": "UNIFIED_D2",
        "reference_records": 4993,
        "candidate_records": 4633,
        "research_role": "BINARY_CLASSIFICATION_CANDIDATE",
        "decision": "CONDITIONAL_CANDIDATE",
        "full_dshc_external_validation": False,
        "reason":
            "4620 explicit FR/NFR records but incompatible "
            "hierarchical taxonomy and limited project diversity"
    },

    {
        "dataset": "UNIFIED_D3",
        "reference_records": 1292,
        "candidate_records": 1291,
        "research_role": "SEPARATE_MULTICLASS_CANDIDATE",
        "decision": "CONDITIONAL_CANDIDATE",
        "full_dshc_external_validation": False,
        "reason":
            "104 projects but unresolved source origin "
            "and distinct 11-class taxonomy"
    },

    {
        "dataset": "UNIFIED_D4",
        "reference_records": 1520,
        "candidate_records": 1520,
        "research_role": "SYNTHETIC_ROBUSTNESS_CANDIDATE",
        "decision": "CONDITIONAL_CANDIDATE",
        "full_dshc_external_validation": False,
        "reason":
            "AI-generated requirement provenance and "
            "binary classification taxonomy"
    },

    {
        "dataset": "UNIFIED_D5",
        "reference_records": 70,
        "candidate_records": 15,
        "research_role": "NONE",
        "decision": "EXCLUDE",
        "full_dshc_external_validation": False,
        "reason":
            "Extensive overlap and single-project candidates"
    }

])

print("\nFINAL DATASET SUITABILITY REGISTER")

print(

    decisions[
        [
            "dataset",
            "candidate_records",
            "decision",
            "research_role"
        ]
    ].to_string(index=False)
)


# ============================================================
# 5. FULL EXTERNAL VALIDATION REQUIREMENTS
# ============================================================

gates = pd.DataFrame([

    (
        "G01",
        "Verified original dataset provenance",
        "NOT_MET"
    ),

    (
        "G02",
        "Independent project population",
        "NOT_ESTABLISHED"
    ),

    (
        "G03",
        "Exact and near-duplicate leakage control",
        "PARTIAL"
    ),

    (
        "G04",
        "Compatible parent classification taxonomy",
        "NOT_ESTABLISHED"
    ),

    (
        "G05",
        "Compatible child multi-label taxonomy",
        "NOT_ESTABLISHED"
    ),

    (
        "G06",
        "Equivalent non-conformance annotations",
        "NOT_ESTABLISHED"
    ),

    (
        "G07",
        "Equivalent non-singularity annotations",
        "NOT_ESTABLISHED"
    ),

    (
        "G08",
        "Equivalent ambiguity annotations",
        "NOT_ESTABLISHED"
    ),

    (
        "G09",
        "Annotation reliability evidence",
        "NOT_ESTABLISHED"
    ),

    (
        "G10",
        "Untouched external evaluation outcomes",
        "NOT_ESTABLISHED"
    ),

    (
        "G11",
        "Adequate population and label support",
        "NOT_ESTABLISHED"
    )

], columns=[

    "gate_id",

    "requirement",

    "current_status"
])

print("\nFULL DSHC EXTERNAL VALIDATION GATES")

print(
    gates.to_string(index=False)
)


# ============================================================
# 6. SCIENTIFIC DECISION CHECKS
# ============================================================

check(

    "No unjustified full external validation approval",

    not decisions[
        "full_dshc_external_validation"
    ].any()
)

check(

    "Original PROMISE++ benchmark retained",

    decisions.loc[

        decisions["dataset"].eq(
            "PROMISE_PLUS_PLUS"
        ),

        "decision"

    ].iloc[0] == "RETAIN_EXISTING_POPULATION"
)

check(

    "No automatic defect annotation equivalence",

    not stage05a[
        "defect_equivalence_established"
    ]
)

check(

    "No automatic taxonomy harmonization",

    not stage05a[
        "taxonomy_harmonization_performed"
    ]
)

check(

    "No approved external dataset",

    not stage05a[
        "external_dataset_approved"
    ]
)


# ============================================================
# 7. EXPORT FINAL DECISION ARTIFACTS
# ============================================================

save_csv(

    T / "06_final_external_dataset_suitability.csv",

    decisions
)

save_csv(

    T / "06_external_validation_gates.csv",

    gates
)

save_csv(

    T / "06_validation_checks.csv",

    pd.DataFrame(CHECKS)
)

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "script": "06_external_dataset_suitability",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "original_external_records": 8854,

    "text_screened_records": 7483,

    "analytical_candidate_records": 7461,

    "main_benchmark": "PROMISE_PLUS_PLUS",

    "primary_population_records": 1726,

    "supplementary_binary_candidates": 4620,

    "separate_multiclass_candidates": 1291,

    "synthetic_robustness_candidates": 1520,

    "direct_external_dshc_dataset_available": False,

    "independent_external_validation_approved": False,

    "additional_annotation_required": True,

    "automatic_taxonomy_mapping_performed": False,

    "predictive_model_training_performed": False,

    "original_artifacts_modified": False,

    "dataset_investigation_completed": True,

    "advanced_experimental_protocol": "PENDING",

    "validation_checks": len(CHECKS),

    "failed_validation_checks": 0,

    "source_artifacts": SOURCES,

    "exported_artifacts": [

        {

            "path": str(
                path.relative_to(ROOT)
            ),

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
# 8. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("06 | FINAL EXTERNAL DATASET SUITABILITY SUMMARY")
print("=" * 72)

print("Original external records    : 8854")
print("Text-screened records        : 7483")
print("Analytical candidate records : 7461")
print("Binary candidates            :", d2_binary)
print("Separate multiclass candidates: 1291")
print("Synthetic candidates         : 1520")
print("Direct external DSHC datasets: 0")
print("Validation checks            :", len(CHECKS))
print("Failed validation checks     : 0")

print("\nRESEARCH STATUS")

print("Dataset investigation         : COMPLETED")
print("Original PROMISE++ benchmark  : PRESERVED")
print("Supplementary dataset roles   : DOCUMENTED")
print("Full external validation      : NOT APPROVED")
print("New independent annotations   : REQUIRED")
print("Advanced experimental protocol: PENDING")
print("Model training                : NO")
print("Original artifacts modified   : NO")

print("\nManifest checksum:")

print(sha256(MANIFEST))

print("=" * 72)
print("06 | EXTERNAL DATASET SUITABILITY COMPLETED")
print("=" * 72)
