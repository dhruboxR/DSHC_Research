import ast
import hashlib
import json

from pathlib import Path

import pandas as pd


ROOT = Path.cwd()

WORK = ROOT / "experiments/independent_evaluation"

TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"
CONFIGS = WORK / "configs"

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

CHECKS = []
SAVED = []
FROZEN_HASHES = {}
VERIFIED = {}


# ============================================================
# UTILITIES
# ============================================================

def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "validation": name,
        "passed": passed
    })

    if not passed:
        raise RuntimeError(name)


def relative(path):
    return str(path.relative_to(ROOT))


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def save_csv(data, path):

    pd.DataFrame(data).to_csv(
        path,
        index=False
    )

    SAVED.append(path)


def save_json(data, path):

    path.write_text(
        json.dumps(data, indent=2) + "\n"
    )

    SAVED.append(path)


def locate_frozen(name):

    matches = list(FREEZE.rglob(name))

    check(
        f"Unique frozen artifact: {name}",
        len(matches) == 1
    )

    path = matches[0]

    check(
        f"Registered frozen artifact: {name}",
        path in FROZEN_HASHES
    )

    return path


# ============================================================
# 1. INHERITED AUTHORIZATION
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
print("01A | FINAL PARTITION RECONCILIATION")
print("=" * 72)

manifest = json.loads(

    (
        VALIDATED /
        "01_independent_inference_architecture_manifest.json"
    ).read_text()

)

check(
    "Architecture validation passed",
    manifest["all_validation_checks_passed"] is True
)

for item in manifest["exported_artifacts"]:

    path = ROOT / item["path"]

    check(
        f"Inherited artifact: {item['path']}",
        path.is_file()
        and sha256(path) == item["sha256"]
    )

    VERIFIED[relative(path)] = item["sha256"]

architecture = json.loads(

    (
        CONFIGS /
        "01_independent_inference_architecture.json"
    ).read_text()

)

for field in [

    "additional_training_authorized",

    "independent_prediction_authorized",

    "reserved_calibration_access_authorized",

    "outer_test_access_authorized",

    "formal_hypothesis_testing_authorized"

]:

    check(
        f"Restricted operation: {field}",
        architecture[field] is False
    )


# ============================================================
# 2. FROZEN RELEASE VERIFICATION
# ============================================================

release_path = (
    FREEZE / "DSHC_v1_release_manifest.json"
)

release_hash = sha256(release_path)

check(
    "Frozen release checksum",
    release_hash ==
    architecture["frozen_release_manifest_sha256"]
)

release = json.loads(
    release_path.read_text()
)

check(
    "Frozen artifact count",
    len(release["artifacts"]) == 422
)

for item in release["artifacts"]:

    path = FREEZE / item["path"]

    check(
        f"Frozen artifact: {item['path']}",
        path.is_file()
        and sha256(path) == item["sha256"]
    )

    FROZEN_HASHES[path] = item["sha256"]


# ============================================================
# 3. RECOVER EXACT PRIMARY POPULATION SOURCE
# ============================================================

loader_path = ROOT / architecture[
    "original_loader_source"
]

check(
    "Original loader preserved",
    sha256(loader_path)
    == architecture["original_loader_sha256"]
)

tree = ast.parse(
    loader_path.read_text()
)

population_files = None

for node in tree.body:

    if isinstance(node, ast.Assign):

        for target in node.targets:

            if (

                isinstance(target, ast.Name)

                and target.id == "POPULATION_FILES"

            ):

                population_files = ast.literal_eval(
                    node.value
                )

check(
    "Registered population mapping recovered",
    isinstance(population_files, dict)
    and "primary" in population_files
)

primary_filename = Path(

    population_files["primary"]

).name

primary_path = locate_frozen(
    primary_filename
)

# Read metadata only. No requirement text or outcome columns.

primary = pd.read_csv(

    primary_path,

    usecols=["requirementID", "projectID"],

    dtype=str

)

check(
    "Primary population size",
    len(primary) == 1726
)

check(
    "Primary IDs unique",
    primary["requirementID"].is_unique
)

check(
    "Primary project count",
    primary["projectID"].nunique() == 82
)

check(
    "Primary metadata complete",
    primary.notna().all().all()
)

primary_ids = set(
    primary["requirementID"]
)


# ============================================================
# 4. LOAD REGISTERED PARTITION METADATA
# ============================================================

outer_path = locate_frozen(
    "05_outer_partition_assignments.csv"
)

group_path = locate_frozen(
    "05_outer_group_assignments.csv"
)

outer = pd.read_csv(

    outer_path,

    usecols=[

        "fold",

        "requirementID",

        "projectID",

        "partition",

        "leakage_group",

        "partition_role"

    ],

    dtype=str

)

groups = pd.read_csv(

    group_path,

    dtype=str

)

outer["fold"] = outer["fold"].astype(int)

groups["fold"] = groups["fold"].astype(int)

check(
    "Full source assignment count",
    len(outer) == 3650 * 3
)

check(
    "Outer folds preserved",
    set(outer["fold"]) == {1, 2, 3}
)

check(
    "Partition types preserved",
    set(outer["partition"])
    == {"train", "calibration", "test"}
)

check(
    "Partition metadata complete",
    outer.notna().all().all()
)

check(
    "Unique requirement assignment per fold",
    not outer.duplicated(
        ["fold", "requirementID"]
    ).any()
)

check(
    "Unique component assignment per fold",
    not groups.duplicated(
        ["fold", "leakage_group"]
    ).any()
)

# Each requirement belongs to exactly one outer test fold.

test_counts = (

    outer.loc[
        outer["partition"].eq("test")
    ]

    .groupby("requirementID")

    .size()

)

check(
    "One outer test occurrence per source requirement",
    len(test_counts) == 3650
    and test_counts.eq(1).all()
)


# ============================================================
# 5. RECONCILE COMPONENT ASSIGNMENTS
# ============================================================

aligned = outer.merge(

    groups.rename(columns={

        "partition": "registered_group_partition"

    }),

    on=["fold", "leakage_group"],

    how="left",

    validate="many_to_one",

    indicator=True

)

check(
    "All requirement components registered",
    aligned["_merge"].eq("both").all()
)

check(
    "Requirement and component partitions agree",
    aligned["partition"].eq(
        aligned["registered_group_partition"]
    ).all()
)


# ============================================================
# 6. RECONSTRUCT PRIMARY PARTITION METADATA
# ============================================================

primary_outer = outer.loc[

    outer["requirementID"].isin(primary_ids)

].copy()

check(
    "Primary outer assignment count",
    len(primary_outer) == 1726 * 3
)

primary_aligned = primary_outer.merge(

    primary.rename(columns={

        "projectID": "registered_projectID"

    }),

    on="requirementID",

    validate="many_to_one"

)

check(
    "Primary project metadata aligned",
    primary_aligned["projectID"].eq(
        primary_aligned["registered_projectID"]
    ).all()
)

check(
    "Primary leakage component count",
    primary_outer["leakage_group"].nunique() == 75
)

EXPECTED_DEVELOPMENT = {

    1: 860,

    2: 934,

    3: 779

}

profiles = []
isolation = []

for population_name, frame in [

    ("full_source", outer),

    ("primary", primary_outer)

]:

    for fold in [1, 2, 3]:

        subset = frame.loc[
            frame["fold"].eq(fold)
        ]

        partitions = {

            name: subset.loc[
                subset["partition"].eq(name)
            ]

            for name in [

                "train",

                "calibration",

                "test"

            ]

        }

        for name, records in partitions.items():

            check(
                f"{population_name}/{fold}/{name}: nonempty",
                len(records) > 0
            )

            profiles.append({

                "population": population_name,

                "outer_fold": fold,

                "partition": name,

                "records": len(records),

                "projects":
                    records["projectID"].nunique(),

                "leakage_components":
                    records["leakage_group"].nunique()

            })

        for first, second in [

            ("train", "calibration"),

            ("train", "test"),

            ("calibration", "test")

        ]:

            for column in [

                "requirementID",

                "projectID",

                "leakage_group"

            ]:

                overlap = (

                    set(partitions[first][column])

                    & set(partitions[second][column])

                )

                check(

                    f"{population_name}/{fold}: "
                    f"{first}/{second}/{column} disjoint",

                    len(overlap) == 0

                )

                isolation.append({

                    "population": population_name,

                    "outer_fold": fold,

                    "first_partition": first,

                    "second_partition": second,

                    "metadata_field": column,

                    "overlap_count": len(overlap),

                    "passed": True

                })

        if population_name == "primary":

            check(

                f"Fold {fold}: development population reproduced",

                len(partitions["train"])

                == EXPECTED_DEVELOPMENT[fold]

            )

profile = pd.DataFrame(profiles)

primary_profile = profile.loc[

    profile["population"].eq("primary")

]

totals = primary_profile.groupby(

    "partition"

)["records"].sum()

check(
    "Primary development slots",
    totals["train"] == 2573
)

check(
    "Primary outer test population",
    totals["test"] == 1726
)

check(
    "Primary calibration slots",
    totals["calibration"] == 879
)


# ============================================================
# 7. RECOVER SCIENTIFIC APPROVAL EVIDENCE
# ============================================================

criteria_path = locate_frozen(
    "10_practical_effect_criteria.json"
)

criteria = json.loads(
    criteria_path.read_text()
)

check(
    "Practical criteria approval field recovered",
    "thresholds_approved" in criteria
)

document_names = [

    "08_evaluation_metrics_and_hierarchical_loss.md",

    "10_experimental_hypotheses_and_decision_gates.md",

    "11C_final_scientific_protocol.md",

    "11_consolidated_experimental_protocol.md"

]

document_evidence = []

for name in document_names:

    path = locate_frozen(name)

    lines = path.read_text().splitlines()

    for index, line in enumerate(lines):

        if any(

            phrase in line.lower()

            for phrase in [

                "practical effect",

                "calibration",

                "ap11",

                "final refit"

            ]

        ):

            start = max(0, index - 2)

            end = min(
                len(lines),
                index + 3
            )

            document_evidence.append({

                "document": relative(path),

                "sha256": sha256(path),

                "line": index + 1,

                "context": "\n".join(
                    lines[start:end]
                )

            })


# ============================================================
# 8. REGISTER FINAL PARTITION CONTRACT
# ============================================================

contract = {

    "research_name": "DSHC",

    "partition_mapping_reconciled": True,

    "partition_metadata_isolation_validated": True,

    "outer_partition_source": relative(outer_path),

    "outer_partition_sha256": sha256(outer_path),

    "group_partition_source": relative(group_path),

    "group_partition_sha256": sha256(group_path),

    "primary_population_source": relative(primary_path),

    "primary_population_sha256": sha256(primary_path),

    "primary_population": 1726,

    "primary_development_slots": 2573,

    "primary_calibration_slots": 879,

    "primary_outer_test_slots": 1726,

    "outer_folds": [1, 2, 3],

    "partition_roles": {

        "train": "DEVELOPMENT",

        "calibration": "RESERVED_CALIBRATION",

        "test": "RESERVED_OUTER_TEST"

    },

    "project_isolation_validated": True,

    "component_isolation_validated": True,

    "practical_effect_thresholds_approved_in_source":
        bool(criteria["thresholds_approved"]),

    "practical_effect_final_approval_reconciled":
        False,

    "calibration_operations_reconciled": False,

    "requirement_text_loaded": False,

    "gold_outcomes_loaded": False,

    "additional_training_authorized": False,

    "independent_prediction_authorized": False,

    "reserved_calibration_access_authorized": False,

    "outer_test_access_authorized": False,

    "formal_hypothesis_testing_authorized": False

}


# ============================================================
# 9. FINAL INTEGRITY VALIDATION
# ============================================================

for path, expected in FROZEN_HASHES.items():

    check(
        f"Frozen artifact preserved: {relative(path)}",
        sha256(path) == expected
    )

for name, expected in VERIFIED.items():

    check(
        f"Inherited artifact preserved: {name}",
        sha256(ROOT / name) == expected
    )

check(
    "Frozen release preserved",
    sha256(release_path) == release_hash
)


# ============================================================
# 10. SAVE RECONCILIATION ARTIFACTS
# ============================================================

save_csv(

    profiles,

    TABLES /
    "01A_partition_population_profiles.csv"

)

save_csv(

    isolation,

    TABLES /
    "01A_partition_isolation_checks.csv"

)

save_csv(

    document_evidence,

    TABLES /
    "01A_scientific_protocol_evidence.csv"

)

save_json(

    contract,

    CONFIGS /
    "01A_final_partition_contract.json"

)

save_csv(

    CHECKS,

    TABLES /
    "01A_partition_validation_checks.csv"

)

save_json({

    "script": "01A_final_partition_reconciliation",

    "all_validation_checks_passed": True,

    "partition_mapping_reconciled": True,

    "partition_metadata_isolation_validated": True,

    "partition_profiles": len(profiles),

    "partition_isolation_checks": len(isolation),

    "primary_development_slots": 2573,

    "primary_calibration_slots": 879,

    "primary_outer_test_slots": 1726,

    "gold_outcomes_loaded": False,

    "requirement_text_loaded": False,

    "model_training_performed": False,

    "formal_hypothesis_testing_performed": False,

    "frozen_artifacts_verified": 422,

    "validation_checks": len(CHECKS),

    "exported_artifacts": [

        {
            "path": relative(path),
            "sha256": sha256(path)
        }

        for path in SAVED

    ]

}, VALIDATED /
   "01A_final_partition_reconciliation_manifest.json")


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("01A | FINAL PARTITION RECONCILIATION SUMMARY")
print("=" * 72)

print("Frozen artifacts verified    : 422")
print("Primary requirements         : 1726")
print("Primary development slots    : 2573")
print("Primary calibration slots    : 879")
print("Primary outer test slots     : 1726")

print(
    f"Partition profiles           : {len(profiles)}"
)

print(
    f"Isolation checks             : {len(isolation)}"
)

print(
    f"Protocol evidence records    : {len(document_evidence)}"
)

print(
    f"Validation checks            : {len(CHECKS)}"
)

print("Failed validation checks     : 0")

print("\nPRIMARY PARTITION PROFILES")

print(

    primary_profile.pivot(

        index="outer_fold",

        columns="partition",

        values="records"

    ).to_string()

)

print("\nREGISTERED CALIBRATION EVIDENCE")

for item in document_evidence:

    if (

        item["document"].endswith(
            "08_evaluation_metrics_and_hierarchical_loss.md"
        )

        and "calibration" in item["context"].lower()

    ):

        print(item["context"])
        print()

print("\nRESEARCH STATUS")

print("Partition mapping             : RECONCILED")
print("Project isolation             : PASS")
print("Leakage-component isolation   : PASS")
print("Primary test population       : VERIFIED")
print("Practical effect approval     : PENDING RECONCILIATION")
print("Calibration operations        : PENDING RECONCILIATION")
print("Requirement text loaded       : NO")
print("Gold outcomes loaded          : NO")
print("Additional model training     : NO")
print("Independent prediction        : BLOCKED")
print("Formal hypothesis testing     : BLOCKED")
print("Frozen artifacts modified     : NO")

print("\n" + "=" * 72)
print("01A | FINAL PARTITION RECONCILIATION COMPLETED")
print("=" * 72)
