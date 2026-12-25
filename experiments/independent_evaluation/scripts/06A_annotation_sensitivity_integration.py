import hashlib
import json

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path.cwd()
WORK = ROOT / "experiments/independent_evaluation"

FROZEN = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

CONFIG = WORK / "configs"
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"

CHECKS = []
SOURCES = {}
SAVED = []

IDENTITY = [
    "requirementID",
    "projectID"
]

SUBSETS = {
    "non_conformance": {
        "variable": "isConforming",
        "column":
            "isConforming_unchanged_consensus_preserved",
        "expected_records": 1468,
        "role": "PRIMARY_DEFECT_SENSITIVITY"
    },
    "non_singularity": {
        "variable": "isAtomic",
        "column":
            "isAtomic_unchanged_consensus_preserved",
        "expected_records": 1043,
        "role": "SECONDARY_CONDITIONAL"
    },
    "ambiguity_cue_present": {
        "variable": "isAmbiguous",
        "column":
            "isAmbiguous_unchanged_consensus_preserved",
        "expected_records": 979,
        "role": "EXPLORATORY"
    }
}


def check(name, condition):

    condition = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if condition else "FAIL"
    })

    if not condition:
        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1048576), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def relative(path):
    return str(path.relative_to(ROOT))


def register(path):

    check(
        f"Source available: {path.name}",
        path.is_file()
    )

    SOURCES[relative(path)] = sha256(path)


def locate(name):

    matches = list(FROZEN.rglob(name))

    check(
        f"Unique frozen source: {name}",
        len(matches) == 1
    )

    register(matches[0])

    return matches[0]


def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=2) + "\n"
    )

    SAVED.append(path)


def save_csv(path, data):

    pd.DataFrame(data).to_csv(
        path, index=False
    )

    SAVED.append(path)


# ----------------------------------------------------------
# Reusable synthetic subset filter
# ----------------------------------------------------------

def select_annotation_subset(
    evaluation,
    membership,
    defect,
    role
):

    if role != "synthetic":

        raise PermissionError(
            "Empirical annotation subset access prohibited."
        )

    if defect not in SUBSETS:
        raise ValueError("Unknown defect sensitivity.")

    column = SUBSETS[defect]["column"]

    if not set(IDENTITY) <= set(evaluation.columns):
        raise ValueError("Missing evaluation identities.")

    if membership.columns.tolist() != (
        IDENTITY + [column]
    ):
        raise ValueError("Unexpected membership schema.")

    if evaluation["requirementID"].duplicated().any():
        raise ValueError("Duplicate evaluation identity.")

    if membership["requirementID"].duplicated().any():
        raise ValueError("Duplicate membership identity.")

    if membership[IDENTITY + [column]].isna().any().any():
        raise ValueError("Missing membership values.")

    if not np.isin(
        membership[column], [0, 1]
    ).all():
        raise ValueError("Nonbinary subset membership.")

    if column in evaluation.columns:
        raise ValueError("Membership cannot be operational input.")

    aligned = evaluation.merge(
        membership,
        on="requirementID",
        how="left",
        suffixes=("", "_membership"),
        validate="one_to_one",
        sort=False
    )

    if aligned[column].isna().any():
        raise ValueError("Missing subset identities.")

    if not aligned["projectID"].eq(
        aligned["projectID_membership"]
    ).all():
        raise ValueError("Subset project mismatch.")

    selected = aligned.loc[
        aligned[column].eq(1),
        evaluation.columns
    ].copy()

    return selected.reset_index(drop=True)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
print("06A | ANNOTATION SENSITIVITY INTEGRATION")
print("=" * 72)


# ----------------------------------------------------------
# 1. Frozen artifact integrity
# ----------------------------------------------------------

release_path = (
    FROZEN / "DSHC_v1_release_manifest.json"
)

check(
    "Frozen release manifest unchanged",
    sha256(release_path) ==
    "a109f60d8e1aec0cf51440acf0724379"
    "ab0724a81796bf8dbb37790d8d81511b"
)

release = json.loads(
    release_path.read_text()
)

check(
    "Frozen artifact count",
    len(release["artifacts"]) == 422
)

frozen_hashes = {}

for item in release["artifacts"]:

    path = FROZEN / item["path"]

    check(
        f"Frozen checksum: {item['path']}",
        path.is_file()
        and sha256(path) == item["sha256"]
    )

    frozen_hashes[path] = item["sha256"]


# ----------------------------------------------------------
# 2. Prior sensitivity contract
# ----------------------------------------------------------

previous_path = (
    CONFIG /
    "06_annotation_loss_sensitivity_contract.json"
)

manifest_path = (
    VALIDATED /
    "06_annotation_loss_sensitivity_manifest.json"
)

register(previous_path)
register(manifest_path)

previous = json.loads(previous_path.read_text())
manifest = json.loads(manifest_path.read_text())

inventory = {
    item["path"]: item["sha256"]
    for item in manifest["artifacts"]
}

check(
    "Previous sensitivity contract checksum",
    inventory[relative(previous_path)]
    == sha256(previous_path)
)

check(
    "Loss-cost sensitivity validated",
    previous["synthetic_loss_sensitivity_validated"]
)

for key in [
    "additional_training_authorized",
    "independent_prediction_authorized",
    "reserved_calibration_access_authorized",
    "outer_test_access_authorized"
]:

    check(
        f"Protected authorization: {key}",
        previous[key] is False
    )


# ----------------------------------------------------------
# 3. Verify frozen annotation membership schemas
# ----------------------------------------------------------

policy_path = locate(
    "11C_annotation_version_policy.json"
)

policy = json.loads(
    policy_path.read_text()
)

check(
    "Annotation version policy approved",
    policy["annotation_version_policy_approved"]
)

membership_path = locate(
    "02_sensitivity_population_membership.csv"
)

membership_header = pd.read_csv(
    membership_path,
    nrows=0
).columns.tolist()

registry = []

for defect, specification in SUBSETS.items():

    check(
        f"{defect}: membership column available",
        specification["column"] in membership_header
    )

    expected = policy[
        "mandatory_sensitivity_populations"
    ][defect][
        "unchanged_consensus_preserved_records"
    ]

    check(
        f"{defect}: frozen subset support",
        expected == specification["expected_records"]
    )

    registry.append({
        "defect": defect,
        **specification,
        "membership_source": relative(membership_path),
        "membership_rows_loaded": False
    })


# ----------------------------------------------------------
# 4. Recover aggregate subset support only
# ----------------------------------------------------------

summary_path = locate(
    "02_annotation_sensitivity_summary.csv"
)

summary = pd.read_csv(
    summary_path,
    usecols=[
        "variable",
        "scope",
        "records",
        "projects",
        "candidate_pct"
    ]
)

aggregate_profiles = []

for defect, specification in SUBSETS.items():

    subset = summary.loc[
        summary["variable"].eq(
            specification["variable"]
        )
        & summary["scope"].str.contains(
            "unchanged_consensus_preserved",
            case=False,
            regex=False
        )
    ]

    check(
        f"{defect}: unique aggregate sensitivity scope",
        len(subset) == 1
    )

    row = subset.iloc[0]

    check(
        f"{defect}: aggregate record count reconciled",
        int(row["records"])
        == specification["expected_records"]
    )

    aggregate_profiles.append({
        "defect": defect,
        "scope": str(row["scope"]),
        "records": int(row["records"]),
        "projects": int(row["projects"]),
        "candidate_pct": float(row["candidate_pct"])
    })


# ----------------------------------------------------------
# 5. Recover additional frozen sensitivity requirements
# ----------------------------------------------------------

requirements_path = locate(
    "09_sensitivity_analysis_register.csv"
)

requirements = pd.read_csv(
    requirements_path
)

check(
    "Frozen sensitivity requirements available",
    len(requirements) > 0
)

support_path = locate(
    "05_sensitivity_partition_support.csv"
)

support = pd.read_csv(
    support_path,
    usecols=[
        "source",
        "scope",
        "fold",
        "partition",
        "records",
        "projects",
        "components"
    ]
)

partition_support = support.loc[
    support["scope"].astype(str).str.contains(
        "unchanged_consensus_preserved",
        case=False,
        regex=False
    )
].copy()

# These are aggregate counts, not membership rows.


# ----------------------------------------------------------
# 6. Synthetic subset alignment tests
# ----------------------------------------------------------

synthetic_profiles = []
guard_profiles = []

for fold in [1, 2, 3]:

    evaluation = pd.DataFrame({
        "requirementID": [
            f"synthetic_f{fold}_{i}"
            for i in range(6)
        ],
        "projectID": [
            f"synthetic_project_{i}"
            for i in range(6)
        ],
        "outer_fold": fold,
        "prediction": [0, 1, 0, 1, 0, 1],
        "risk": np.linspace(0.1, 0.9, 6)
    })

    for defect, specification in SUBSETS.items():

        column = specification["column"]

        membership = evaluation[
            IDENTITY
        ].copy()

        membership[column] = [
            1, 0, 1, 0, 1, 0
        ]

        selected = select_annotation_subset(
            evaluation,
            membership,
            defect,
            "synthetic"
        )

        prefix = f"Fold {fold}/{defect}"

        check(
            f"{prefix}: correct subset size",
            len(selected) == 3
        )

        check(
            f"{prefix}: correct selected identities",
            selected["requirementID"].tolist()
            == evaluation.iloc[[0, 2, 4]][
                "requirementID"
            ].tolist()
        )

        check(
            f"{prefix}: predictions unchanged",
            selected.equals(
                evaluation.iloc[[0, 2, 4]]
                .reset_index(drop=True)
            )
        )

        check(
            f"{prefix}: outer fold preserved",
            selected["outer_fold"].eq(fold).all()
        )

        check(
            f"{prefix}: membership excluded from prediction frame",
            column not in selected.columns
        )

        # Membership ordering must not change predictions.

        shuffled = membership.iloc[::-1].reset_index(
            drop=True
        )

        repeated = select_annotation_subset(
            evaluation,
            shuffled,
            defect,
            "synthetic"
        )

        check(
            f"{prefix}: order-independent membership alignment",
            selected.equals(repeated)
        )

        synthetic_profiles.append({
            "outer_fold": fold,
            "defect": defect,
            "input_records": 6,
            "selected_records": 3,
            "predictions_preserved": True,
            "operational_membership_feature": False,
            "status": "VALIDATED"
        })

        invalid_cases = {
            "duplicate_identity": pd.concat([
                membership,
                membership.iloc[[0]]
            ], ignore_index=True),

            "missing_identity":
                membership.iloc[1:].copy(),

            "wrong_project": membership.assign(
                projectID="incorrect_project"
            ),

            "nonbinary_membership": membership.assign(
                **{column: 2}
            )
        }

        for name, invalid in invalid_cases.items():

            blocked = False

            try:

                select_annotation_subset(
                    evaluation,
                    invalid,
                    defect,
                    "synthetic"
                )

            except ValueError:

                blocked = True

            check(
                f"{prefix}: reject {name}",
                blocked
            )

            guard_profiles.append({
                "outer_fold": fold,
                "defect": defect,
                "guard": name,
                "status": "REJECTED"
            })

        for role in [
            "calibration",
            "test",
            "outer_test"
        ]:

            blocked = False

            try:

                select_annotation_subset(
                    evaluation,
                    membership,
                    defect,
                    role
                )

            except PermissionError:

                blocked = True

            check(
                f"{prefix}: reject role {role}",
                blocked
            )

            guard_profiles.append({
                "outer_fold": fold,
                "defect": defect,
                "guard": role,
                "status": "REJECTED"
            })


# ----------------------------------------------------------
# 7. Artifact preservation
# ----------------------------------------------------------

for path, expected in frozen_hashes.items():

    check(
        f"Frozen artifact preserved: {path.name}",
        sha256(path) == expected
    )

for source, expected in SOURCES.items():

    check(
        f"Inherited artifact preserved: {source}",
        sha256(ROOT / source) == expected
    )


# ----------------------------------------------------------
# 8. Save outputs
# ----------------------------------------------------------

save_csv(
    TABLES / "06A_annotation_subset_register.csv",
    registry
)

save_csv(
    TABLES / "06A_aggregate_consensus_support.csv",
    aggregate_profiles
)

save_csv(
    TABLES / "06A_annotation_partition_support.csv",
    partition_support
)

save_csv(
    TABLES / "06A_inherited_sensitivity_requirements.csv",
    requirements
)

save_csv(
    TABLES / "06A_synthetic_subset_profiles.csv",
    synthetic_profiles
)

save_csv(
    TABLES / "06A_annotation_subset_guards.csv",
    guard_profiles
)

save_csv(
    TABLES / "06A_validation_checks.csv",
    CHECKS
)

save_json(
    CONFIG / "06A_annotation_subset_contract.json",
    {
        "research_name": "DSHC",
        "registered_subsets": registry,
        "aggregate_support_reconciled": True,
        "synthetic_subset_filtering_validated": True,

        "original_annotation_reference_preserved": True,
        "historical_reliability_transferred": False,
        "independent_annotation_correctness_established": False,

        "membership_available_to_operational_models": False,
        "membership_rows_loaded": False,

        "empirical_subset_alignment_validated": False,
        "empirical_sensitivity_performed": False,

        "fixed_prediction_sensitivity": True,
        "subset_specific_coverage_interpretation": (
            "Report actual conditional coverage; "
            "do not interpret unmatched coverage "
            "as a matched primary effect."
        ),

        "additional_training_authorized": False,
        "independent_prediction_authorized": False,
        "reserved_calibration_access_authorized": False,
        "outer_test_access_authorized": False,
        "hypotheses_tested": False,

        "source_artifacts": SOURCES
    }
)

save_json(
    VALIDATED /
    "06A_annotation_sensitivity_integration_manifest.json",
    {
        "status": "COMPLETED",
        "frozen_artifacts_verified": 422,
        "registered_annotation_subsets": len(registry),
        "synthetic_subset_profiles":
            len(synthetic_profiles),
        "guard_checks": len(guard_profiles),
        "validation_checks": len(CHECKS),
        "failed_validation_checks": 0,
        "input_artifacts": SOURCES,
        "artifacts": [
            {
                "path": relative(path),
                "sha256": sha256(path)
            }
            for path in SAVED
        ],
        "model_training_performed": False,
        "reserved_data_loaded": False
    }
)


# ----------------------------------------------------------
# 9. Compact final summary
# ----------------------------------------------------------

print("\n" + "=" * 72)
print("06A | FINAL ANNOTATION SENSITIVITY SUMMARY")
print("=" * 72)

print("Frozen artifacts verified    : 422")
print(f"Registered annotation subsets: {len(registry)}")
print(f"Aggregate support profiles    : {len(aggregate_profiles)}")
print(f"Partition support profiles    : {len(partition_support)}")
print(f"Inherited sensitivity analyses: {len(requirements)}")
print(f"Synthetic subset profiles     : {len(synthetic_profiles)}")
print(f"Subset guard checks           : {len(guard_profiles)}")
print(f"Validation checks            : {len(CHECKS)}")
print("Failed validation checks     : 0")

print("\nANNOTATION SUBSET SUPPORT")

print(
    pd.DataFrame(aggregate_profiles)[[
        "defect",
        "records",
        "projects",
        "candidate_pct"
    ]].to_string(index=False)
)

print("\nRESEARCH STATUS")
print("Annotation membership schemas: RECONCILED")
print("Aggregate subset support     : VERIFIED")
print("Synthetic subset alignment   : VALIDATED")
print("Operational membership inputs: PROHIBITED")
print("Empirical subset alignment   : PENDING")
print("Additional model training    : NO")
print("Formal hypothesis testing    : BLOCKED")
print("Reserved calibration access  : BLOCKED")
print("Outer test access            : BLOCKED")
print("Frozen artifacts modified    : NO")

print("\n" + "=" * 72)
print("06A | ANNOTATION SENSITIVITY INTEGRATION COMPLETED")
print("=" * 72)
