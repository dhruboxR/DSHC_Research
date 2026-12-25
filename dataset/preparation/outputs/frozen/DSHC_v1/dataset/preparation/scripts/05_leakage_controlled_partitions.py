from pathlib import Path
from datetime import datetime
from collections import Counter
from itertools import combinations

import hashlib
import json

import pandas as pd
import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# ============================================================
# DSHC RESEARCH
# PHASE 3 | DATASET PREPARATION
# 05 | LEAKAGE-CONTROLLED PARTITION CONSTRUCTION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

EXP = ROOT / "dataset/exploration/outputs"
PREP = ROOT / "dataset/preparation/outputs"

REPORT_DIR = PREP / "reports"
TABLE_DIR = PREP / "tables"
FIGURE_DIR = PREP / "figures"
VALIDATED_DIR = PREP / "validated"
SPLIT_DIR = PREP / "splits"

SOURCE = EXP / "validated/Promise++_utf8_candidate.csv"

SCENARIO = "normalized_plus_near_085"
OUTER_FOLDS = 3

PARTITIONS = [
    "train",
    "calibration",
    "test"
]

REPORT = []
SAVED = []

PARTITION_PROFILES = []
LABEL_SUPPORT = []
DEFECT_SUPPORT = []
LEAKAGE_CHECKS = []
FOLD_ASSIGNMENTS = []
GROUP_ASSIGNMENTS = []
SUPPORT_MASKS = []


def log(message=""):
    print(message)
    REPORT.append(str(message))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):

    return pd.read_csv(
        path,
        encoding="utf-8",
        dtype=str,
        keep_default_na=False,
        na_filter=False
    )


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_csv(path, records):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if not isinstance(records, pd.DataFrame):
        records = pd.DataFrame(records)

    records.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    SAVED.append(path)


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    SAVED.append(path)


def save_figure(fig, filename):

    path = FIGURE_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    SAVED.append(path)


log("=" * 80)
log("DSHC RESEARCH")
log("PHASE 3 | DATASET PREPARATION")
log("05 | LEAKAGE-CONTROLLED PARTITION CONSTRUCTION")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. INHERITED ARTIFACT INTEGRITY
# ============================================================

log("\n1. INHERITED ARTIFACT INTEGRITY")
log("-" * 80)

initialization = read_json(
    VALIDATED_DIR /
    "00_phase3_initialization_manifest.json"
)

population = read_json(
    VALIDATED_DIR /
    "02_research_population_manifest.json"
)

encoding = read_json(
    VALIDATED_DIR /
    "03_hierarchical_target_encoding_manifest.json"
)

duplicate_policy = read_json(
    VALIDATED_DIR /
    "04_duplicate_conflict_handling_manifest.json"
)

taxonomy = read_json(
    VALIDATED_DIR /
    "03_hierarchical_taxonomy.json"
)

source_hash = sha256(SOURCE)

for manifest in [
    initialization,
    population,
    encoding,
    duplicate_policy
]:

    assert source_hash == manifest[
        "source_dataset_sha256"
    ]

for manifest, key in [
    (initialization, "source_inventory"),
    (population, "exported_artifacts"),
    (encoding, "exported_artifacts"),
    (duplicate_policy, "exported_artifacts")
]:

    for artifact in manifest[key]:

        path = ROOT / artifact["path"]

        if sha256(path) != artifact["sha256"]:

            raise ValueError(
                f"Artifact integrity failure: {path}"
            )

assert duplicate_policy[
    "leakage_group_candidates_constructed"
] is True

assert duplicate_policy[
    "combined_component_count"
] == 78

df = read_csv(SOURCE)

assert len(df) == 3650
assert df["requirementID"].is_unique

log("Inherited artifact integrity: PASS")
log("Dataset checksum: PASS")

# ============================================================
# 2. LOAD POPULATIONS AND ENCODED TARGETS
# ============================================================

log("\n2. LOAD RESEARCH POPULATIONS")
log("-" * 80)

primary = read_csv(
    VALIDATED_DIR /
    "04_primary_population_retained.csv"
)

alternative = read_csv(
    VALIDATED_DIR /
    "02_defect_population_candidate.csv"
)

pilot_inclusive = read_csv(
    VALIDATED_DIR /
    "02_pilot_inclusive_population_candidate.csv"
)

primary_targets = read_csv(
    VALIDATED_DIR /
    "03_primary_hierarchical_targets.csv"
)

pilot_targets = read_csv(
    VALIDATED_DIR /
    "03_pilot_inclusive_hierarchical_targets.csv"
)

primary_defects = read_csv(
    VALIDATED_DIR /
    "03_primary_provisional_defect_targets.csv"
)

alternative_defects = read_csv(
    VALIDATED_DIR /
    "03_alternative_defect_provisional_defect_targets.csv"
)

pilot_defects = read_csv(
    VALIDATED_DIR /
    "03_pilot_inclusive_provisional_defect_targets.csv"
)

POPULATIONS = {
    "full_corpus": df,
    "primary": primary,
    "alternative_defect": alternative,
    "pilot_inclusive": pilot_inclusive
}

EXPECTED_RECORDS = {
    "full_corpus": 3650,
    "primary": 1726,
    "alternative_defect": 3281,
    "pilot_inclusive": 1861
}

source_index = df.set_index("requirementID")

for name, data in POPULATIONS.items():

    assert len(data) == EXPECTED_RECORDS[name]
    assert data["requirementID"].is_unique

    assert set(data["requirementID"]).issubset(
        source_index.index
    )

    original = source_index.loc[
        data["requirementID"]
    ].reset_index()

    pd.testing.assert_frame_equal(
        original[data.columns],
        data.reset_index(drop=True),
        check_dtype=False
    )

    log(
        f"{name:25s} | "
        f"Records={len(data):4d} | "
        f"Projects={data['projectID'].nunique()}"
    )

CLASSIFICATION_TARGETS = {
    "primary": primary_targets,
    "pilot_inclusive": pilot_targets
}

DEFECT_TARGETS = {
    "primary": primary_defects,
    "alternative_defect": alternative_defects,
    "pilot_inclusive": pilot_defects
}

PARENT_COLUMNS = taxonomy[
    "parent_target_columns"
]

CHILD_COLUMNS = taxonomy[
    "child_target_columns"
]

TARGET_COLUMNS = (
    PARENT_COLUMNS + CHILD_COLUMNS
)

DEFECT_COLUMNS = [
    "non_conformance",
    "non_singularity",
    "ambiguity_cue_present"
]

for collections, columns in [
    (CLASSIFICATION_TARGETS, TARGET_COLUMNS),
    (DEFECT_TARGETS, DEFECT_COLUMNS)
]:

    for name, targets in collections.items():

        assert targets["requirementID"].is_unique

        assert set(targets["requirementID"]) == set(
            POPULATIONS[name]["requirementID"]
        )

        expected_projects = source_index.loc[
            targets["requirementID"],
            "projectID"
        ].to_numpy()

        assert np.array_equal(
            targets["projectID"].to_numpy(),
            expected_projects
        )

        assert targets[columns].isin(
            ["0", "1"]
        ).all().all()

log("Population and target alignment: PASS")

# ============================================================
# 3. LOAD COMBINED LEAKAGE GROUPS
# ============================================================

log("\n3. COMBINED LEAKAGE GROUPS")
log("-" * 80)

groups = read_csv(
    VALIDATED_DIR /
    "04_requirement_leakage_groups.csv"
)

assert groups["requirementID"].is_unique

assert set(groups["requirementID"]) == set(
    df["requirementID"]
)

assert groups["leakage_group"].nunique() == 78

assert groups.groupby(
    "projectID"
)["leakage_group"].nunique().max() == 1

group_index = groups.set_index(
    "requirementID"
)

assert np.array_equal(
    group_index.loc[
        df["requirementID"],
        "projectID"
    ].to_numpy(),
    df["projectID"].to_numpy()
)

log(f"Full-corpus leakage components: 78")

# ============================================================
# 4. REUSE PHASE 2 PARTITION DESIGN
# ============================================================

log("\n4. PHASE 2 PARTITION DESIGN RECONCILIATION")
log("-" * 80)

# Reuse the investigated three-fold design.
# Do not generate multiple new seeds and select
# the most favorable test-label distribution.

previous = read_csv(
    EXP / "tables/12_candidate_partition_assignments.csv"
)

previous = previous.loc[
    previous["scenario"].eq(SCENARIO)
    & previous["outer_folds"].eq(str(OUTER_FOLDS))
].copy()

previous["fold"] = pd.to_numeric(
    previous["fold"],
    errors="raise"
).astype(int)

assert len(previous) == len(df) * OUTER_FOLDS

assert set(previous["fold"]) == {
    1, 2, 3
}

assert set(previous["partition"]) == set(
    PARTITIONS
)

assert not previous.duplicated(
    ["fold", "requirementID"]
).any()

# Verify component equivalence independent of group names.

old_mapping = previous.loc[
    previous["fold"].eq(1)
]

old_components = {
    frozenset(group["projectID"])
    for _, group in old_mapping.groupby(
        "leakage_group"
    )
}

new_components = {
    frozenset(group["projectID"])
    for _, group in groups.groupby(
        "leakage_group"
    )
}

assert old_components == new_components

log("Phase 2 scenario: " + SCENARIO)
log("Outer folds: 3")
log("Leakage component equivalence: PASS")
log("New random split search: NOT PERFORMED")

# ============================================================
# 5. LOAD LEAKAGE VERIFICATION EVIDENCE
# ============================================================

duplicates = read_csv(
    EXP / "tables/09_duplicate_records.csv"
)

duplicates = duplicates.loc[
    duplicates["mode"].eq("normalized")
]

duplicate_sets = [
    set(group["requirementID"])
    for _, group in duplicates.groupby(
        "group_id"
    )
]

near_pairs = read_csv(
    PREP / "tables/04_near_duplicate_review_candidates.csv"
)

reference = read_csv(
    EXP / "tables/12_reference_leakage_groups.csv"
)

reference_sets = [
    set(group["RequirementID"])
    for _, group in reference.groupby(
        "leakage_group"
    )
]

assert len(duplicate_sets) == 87
assert len(near_pairs) == 20
assert len(reference_sets) == 82

# ============================================================
# 6. CONSTRUCT OUTER FOLD ASSIGNMENTS
# ============================================================

log("\n5. OUTER FOLD PARTITION CONSTRUCTION")
log("-" * 80)

outer_test_ids = []

for fold in range(1, OUTER_FOLDS + 1):

    log(f"\nOUTER FOLD {fold}")

    assignment = previous.loc[
        previous["fold"].eq(fold),
        [
            "requirementID",
            "projectID",
            "partition"
        ]
    ].copy()

    assert assignment["requirementID"].is_unique

    assert set(assignment["requirementID"]) == set(
        df["requirementID"]
    )

    assignment = assignment.set_index(
        "requirementID"
    ).loc[
        df["requirementID"]
    ].reset_index()

    assert assignment["projectID"].eq(
        df["projectID"]
    ).all()

    assignment["leakage_group"] = (
        assignment["requirementID"].map(
            group_index["leakage_group"]
        )
    )

    assert assignment[
        "leakage_group"
    ].notna().all()

    assignment.insert(0, "fold", fold)

    # "train" denotes the development partition.
    # Inner tuning and cross-fitting will be
    # established separately in Script 06.

    assignment["partition_role"] = (
        assignment["partition"].map({
            "train": "DEVELOPMENT",
            "calibration": "RESERVED_CALIBRATION",
            "test": "OUTER_TEST"
        })
    )

    FOLD_ASSIGNMENTS.append(assignment)

    outer_test_ids.extend(
        assignment.loc[
            assignment["partition"].eq("test"),
            "requirementID"
        ].tolist()
    )

    group_assignment = assignment[
        [
            "fold",
            "leakage_group",
            "partition"
        ]
    ].drop_duplicates()

    assert group_assignment[
        "leakage_group"
    ].is_unique

    assert len(group_assignment) == 78

    GROUP_ASSIGNMENTS.append(
        group_assignment
    )

    # ========================================================
    # 7. VERIFY ALL PARTITION BOUNDARIES
    # ========================================================

    id_partition = assignment.set_index(
        "requirementID"
    )["partition"].to_dict()

    project_violations = int(
        assignment.groupby("projectID")[
            "partition"
        ].nunique().gt(1).sum()
    )

    component_violations = int(
        assignment.groupby("leakage_group")[
            "partition"
        ].nunique().gt(1).sum()
    )

    duplicate_violations = sum(
        len({
            id_partition[item]
            for item in members
        }) > 1
        for members in duplicate_sets
    )

    near_violations = sum(
        id_partition[a] != id_partition[b]
        for a, b in zip(
            near_pairs["requirementID_a"],
            near_pairs["requirementID_b"]
        )
    )

    reference_violations = sum(
        len({
            id_partition[item]
            for item in members
        }) > 1
        for members in reference_sets
    )

    checks = {
        "fold": fold,
        "project_overlap_violations": project_violations,
        "component_overlap_violations": component_violations,
        "normalized_duplicate_violations": duplicate_violations,
        "near_duplicate_violations": near_violations,
        "reference_group_violations": reference_violations
    }

    assert all(
        value == 0
        for key, value in checks.items()
        if key != "fold"
    )

    LEAKAGE_CHECKS.append(checks)

    log("  Partition leakage validation: PASS")

    assignment_index = assignment.set_index(
        "requirementID"
    )

    # ========================================================
    # 8. EXPORT SHARED POPULATION PARTITIONS
    # ========================================================

    for name, data in POPULATIONS.items():

        aligned = assignment_index.loc[
            data["requirementID"]
        ].reset_index()

        assert aligned["projectID"].eq(
            data["projectID"].reset_index(drop=True)
        ).all()

        population_partitions = {}

        for partition in PARTITIONS:

            members = aligned.loc[
                aligned["partition"].eq(partition)
            ].copy()

            population_partitions[partition] = set(
                members["requirementID"]
            )

            subset = source_index.loc[
                members["requirementID"]
            ]

            profile = {
                "fold": fold,
                "population": name,
                "partition": partition,
                "records": len(members),
                "projects": members["projectID"].nunique(),
                "components": members["leakage_group"].nunique(),
                "pilot_records": int(
                    subset["pilotFlag"].eq("1").sum()
                )
            }

            PARTITION_PROFILES.append(profile)

            folder = (
                SPLIT_DIR /
                f"fold_{fold:02d}" /
                name
            )

            save_csv(
                folder / f"{partition}_ids.csv",
                members[
                    [
                        "requirementID",
                        "projectID",
                        "leakage_group",
                        "partition",
                        "partition_role"
                    ]
                ]
            )

            log(
                f"  {name:22s} | "
                f"{partition:12s} | "
                f"N={len(members):4d} | "
                f"Groups={profile['components']:2d}"
            )

        for a, b in combinations(PARTITIONS, 2):

            assert not (
                population_partitions[a]
                & population_partitions[b]
            )

        assert set().union(
            *population_partitions.values()
        ) == set(data["requirementID"])

    # ========================================================
    # 9. CLASSIFICATION LABEL SUPPORT
    # ========================================================

    for name, targets in CLASSIFICATION_TARGETS.items():

        aligned = targets.merge(
            assignment[
                [
                    "requirementID",
                    "projectID",
                    "partition",
                    "leakage_group"
                ]
            ],
            on=["requirementID", "projectID"],
            validate="one_to_one"
        )

        for column in TARGET_COLUMNS:

            level, label = column.split("__", 1)

            result = {
                "fold": fold,
                "population": name,
                "level": level,
                "label": label,
                "target_column": column
            }

            for partition in PARTITIONS:

                subset = aligned.loc[
                    aligned["partition"].eq(partition)
                ]

                positive = subset[column].eq("1")
                negative = subset[column].eq("0")

                result[f"{partition}_positive"] = int(
                    positive.sum()
                )

                result[f"{partition}_negative"] = int(
                    negative.sum()
                )

                result[
                    f"{partition}_positive_projects"
                ] = subset.loc[
                    positive,
                    "projectID"
                ].nunique()

                result[
                    f"{partition}_positive_components"
                ] = subset.loc[
                    positive,
                    "leakage_group"
                ].nunique()

            result["train_has_both_classes"] = (
                result["train_positive"] > 0
                and result["train_negative"] > 0
            )

            result["test_label_unseen_in_train"] = (
                result["train_positive"] == 0
                and result["test_positive"] > 0
            )

            result["calibration_has_both_classes"] = (
                result["calibration_positive"] > 0
                and result["calibration_negative"] > 0
            )

            LABEL_SUPPORT.append(result)

            # Training-only support metadata.
            # Test support does not determine this mask.

            SUPPORT_MASKS.append({
                "fold": fold,
                "population": name,
                "level": level,
                "label": label,
                "target_column": column,
                "train_positive": result["train_positive"],
                "train_negative": result["train_negative"],
                "train_positive_available": (
                    result["train_positive"] > 0
                ),
                "train_negative_available": (
                    result["train_negative"] > 0
                ),
                "train_both_classes_available": (
                    result["train_has_both_classes"]
                )
            })

    # ========================================================
    # 10. SPECIFICATION DEFECT SUPPORT
    # ========================================================

    for name, targets in DEFECT_TARGETS.items():

        aligned = targets.merge(
            assignment[
                [
                    "requirementID",
                    "projectID",
                    "partition",
                    "leakage_group"
                ]
            ],
            on=["requirementID", "projectID"],
            validate="one_to_one"
        )

        for defect in DEFECT_COLUMNS:

            result = {
                "fold": fold,
                "population": name,
                "defect": defect
            }

            for partition in PARTITIONS:

                subset = aligned.loc[
                    aligned["partition"].eq(partition)
                ]

                positive = subset[defect].eq("1")
                negative = subset[defect].eq("0")

                result[f"{partition}_positive"] = int(
                    positive.sum()
                )

                result[f"{partition}_negative"] = int(
                    negative.sum()
                )

                result[
                    f"{partition}_positive_components"
                ] = subset.loc[
                    positive,
                    "leakage_group"
                ].nunique()

                result[
                    f"{partition}_negative_components"
                ] = subset.loc[
                    negative,
                    "leakage_group"
                ].nunique()

            result["all_partitions_have_both_classes"] = (
                all(
                    result[f"{partition}_positive"] > 0
                    and result[f"{partition}_negative"] > 0
                    for partition in PARTITIONS
                )
            )

            DEFECT_SUPPORT.append(result)

# ============================================================
# 11. COMPLETE OUTER TEST COVERAGE
# ============================================================

log("\n6. COMPLETE OUTER TEST COVERAGE")
log("-" * 80)

assert Counter(outer_test_ids) == Counter(
    df["requirementID"]
)

assignment_df = pd.concat(
    FOLD_ASSIGNMENTS,
    ignore_index=True
)

group_assignment_df = pd.concat(
    GROUP_ASSIGNMENTS,
    ignore_index=True
)

for name, data in POPULATIONS.items():

    test_rows = assignment_df.loc[
        assignment_df["partition"].eq("test")
        & assignment_df["requirementID"].isin(
            data["requirementID"]
        )
    ]

    assert Counter(
        test_rows["requirementID"]
    ) == Counter(
        data["requirementID"]
    )

    log(
        f"{name:25s} | "
        f"Test coverage={len(test_rows)} | PASS"
    )

log("Every record appears in exactly one outer test fold.")

# ============================================================
# 12. PRIMARY PARTITION SUPPORT
# ============================================================

log("\n7. PRIMARY PARTITION SUPPORT")
log("-" * 80)

profile_df = pd.DataFrame(
    PARTITION_PROFILES
)

label_df = pd.DataFrame(
    LABEL_SUPPORT
)

defect_df = pd.DataFrame(
    DEFECT_SUPPORT
)

support_mask_df = pd.DataFrame(
    SUPPORT_MASKS
)

primary_profile = profile_df.loc[
    profile_df["population"].eq("primary")
].copy()

log(
    primary_profile[
        [
            "fold",
            "partition",
            "records",
            "projects",
            "components"
        ]
    ].to_string(index=False)
)

expected_minimum_sizes = {
    "train": 779,
    "calibration": 285,
    "test": 507
}

for partition, expected in (
    expected_minimum_sizes.items()
):

    minimum = primary_profile.loc[
        primary_profile["partition"].eq(partition),
        "records"
    ].min()

    assert minimum == expected

log("\nPhase 2 partition size reconciliation: PASS")

# ============================================================
# 13. TRAINING-ABSENT CLASSIFICATION LABELS
# ============================================================

log("\n8. TRAINING-ABSENT CLASSIFICATION LABELS")
log("-" * 80)

primary_label_support = label_df.loc[
    label_df["population"].eq("primary")
].copy()

unseen = primary_label_support.loc[
    primary_label_support[
        "test_label_unseen_in_train"
    ]
].copy()

log(
    unseen[
        [
            "fold",
            "level",
            "label",
            "train_positive",
            "test_positive",
            "test_positive_components"
        ]
    ].to_string(index=False)
)

child_unseen = unseen.loc[
    unseen["level"].eq("child")
]

parent_unseen = unseen.loc[
    unseen["level"].eq("parent")
]

log(
    f"\nUnseen child-label fold events: "
    f"{len(child_unseen)}"
)

log(
    f"Unseen parent-label fold events: "
    f"{len(parent_unseen)}"
)

assert len(child_unseen) == 5
assert len(parent_unseen) == 1

log("Training-absent test annotations retained: YES")

# ============================================================
# 14. FINE-GRAINED SUPPORT SUMMARY
# ============================================================

log("\n9. CLASSIFICATION SUPPORT SUMMARY")
log("-" * 80)

coverage_summary = []

for (name, level), group in label_df.groupby(
    ["population", "level"]
):

    per_label = group.groupby("label").agg(
        pooled_test_positive=(
            "test_positive", "sum"
        ),

        minimum_train_positive=(
            "train_positive", "min"
        ),

        minimum_calibration_positive=(
            "calibration_positive", "min"
        ),

        minimum_test_positive=(
            "test_positive", "min"
        ),

        minimum_test_positive_components=(
            "test_positive_components", "min"
        )
    )

    active = per_label.loc[
        per_label["pooled_test_positive"].gt(0)
    ]

    coverage_summary.append({
        "population": name,
        "level": level,
        "documented_labels": len(per_label),
        "observed_labels": len(active),
        "zero_support_labels": len(
            per_label
        ) - len(active),

        "positive_in_every_partition": int(
            (
                active["minimum_train_positive"].gt(0)
                & active["minimum_calibration_positive"].gt(0)
                & active["minimum_test_positive"].gt(0)
            ).sum()
        ),

        "at_least_5_test_positives_every_fold": int(
            active["minimum_test_positive"].ge(5).sum()
        ),

        "at_least_10_test_positives_every_fold": int(
            active["minimum_test_positive"].ge(10).sum()
        ),

        "at_least_3_positive_test_components_every_fold": int(
            active[
                "minimum_test_positive_components"
            ].ge(3).sum()
        )
    })

coverage_df = pd.DataFrame(
    coverage_summary
)

log(
    coverage_df.to_string(index=False)
)

primary_child = coverage_df.loc[
    coverage_df["population"].eq("primary")
    & coverage_df["level"].eq("child")
].iloc[0]

assert primary_child["observed_labels"] == 39

assert primary_child[
    "positive_in_every_partition"
] == 21

assert primary_child[
    "at_least_5_test_positives_every_fold"
] == 14

assert primary_child[
    "at_least_10_test_positives_every_fold"
] == 9

# ============================================================
# 15. DEFECT PARTITION SUPPORT
# ============================================================

log("\n10. DEFECT PARTITION SUPPORT")
log("-" * 80)

primary_defect_support = defect_df.loc[
    defect_df["population"].eq("primary")
]

log(
    primary_defect_support[
        [
            "fold",
            "defect",
            "train_positive",
            "train_negative",
            "calibration_positive",
            "calibration_negative",
            "test_positive",
            "test_negative",
            "all_partitions_have_both_classes"
        ]
    ].to_string(index=False)
)

assert defect_df[
    "all_partitions_have_both_classes"
].all()

log("All candidate defect partitions contain both classes.")

# ============================================================
# 16. CROSS-POPULATION LEAKAGE VALIDATION
# ============================================================

log("\n11. CROSS-POPULATION LEAKAGE VALIDATION")
log("-" * 80)

cross_population_checks = []

for fold in range(1, OUTER_FOLDS + 1):

    assignment = assignment_df.loc[
        assignment_df["fold"].eq(fold)
    ]

    primary_partition = assignment.loc[
        assignment["requirementID"].isin(
            primary["requirementID"]
        )
    ]

    for name in [
        "alternative_defect",
        "pilot_inclusive"
    ]:

        auxiliary = assignment.loc[
            assignment["requirementID"].isin(
                POPULATIONS[name]["requirementID"]
            )
        ]

        auxiliary_train = auxiliary.loc[
            auxiliary["partition"].eq("train")
        ]

        for heldout in [
            "calibration",
            "test"
        ]:

            heldout_rows = primary_partition.loc[
                primary_partition["partition"].eq(
                    heldout
                )
            ]

            requirement_overlap = len(
                set(auxiliary_train["requirementID"])
                & set(heldout_rows["requirementID"])
            )

            project_overlap = len(
                set(auxiliary_train["projectID"])
                & set(heldout_rows["projectID"])
            )

            group_overlap = len(
                set(auxiliary_train["leakage_group"])
                & set(heldout_rows["leakage_group"])
            )

            assert requirement_overlap == 0
            assert project_overlap == 0
            assert group_overlap == 0

            cross_population_checks.append({
                "fold": fold,
                "auxiliary_population": name,
                "auxiliary_partition": "train",
                "primary_heldout_partition": heldout,
                "requirement_overlap": requirement_overlap,
                "project_overlap": project_overlap,
                "component_overlap": group_overlap
            })

log("Cross-population boundary validation: PASS")

# ============================================================
# 17. SENSITIVITY POPULATION SUPPORT
# ============================================================

log("\n12. SENSITIVITY POPULATION PARTITION SUPPORT")
log("-" * 80)

sensitivity_sources = {
    "annotation": read_csv(
        TABLE_DIR /
        "02_sensitivity_population_membership.csv"
    ),

    "duplicates": read_csv(
        TABLE_DIR /
        "04_duplicate_sensitivity_membership.csv"
    )
}

sensitivity_results = []

for source_name, membership in (
    sensitivity_sources.items()
):

    assert membership["requirementID"].is_unique

    assert set(membership["requirementID"]) == set(
        primary["requirementID"]
    )

    flag_columns = [
        column for column in membership.columns
        if column not in {
            "requirementID",
            "projectID",
            "leakage_group"
        }
    ]

    for column in flag_columns:

        values = membership[column].str.lower()

        assert values.isin(
            ["true", "false"]
        ).all()

        ids = set(
            membership.loc[
                values.eq("true"),
                "requirementID"
            ]
        )

        for fold in range(1, OUTER_FOLDS + 1):

            for partition in PARTITIONS:

                subset = assignment_df.loc[
                    assignment_df["fold"].eq(fold)
                    & assignment_df["partition"].eq(partition)
                    & assignment_df["requirementID"].isin(ids)
                ]

                sensitivity_results.append({
                    "source": source_name,
                    "scope": column,
                    "fold": fold,
                    "partition": partition,
                    "records": len(subset),
                    "projects": subset["projectID"].nunique(),
                    "components": subset["leakage_group"].nunique()
                })

log(
    f"Sensitivity partition profiles: "
    f"{len(sensitivity_results)}"
)

log("Sensitivity subsets inherit existing fold assignments.")

# ============================================================
# 18. GENERATE FIGURES
# ============================================================

log("\n13. GENERATE FIGURES")
log("-" * 80)

# Figure 1: Primary population fold sizes

plot = primary_profile.pivot(
    index="fold",
    columns="partition",
    values="records"
).reindex(columns=PARTITIONS)

fig, ax = plt.subplots(figsize=(10, 6))

plot.plot(
    kind="bar",
    ax=ax
)

for container in ax.containers:

    ax.bar_label(
        container,
        padding=3
    )

ax.set_xlabel("Outer fold")
ax.set_ylabel("Requirements")
ax.set_title(
    "05 | Primary population partition sizes"
)

ax.set_xticklabels(
    plot.index,
    rotation=0
)

save_figure(
    fig,
    "05_primary_partition_sizes.png"
)

# Figure 2: Leakage components per partition

plot = primary_profile.pivot(
    index="fold",
    columns="partition",
    values="components"
).reindex(columns=PARTITIONS)

fig, ax = plt.subplots(figsize=(10, 6))

plot.plot(
    kind="bar",
    ax=ax
)

for container in ax.containers:

    ax.bar_label(
        container,
        padding=3
    )

ax.set_xlabel("Outer fold")
ax.set_ylabel("Represented leakage components")
ax.set_title(
    "05 | Group support across partitions"
)

ax.set_xticklabels(
    plot.index,
    rotation=0
)

save_figure(
    fig,
    "05_primary_partition_components.png"
)

# Figure 3: Child-label support across test folds

plot = primary_label_support.loc[
    primary_label_support["level"].eq("child")
].pivot(
    index="label",
    columns="fold",
    values="test_positive"
)

fig, ax = plt.subplots(figsize=(8, 14))

image = ax.imshow(
    np.log1p(plot.values),
    aspect="auto",
    cmap="Blues"
)

ax.set_yticks(range(len(plot)))
ax.set_yticklabels(plot.index)

ax.set_xticks(range(OUTER_FOLDS))

ax.set_xticklabels([
    f"Fold {fold}"
    for fold in plot.columns
])

for i in range(len(plot)):

    for j in range(OUTER_FOLDS):

        ax.text(
            j,
            i,
            str(plot.iloc[i, j]),
            ha="center",
            va="center",
            fontsize=8
        )

ax.set_title(
    "05 | Child-label test support"
)

fig.colorbar(
    image,
    ax=ax,
    label="log(1 + support)"
)

save_figure(
    fig,
    "05_child_label_test_support.png"
)

# ============================================================
# 19. SAVE PARTITION ARTIFACTS
# ============================================================

log("\n14. SAVE PARTITION ARTIFACTS")
log("-" * 80)

save_csv(
    SPLIT_DIR /
    "05_outer_partition_assignments.csv",
    assignment_df
)

save_csv(
    SPLIT_DIR /
    "05_outer_group_assignments.csv",
    group_assignment_df
)

tables = {
    "05_partition_population_support.csv":
        profile_df,

    "05_partition_classification_support.csv":
        label_df,

    "05_partition_defect_support.csv":
        defect_df,

    "05_training_only_class_support.csv":
        support_mask_df,

    "05_unseen_test_labels.csv":
        unseen,

    "05_classification_coverage_summary.csv":
        coverage_df,

    "05_partition_leakage_checks.csv":
        LEAKAGE_CHECKS,

    "05_cross_population_leakage_checks.csv":
        cross_population_checks,

    "05_sensitivity_partition_support.csv":
        sensitivity_results
}

for filename, records in tables.items():

    save_csv(
        TABLE_DIR / filename,
        records
    )

# Verify exported assignment round trip.

exported = read_csv(
    SPLIT_DIR /
    "05_outer_partition_assignments.csv"
)

expected = assignment_df.astype(str)

pd.testing.assert_frame_equal(
    exported,
    expected.reset_index(drop=True),
    check_dtype=False
)

assert sha256(SOURCE) == source_hash

log("Partition assignment round-trip validation: PASS")
log("Source dataset preservation: PASS")

# ============================================================
# 20. SAVE PARTITION MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",
    "phase": 3,
    "script": "05",

    "created_at": datetime.now().isoformat(),

    "source_dataset_sha256": source_hash,

    "partition_scenario": SCENARIO,

    "outer_folds": OUTER_FOLDS,

    "partition_origin": (
        "Previously investigated Phase 2 candidate assignments"
    ),

    "new_split_seed_search_performed": False,

    "full_corpus_records": len(df),

    "primary_records": len(primary),

    "primary_projects": int(
        primary["projectID"].nunique()
    ),

    "full_corpus_leakage_components": 78,

    "partition_roles": {
        "train": (
            "Development population for future inner "
            "validation and cross-fitting"
        ),
        "calibration": (
            "Reserved population for final calibration "
            "and selective decision policy"
        ),
        "test": (
            "Held-out outer evaluation population"
        )
    },

    "population_support": PARTITION_PROFILES,

    "leakage_checks": LEAKAGE_CHECKS,

    "cross_population_leakage_checks": (
        cross_population_checks
    ),

    "outer_test_coverage_verified": True,

    "project_disjoint_verified": True,

    "detected_duplicate_leakage_controlled": True,

    "author_reference_groups_controlled": True,

    "training_only_support_metadata_constructed": True,

    "unseen_child_label_fold_events": len(
        child_unseen
    ),

    "unseen_parent_label_fold_events": len(
        parent_unseen
    ),

    "rare_labels_removed": 0,

    "test_annotations_removed": 0,

    "primary_records_removed": 0,

    "labels_modified": 0,

    "binary_polarities_approved": encoding[
        "binary_polarities_approved"
    ],

    "candidate_outer_partitions_constructed": True,

    "candidate_outer_partitions_validated": True,

    "outer_partitions_finalized": False,

    "inner_validation_constructed": False,

    "cross_fitting_constructed": False,

    "calibration_policy_finalized": False,

    "experimental_protocol_finalized": False,

    "dataset_frozen": False,

    "modeling_approved": False,

    "model_training_performed": False,

    "exported_artifacts": [
        {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]
}

manifest_path = (
    VALIDATED_DIR /
    "05_leakage_controlled_partition_manifest.json"
)

save_json(
    manifest_path,
    manifest
)

# ============================================================
# 21. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("05 | FINAL PARTITION CONSTRUCTION SUMMARY")
log("=" * 80)

log(f"Research population       : {len(primary)}")
log(f"Research projects         : {primary['projectID'].nunique()}")
log(f"Outer folds               : {OUTER_FOLDS}")
log(f"Full-corpus components    : 78")
log(f"Partition assignments     : {len(assignment_df)}")
log(f"Group assignments         : {len(group_assignment_df)}")
log(f"Unseen child-label events : {len(child_unseen)}")
log(f"Unseen parent-label events: {len(parent_unseen)}")

log("\nPRIMARY PARTITION PROFILE")

log(
    primary_profile.to_string(index=False)
)

log("\nCLASSIFICATION COVERAGE")

log(
    coverage_df.loc[
        coverage_df["population"].eq("primary")
    ].to_string(index=False)
)

log("\nLEAKAGE VALIDATION")

log(
    pd.DataFrame(
        LEAKAGE_CHECKS
    ).to_string(index=False)
)

log("\nRESEARCH STATUS")

log("Outer partition construction      : COMPLETED")
log("Outer test coverage               : PASS")
log("Project-disjoint validation       : PASS")
log("Detected duplicate leakage checks : PASS")
log("Reference group validation        : PASS")
log("Auxiliary population separation   : PASS")
log("Outer partition approval          : PENDING")
log("Nested validation                 : PENDING")
log("Cross-fitting protocol            : PENDING")
log("Binary polarity approval          : PENDING")
log("Final calibration protocol        : PENDING")
log("Dataset freeze                    : PENDING")
log("Modeling approval                 : PENDING")
log("Model training                    : NO")
log("Records removed                   : 0")
log("Labels modified                   : 0")

log("\nMETHODOLOGICAL RESTRICTIONS")

log(
    "The train partition is a development pool, "
    "not the final inner training partition."
)

log(
    "Reserved calibration and outer test groups must "
    "remain excluded from model and risk-estimator fitting."
)

log(
    "Training-absent labels remain in the evaluation "
    "taxonomy and are not removed from test annotations."
)

log(
    "Sensitivity populations inherit existing partitions "
    "and must not trigger new test split selection."
)

log(
    "Detected leakage control does not establish "
    "complete statistical independence."
)

report_path = (
    REPORT_DIR /
    "05_leakage_controlled_partition_construction_report.txt"
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED + [report_path]:

    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("05 | LEAKAGE-CONTROLLED PARTITION CONSTRUCTION COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
