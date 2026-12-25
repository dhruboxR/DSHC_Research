from pathlib import Path
from datetime import datetime
from collections import Counter
from io import BytesIO
import hashlib
import json
import zipfile

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit
)

# ============================================================
# 12 | PROJECT-DISJOINT AND LEAKAGE-CONTROLLED
#      PARTITION FEASIBILITY
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
OUTPUT = ROOT / "dataset/exploration/outputs"

DATASET = OUTPUT / "validated/Promise++_utf8_candidate.csv"
MANIFEST = OUTPUT / "validated/01C_dataset_provenance_manifest.json"

GROUPS = OUTPUT / "tables/09_leakage_group_assignments.csv"
DUPLICATES = OUTPUT / "tables/09_duplicate_records.csv"
NEAR_PAIRS = OUTPUT / "tables/09_near_duplicate_candidates.csv"
TAXONOMY = OUTPUT / "tables/07_corrected_taxonomy_edges.csv"

ARCHIVE = ROOT / "replication/Archive.zip"

REPORT_DIR = OUTPUT / "reports"
TABLE_DIR = OUTPUT / "tables"
FIGURE_DIR = OUTPUT / "figures"

for directory in [REPORT_DIR, TABLE_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

SEED = 42
CALIBRATION_FRACTION = 0.20

FOLD_OPTIONS = [3, 5]

SCENARIOS = {
    "project_only": None,
    "normalized_duplicates": None,
    "normalized_plus_near_095": 0.95,
    "normalized_plus_near_090": 0.90,
    "normalized_plus_near_085": 0.85
}

REPORT = []
SAVED = []

PARTITION_RESULTS = []
LABEL_RESULTS = []
DEFECT_RESULTS = []
LEAKAGE_RESULTS = []
ASSIGNMENTS = []
REFERENCE_PROFILES = []


def log(message=""):
    print(message)
    REPORT.append(str(message))


def read_csv(path):
    return pd.read_csv(
        path,
        dtype=str,
        encoding="utf-8",
        keep_default_na=False,
        na_filter=False
    )


def split_labels(value):
    return frozenset(
        token.strip()
        for token in value.split(";")
        if token.strip()
    )


def save_table(filename, records):

    path = TABLE_DIR / filename

    table = (
        records
        if isinstance(records, pd.DataFrame)
        else pd.DataFrame(records)
    )

    table.to_csv(path, index=False, encoding="utf-8")

    SAVED.append(path)


def save_figure(fig, filename):

    path = FIGURE_DIR / filename

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")

    plt.close(fig)

    SAVED.append(path)


log("=" * 80)
log("12 | PROJECT-DISJOINT PARTITION FEASIBILITY")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. DATASET PROVENANCE
# ============================================================

manifest = json.loads(
    MANIFEST.read_text(encoding="utf-8")
)

actual_hash = hashlib.sha256(
    DATASET.read_bytes()
).hexdigest()

if actual_hash != manifest["candidate_sha256"]:
    raise ValueError("Dataset checksum verification failed.")

df = read_csv(DATASET)

group_table = read_csv(GROUPS)
duplicate_table = read_csv(DUPLICATES)
near_pairs = read_csv(NEAR_PAIRS)
taxonomy = read_csv(TAXONOMY)

assert len(df) == 3650
assert df["requirementID"].is_unique
assert df["projectID"].nunique() == 88

log("\n1. DATASET PROVENANCE")
log("-" * 80)

log(f"Records : {len(df)}")
log(f"Projects: {df['projectID'].nunique()}")
log("Provenance checksum: PASS")

# ============================================================
# 2. ANALYTICAL POPULATIONS
# ============================================================

quality_columns = [
    "isConforming",
    "isAtomic",
    "isAmbiguous"
]

df["quality_assessed"] = df[quality_columns].isin(
    ["0", "1"]
).all(axis=1)

df["pilot"] = df["pilotFlag"].eq("1")

df["product_quality"] = (
    df["subCharacteristic"].str.strip().ne("")
)

df["non_conformance"] = np.where(
    df["quality_assessed"],
    df["isConforming"].eq("0").astype(int),
    np.nan
)

df["non_singularity"] = np.where(
    df["quality_assessed"],
    df["isAtomic"].eq("0").astype(int),
    np.nan
)

df["ambiguity"] = np.where(
    df["quality_assessed"],
    df["isAmbiguous"].eq("1").astype(int),
    np.nan
)

DEFECTS = [
    "non_conformance",
    "non_singularity",
    "ambiguity"
]

POPULATIONS = {
    "all_entries":
        pd.Series(True, index=df.index),

    "quality_assessed":
        df["quality_assessed"],

    "quality_assessed_nonpilot":
        df["quality_assessed"] & ~df["pilot"],

    "product_quality":
        df["product_quality"],

    "product_quality_nonpilot":
        df["product_quality"] & ~df["pilot"]
}

FAMILIES = [
    "_OriginalClass_",
    "requirementType",
    "constraintCategory",
    "characteristic",
    "subCharacteristic"
]

PARSED = {
    family: df[family].apply(split_labels)
    for family in FAMILIES
}

LABEL_UNIVERSES = {
    family: sorted(set().union(*PARSED[family]))
    for family in FAMILIES
}

# Preserve the documented zero-support child.

LABEL_UNIVERSES["subCharacteristic"] = sorted(
    set(LABEL_UNIVERSES["subCharacteristic"])
    | set(taxonomy["child"])
)

log("\n2. ANALYTICAL POPULATIONS")
log("-" * 80)

for name, mask in POPULATIONS.items():

    subset = df.loc[mask]

    log(
        f"{name:35s} | "
        f"records={len(subset):4d} | "
        f"projects={subset['projectID'].nunique():2d}"
    )

# ============================================================
# 3. REFERENCE DUPLICATE GROUPS
# ============================================================

normalized_duplicates = duplicate_table.loc[
    duplicate_table["mode"].eq("normalized")
].copy()

duplicate_id_groups = [
    set(group["requirementID"])
    for _, group in normalized_duplicates.groupby("group_id")
]

near_pairs["cosine_similarity"] = pd.to_numeric(
    near_pairs["cosine_similarity"],
    errors="raise"
)

near_pairs = near_pairs.loc[
    near_pairs["cross_project"].str.lower().eq("true")
].copy()

dataset_ids = set(df["requirementID"])

for members in duplicate_id_groups:
    assert members.issubset(dataset_ids)

assert set(
    near_pairs["requirementID_a"]
).issubset(dataset_ids)

assert set(
    near_pairs["requirementID_b"]
).issubset(dataset_ids)

log("\n3. DUPLICATE REFERENCE DATA")
log("-" * 80)

log(
    f"Normalized duplicate groups: "
    f"{len(duplicate_id_groups)}"
)

log(
    f"Cross-project near-duplicate pairs: "
    f"{len(near_pairs)}"
)

# ============================================================
# 4. PARTITION GENERATION
# ============================================================

log("\n4. PARTITION GENERATION")
log("-" * 80)

# No classification or defect labels are used
# to construct these candidate partitions.
#
# Outer folds define test populations.
# Inner group splitting separates training
# and calibration populations.
#
# All populations inherit the same assignments.

for scenario, threshold in SCENARIOS.items():

    mapping = group_table.loc[
        group_table["scenario"].eq(scenario)
    ].copy()

    assert mapping["projectID"].is_unique
    assert set(mapping["projectID"]) == set(df["projectID"])

    groups = df["projectID"].map(
        mapping.set_index("projectID")["leakage_group"]
    )

    assert groups.notna().all()

    for n_folds in FOLD_OPTIONS:

        outer = GroupKFold(n_splits=n_folds)

        outer_test_ids = []

        log(
            f"\nScenario: {scenario} | "
            f"Outer folds: {n_folds}"
        )

        for fold, (development_idx, test_idx) in enumerate(
            outer.split(df, groups=groups),
            start=1
        ):

            development_groups = groups.iloc[
                development_idx
            ]

            inner = GroupShuffleSplit(
                n_splits=1,
                test_size=CALIBRATION_FRACTION,
                random_state=SEED + fold
            )

            train_local, calibration_local = next(
                inner.split(
                    development_idx,
                    groups=development_groups
                )
            )

            train_idx = development_idx[train_local]

            calibration_idx = development_idx[
                calibration_local
            ]

            partitions = {
                "train": train_idx,
                "calibration": calibration_idx,
                "test": test_idx
            }

            partition_name = pd.Series(
                "", index=df.index
            )

            for name, indices in partitions.items():
                partition_name.iloc[indices] = name

            assert partition_name.ne("").all()

            assert (
                len(train_idx)
                + len(calibration_idx)
                + len(test_idx)
                == len(df)
            )

            # Verify group and project disjointness.

            group_sets = {
                name: set(groups.iloc[indices])
                for name, indices in partitions.items()
            }

            project_sets = {
                name: set(df.iloc[indices]["projectID"])
                for name, indices in partitions.items()
            }

            for a, b in [
                ("train", "calibration"),
                ("train", "test"),
                ("calibration", "test")
            ]:

                assert not group_sets[a] & group_sets[b]
                assert not project_sets[a] & project_sets[b]

            outer_test_ids.extend(
                df.iloc[test_idx]["requirementID"].tolist()
            )

            assignment = pd.DataFrame({
                "scenario": scenario,
                "outer_folds": n_folds,
                "fold": fold,
                "requirementID": df["requirementID"],
                "projectID": df["projectID"],
                "leakage_group": groups,
                "partition": partition_name
            })

            ASSIGNMENTS.append(assignment)

            log(
                f"  Fold {fold} | "
                f"Train={len(train_idx):4d} | "
                f"Calibration={len(calibration_idx):4d} | "
                f"Test={len(test_idx):4d}"
            )

            # =================================================
            # 5. LEAKAGE VERIFICATION
            # =================================================

            id_partition = dict(zip(
                df["requirementID"],
                partition_name
            ))

            duplicate_violations = sum(
                len({
                    id_partition[item]
                    for item in members
                }) > 1
                for members in duplicate_id_groups
            )

            near_violations = {}

            for similarity in [0.85, 0.90, 0.95, 0.98]:

                candidates = near_pairs.loc[
                    near_pairs["cosine_similarity"]
                    .ge(similarity - 1e-10)
                ]

                violations = sum(
                    id_partition[a] != id_partition[b]
                    for a, b in zip(
                        candidates["requirementID_a"],
                        candidates["requirementID_b"]
                    )
                )

                near_violations[similarity] = violations

            if scenario != "project_only":
                assert duplicate_violations == 0

            if threshold is not None:
                assert near_violations[threshold] == 0

            LEAKAGE_RESULTS.append({
                "scenario": scenario,
                "outer_folds": n_folds,
                "fold": fold,
                "project_overlap": 0,
                "component_overlap": 0,
                "normalized_duplicate_violations":
                    duplicate_violations,
                **{
                    f"near_duplicate_violations_{t:.2f}": v
                    for t, v in near_violations.items()
                }
            })

            # =================================================
            # 6. POPULATION-LEVEL PARTITION SUPPORT
            # =================================================

            for population, population_mask in POPULATIONS.items():

                masks = {
                    name: (
                        population_mask
                        & partition_name.eq(name)
                    )
                    for name in partitions
                }

                for name, mask in masks.items():

                    subset = df.loc[mask]

                    PARTITION_RESULTS.append({
                        "scenario": scenario,
                        "outer_folds": n_folds,
                        "fold": fold,
                        "population": population,
                        "partition": name,
                        "records": len(subset),
                        "projects": subset["projectID"].nunique(),
                        "components": groups.loc[mask].nunique(),
                        "pilot_records": int(subset["pilot"].sum()),
                        "quality_assessed_records": int(
                            subset["quality_assessed"].sum()
                        )
                    })

                # =============================================
                # 7. CLASSIFICATION SUPPORT
                # =============================================

                for family in FAMILIES:

                    parsed = PARSED[family]

                    applicable = parsed.apply(bool)

                    for label in LABEL_UNIVERSES[family]:

                        positive = parsed.apply(
                            lambda values: label in values
                        )

                        record = {
                            "scenario": scenario,
                            "outer_folds": n_folds,
                            "fold": fold,
                            "population": population,
                            "family": family,
                            "label": label,
                            "population_support": int(
                                (population_mask & positive).sum()
                            )
                        }

                        for name, mask in masks.items():

                            pos = mask & applicable & positive

                            neg = (
                                mask
                                & applicable
                                & ~positive
                            )

                            record[f"{name}_positive"] = int(
                                pos.sum()
                            )

                            record[f"{name}_negative"] = int(
                                neg.sum()
                            )

                            record[f"{name}_positive_projects"] = (
                                df.loc[pos, "projectID"].nunique()
                            )

                            record[f"{name}_positive_components"] = (
                                groups.loc[pos].nunique()
                            )

                        record["test_label_unseen_in_train"] = (
                            record["test_positive"] > 0
                            and record["train_positive"] == 0
                        )

                        record["all_partitions_have_positive"] = (
                            all(
                                record[f"{name}_positive"] > 0
                                for name in partitions
                            )
                        )

                        record["all_partitions_have_both_classes"] = (
                            all(
                                record[f"{name}_positive"] > 0
                                and record[f"{name}_negative"] > 0
                                for name in partitions
                            )
                        )

                        LABEL_RESULTS.append(record)

                # =============================================
                # 8. SPECIFICATION DEFECT SUPPORT
                # =============================================

                for defect in DEFECTS:

                    record = {
                        "scenario": scenario,
                        "outer_folds": n_folds,
                        "fold": fold,
                        "population": population,
                        "defect": defect
                    }

                    for name, mask in masks.items():

                        valid = mask & df["quality_assessed"]

                        positive = valid & df[defect].eq(1)
                        negative = valid & df[defect].eq(0)

                        record[f"{name}_positive"] = int(
                            positive.sum()
                        )

                        record[f"{name}_negative"] = int(
                            negative.sum()
                        )

                        record[f"{name}_positive_projects"] = (
                            df.loc[positive, "projectID"].nunique()
                        )

                        record[f"{name}_negative_projects"] = (
                            df.loc[negative, "projectID"].nunique()
                        )

                    record["all_partitions_have_both_classes"] = (
                        all(
                            record[f"{name}_positive"] > 0
                            and record[f"{name}_negative"] > 0
                            for name in partitions
                        )
                    )

                    DEFECT_RESULTS.append(record)

        # Every entry must appear in exactly one
        # outer test fold per scenario and design.

        assert Counter(outer_test_ids) == Counter(
            df["requirementID"]
        )

log("\nOuter test coverage validation: PASS")
log("Project-disjoint validation: PASS")
log("Scenario-specific leakage validation: PASS")

# ============================================================
# 9. PARTITION FEASIBILITY SUMMARY
# ============================================================

log("\n5. PARTITION FEASIBILITY SUMMARY")
log("-" * 80)

partition_df = pd.DataFrame(PARTITION_RESULTS)
label_df = pd.DataFrame(LABEL_RESULTS)
defect_df = pd.DataFrame(DEFECT_RESULTS)
leakage_df = pd.DataFrame(LEAKAGE_RESULTS)

assignment_df = pd.concat(
    ASSIGNMENTS,
    ignore_index=True
)

TARGET_POPULATION = "product_quality_nonpilot"

summary_results = []

for scenario in SCENARIOS:

    for n_folds in FOLD_OPTIONS:

        partition_subset = partition_df.loc[
            partition_df["scenario"].eq(scenario)
            & partition_df["outer_folds"].eq(n_folds)
            & partition_df["population"].eq(TARGET_POPULATION)
        ]

        label_subset = label_df.loc[
            label_df["scenario"].eq(scenario)
            & label_df["outer_folds"].eq(n_folds)
            & label_df["population"].eq(TARGET_POPULATION)
            & label_df["family"].eq("subCharacteristic")
            & label_df["population_support"].gt(0)
        ]

        defect_subset = defect_df.loc[
            defect_df["scenario"].eq(scenario)
            & defect_df["outer_folds"].eq(n_folds)
            & defect_df["population"].eq(TARGET_POPULATION)
        ]

        leak_subset = leakage_df.loc[
            leakage_df["scenario"].eq(scenario)
            & leakage_df["outer_folds"].eq(n_folds)
        ]

        per_label = label_subset.groupby("label").agg(
            all_folds_positive=(
                "all_partitions_have_positive", "all"
            ),
            all_folds_both_classes=(
                "all_partitions_have_both_classes", "all"
            ),
            unseen_in_train_events=(
                "test_label_unseen_in_train", "sum"
            )
        )

        result = {
            "scenario": scenario,
            "outer_folds": n_folds,
            "population": TARGET_POPULATION,
            "active_child_labels": len(per_label),
            "child_labels_positive_in_every_partition": int(
                per_label["all_folds_positive"].sum()
            ),
            "child_labels_both_classes_every_partition": int(
                per_label["all_folds_both_classes"].sum()
            ),
            "child_labels_unseen_in_training_at_least_once": int(
                per_label["unseen_in_train_events"].gt(0).sum()
            ),
            "unseen_child_label_fold_events": int(
                per_label["unseen_in_train_events"].sum()
            ),
            "defect_fold_events_missing_class": int(
                (~defect_subset[
                    "all_partitions_have_both_classes"
                ]).sum()
            ),
            "normalized_duplicate_violations": int(
                leak_subset[
                    "normalized_duplicate_violations"
                ].sum()
            ),
            "near_095_violations": int(
                leak_subset[
                    "near_duplicate_violations_0.95"
                ].sum()
            ),
            "near_085_violations": int(
                leak_subset[
                    "near_duplicate_violations_0.85"
                ].sum()
            )
        }

        for partition in [
            "train", "calibration", "test"
        ]:

            subset = partition_subset.loc[
                partition_subset["partition"].eq(partition)
            ]

            result[f"min_{partition}_records"] = int(
                subset["records"].min()
            )

            result[f"max_{partition}_records"] = int(
                subset["records"].max()
            )

            result[f"min_{partition}_projects"] = int(
                subset["projects"].min()
            )

            result[f"min_{partition}_components"] = int(
                subset["components"].min()
            )

        summary_results.append(result)

summary_df = pd.DataFrame(summary_results)

log("\nNon-pilot product-quality population:")

log(
    summary_df[
        [
            "scenario",
            "outer_folds",
            "min_train_records",
            "min_calibration_records",
            "min_test_records",
            "min_calibration_components",
            "min_test_components"
        ]
    ].to_string(index=False)
)

log("\nFine-grained label coverage:")

log(
    summary_df[
        [
            "scenario",
            "outer_folds",
            "active_child_labels",
            "child_labels_positive_in_every_partition",
            "unseen_child_label_fold_events",
            "defect_fold_events_missing_class"
        ]
    ].to_string(index=False)
)

log("\nLeakage comparison:")

log(
    summary_df[
        [
            "scenario",
            "outer_folds",
            "normalized_duplicate_violations",
            "near_095_violations",
            "near_085_violations"
        ]
    ].to_string(index=False)
)

# ============================================================
# 10. DESCRIPTIVE MINIMUM SUPPORT THRESHOLDS
# ============================================================

log("\n6. MINIMUM LABEL SUPPORT SENSITIVITY")
log("-" * 80)

threshold_results = []

threshold_options = [
    (1, 1, 1),
    (10, 2, 2),
    (20, 5, 5),
    (30, 5, 10)
]

for (scenario, folds, population, family), group in (
    label_df.groupby([
        "scenario",
        "outer_folds",
        "population",
        "family"
    ])
):

    if population != TARGET_POPULATION:
        continue

    if family not in [
        "characteristic",
        "subCharacteristic"
    ]:
        continue

    group = group.loc[
        group["population_support"].gt(0)
    ].copy()

    for min_train, min_cal, min_test in threshold_options:

        passed = (
            group["train_positive"].ge(min_train)
            & group["calibration_positive"].ge(min_cal)
            & group["test_positive"].ge(min_test)
        )

        eligible = (
            group.assign(passed=passed)
            .groupby("label")["passed"]
            .all()
        )

        threshold_results.append({
            "scenario": scenario,
            "outer_folds": folds,
            "population": population,
            "family": family,
            "minimum_train_positive": min_train,
            "minimum_calibration_positive": min_cal,
            "minimum_test_positive": min_test,
            "active_labels": len(eligible),
            "eligible_labels_in_every_fold": int(
                eligible.sum()
            ),
            "eligible_label_names": "; ".join(
                eligible[eligible].index
            )
        })

threshold_df = pd.DataFrame(threshold_results)

log(
    threshold_df.loc[
        threshold_df["scenario"].eq(
            "normalized_plus_near_095"
        ),
        [
            "outer_folds",
            "family",
            "minimum_train_positive",
            "minimum_calibration_positive",
            "minimum_test_positive",
            "eligible_labels_in_every_fold"
        ]
    ].to_string(index=False)
)

# ============================================================
# 11. AUTHORS' REFERENCE PARTITION INSPECTION
# ============================================================

log("\n7. AUTHORS' REFERENCE PARTITION ARTIFACTS")
log("-" * 80)

reference_members = [
    "outputs/leakage_controlled_sensitivity/"
    "leakage_groups.csv",

    "outputs/leakage_controlled_sensitivity/"
    "leakage_controlled_fold_assignments.csv",

    "outputs/leakage_controlled_sensitivity/"
    "leakage_controlled_fold_diagnostics.csv"
]

with zipfile.ZipFile(ARCHIVE) as archive:

    for member_path in reference_members:

        matches = [
            item
            for item in archive.infolist()
            if item.filename == member_path
        ]

        if not matches:

            log(f"Missing reference artifact: {member_path}")
            continue

        copies = [archive.read(item) for item in matches]

        hashes = {
            hashlib.sha256(data).hexdigest()
            for data in copies
        }

        if len(hashes) != 1:

            log(f"Conflicting reference artifact: {member_path}")
            continue

        table = pd.read_csv(
            BytesIO(copies[0]),
            encoding="utf-8-sig",
            dtype=str,
            keep_default_na=False
        )

        log(f"\nReference: {Path(member_path).name}")
        log(f"Rows: {len(table)}")
        log(f"Columns: {list(table.columns)}")

        for column in table.columns:

            unique_count = table[column].nunique()

            REFERENCE_PROFILES.append({
                "member_path": member_path,
                "sha256": next(iter(hashes)),
                "column": column,
                "records": len(table),
                "unique_values": unique_count,
                "blank_values": int(table[column].eq("").sum())
            })

            if unique_count <= 10:
                log(
                    f"  {column}: "
                    f"{table[column].value_counts().to_dict()}"
                )

        save_table(
            f"12_reference_{Path(member_path).name}",
            table
        )

log(
    "\nReference artifacts inspected, "
    "but equivalence to our partitions is not established."
)

# ============================================================
# 12. FIGURES
# ============================================================

log("\n8. GENERATE FIGURES")
log("-" * 80)

plot = summary_df.copy()

plot["design"] = (
    plot["scenario"]
    + " / "
    + plot["outer_folds"].astype(str)
    + " folds"
)

fig, ax = plt.subplots(figsize=(12, 7))

bars = ax.barh(
    plot["design"],
    plot["child_labels_positive_in_every_partition"]
)

ax.bar_label(bars, padding=4)

ax.set_xlim(0, 42)
ax.set_xlabel("Supported child labels")
ax.set_title(
    "12 | Fine-grained coverage across all partitions"
)

save_figure(
    fig,
    "12_finegrained_partition_coverage.png"
)

fig, ax = plt.subplots(figsize=(12, 7))

positions = np.arange(len(plot))
width = 0.35

ax.barh(
    positions - width / 2,
    plot["min_calibration_components"],
    width,
    label="Calibration"
)

ax.barh(
    positions + width / 2,
    plot["min_test_components"],
    width,
    label="Test"
)

ax.set_yticks(positions)
ax.set_yticklabels(plot["design"])

ax.set_xlabel("Minimum represented leakage components")
ax.set_title("12 | Independent grouping support")
ax.legend()

save_figure(
    fig,
    "12_calibration_test_component_support.png"
)

# ============================================================
# 13. SAVE OUTPUTS
# ============================================================

tables = {
    "12_candidate_partition_assignments.csv":
        assignment_df,

    "12_partition_population_support.csv":
        partition_df,

    "12_partition_label_support.csv":
        label_df,

    "12_partition_defect_support.csv":
        defect_df,

    "12_partition_leakage_checks.csv":
        leakage_df,

    "12_partition_feasibility_summary.csv":
        summary_df,

    "12_minimum_support_sensitivity.csv":
        threshold_df,

    "12_reference_partition_profiles.csv":
        REFERENCE_PROFILES
}

for filename, records in tables.items():
    save_table(filename, records)

# ============================================================
# 14. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("12 | FINAL PARTITION FEASIBILITY SUMMARY")
log("=" * 80)

log(f"Grouping scenarios          : {len(SCENARIOS)}")
log(f"Fold designs per scenario   : {len(FOLD_OPTIONS)}")
log(f"Total candidate outer folds : {len(SCENARIOS) * sum(FOLD_OPTIONS)}")
log(f"Partition assignments       : {len(assignment_df)}")
log(f"Population support events   : {len(partition_df)}")
log(f"Label support events        : {len(label_df)}")
log(f"Defect support events       : {len(defect_df)}")

log("\nProject overlap              : NONE")
log("Outer test coverage          : PASS")
log("Scenario leakage checks      : PASS")
log("Reference partition identity : UNVERIFIED")
log("Final partition selection    : PENDING")
log("Statistical power assessment : PENDING")
log("Model training               : NO")
log("Dataset modified             : NO")
log("Records removed              : 0")
log("Modeling approval            : PENDING")

log("\nINTERPRETATION LIMITATIONS")

log(
    "Candidate partitions are exploratory and "
    "must not be selected using model test performance."
)

log(
    "Minimum support thresholds are descriptive, "
    "not statistical power guarantees."
)

log(
    "Leakage components control detected text overlap "
    "but do not prove statistical independence."
)

log(
    "Calibration partitions are feasibility candidates, "
    "not finalized calibration protocols."
)

report_path = (
    REPORT_DIR / "12_partition_feasibility_report.txt"
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED + [report_path]:
    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("12 | PARTITION FEASIBILITY ANALYSIS COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)

