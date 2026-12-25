from pathlib import Path
from datetime import datetime
from collections import Counter
from itertools import combinations

import hashlib
import json

import pandas as pd
import numpy as np

from sklearn.model_selection import GroupKFold

# ============================================================
# DSHC RESEARCH
# PHASE 3 | DATASET PREPARATION
# 06 | NESTED VALIDATION AND CROSS-FITTING
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

EXP = ROOT / "dataset/exploration/outputs"
PREP = ROOT / "dataset/preparation/outputs"

REPORT_DIR = PREP / "reports"
TABLE_DIR = PREP / "tables"
VALIDATED_DIR = PREP / "validated"
SPLIT_DIR = PREP / "splits"

SOURCE = EXP / "validated/Promise++_utf8_candidate.csv"

OUTER_FOLDS = 3
CROSSFIT_FOLDS = 3
TUNING_FOLDS = 3

REPORT = []
SAVED = []

CROSSFIT_ASSIGNMENTS = []
TUNING_ASSIGNMENTS = []
REFIT_TUNING_ASSIGNMENTS = []

PARTITION_PROFILES = []
LABEL_SUPPORT = []
DEFECT_SUPPORT = []
LEAKAGE_CHECKS = []
COVERAGE_CHECKS = []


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


def save_csv(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    data.to_csv(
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


log("=" * 80)
log("DSHC RESEARCH")
log("PHASE 3 | DATASET PREPARATION")
log("06 | NESTED VALIDATION AND CROSS-FITTING")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. INHERITED ARTIFACT INTEGRITY
# ============================================================

log("\n1. INHERITED ARTIFACT INTEGRITY")
log("-" * 80)

manifest_specs = [
    (
        "00_phase3_initialization_manifest.json",
        "source_inventory"
    ),
    (
        "02_research_population_manifest.json",
        "exported_artifacts"
    ),
    (
        "03_hierarchical_target_encoding_manifest.json",
        "exported_artifacts"
    ),
    (
        "04_duplicate_conflict_handling_manifest.json",
        "exported_artifacts"
    ),
    (
        "05_leakage_controlled_partition_manifest.json",
        "exported_artifacts"
    )
]

source_hash = sha256(SOURCE)

verified_artifacts = set()

for filename, artifact_key in manifest_specs:

    manifest = read_json(
        VALIDATED_DIR / filename
    )

    assert manifest[
        "source_dataset_sha256"
    ] == source_hash

    for artifact in manifest[artifact_key]:

        path = ROOT / artifact["path"]

        if sha256(path) != artifact["sha256"]:

            raise ValueError(
                f"Inherited artifact changed: {path}"
            )

        verified_artifacts.add(
            str(path.relative_to(ROOT))
        )

outer_manifest = read_json(
    VALIDATED_DIR /
    "05_leakage_controlled_partition_manifest.json"
)

assert outer_manifest[
    "candidate_outer_partitions_validated"
] is True

assert outer_manifest[
    "outer_folds"
] == OUTER_FOLDS

log(f"Verified artifacts: {len(verified_artifacts)}")
log("Inherited artifact integrity: PASS")
log("Dataset checksum: PASS")

# ============================================================
# 2. LOAD RESEARCH DATA
# ============================================================

log("\n2. LOAD RESEARCH POPULATIONS")
log("-" * 80)

source = read_csv(SOURCE)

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

outer = read_csv(
    SPLIT_DIR /
    "05_outer_partition_assignments.csv"
)

outer["fold"] = pd.to_numeric(
    outer["fold"],
    errors="raise"
).astype(int)

assert len(source) == 3650
assert len(outer) == 10950

assert not outer.duplicated(
    ["fold", "requirementID"]
).any()

POPULATIONS = {
    "full_corpus": source,
    "primary": primary,
    "alternative_defect": alternative,
    "pilot_inclusive": pilot_inclusive
}

EXPECTED_COUNTS = {
    "full_corpus": 3650,
    "primary": 1726,
    "alternative_defect": 3281,
    "pilot_inclusive": 1861
}

POPULATION_IDS = {}

for name, data in POPULATIONS.items():

    assert len(data) == EXPECTED_COUNTS[name]
    assert data["requirementID"].is_unique

    POPULATION_IDS[name] = set(
        data["requirementID"]
    )

    log(
        f"{name:25s} | "
        f"Records={len(data):4d} | "
        f"Projects={data['projectID'].nunique()}"
    )

assert POPULATION_IDS["primary"].issubset(
    POPULATION_IDS["alternative_defect"]
)

assert POPULATION_IDS["primary"].issubset(
    POPULATION_IDS["pilot_inclusive"]
)

taxonomy = read_json(
    VALIDATED_DIR /
    "03_hierarchical_taxonomy.json"
)

TARGET_COLUMNS = (
    taxonomy["parent_target_columns"]
    + taxonomy["child_target_columns"]
)

DEFECT_COLUMNS = [
    "non_conformance",
    "non_singularity",
    "ambiguity_cue_present"
]

CLASSIFICATION_TARGETS = {
    "primary": read_csv(
        VALIDATED_DIR /
        "03_primary_hierarchical_targets.csv"
    ),

    "pilot_inclusive": read_csv(
        VALIDATED_DIR /
        "03_pilot_inclusive_hierarchical_targets.csv"
    )
}

DEFECT_TARGETS = {
    "primary": read_csv(
        VALIDATED_DIR /
        "03_primary_provisional_defect_targets.csv"
    ),

    "alternative_defect": read_csv(
        VALIDATED_DIR /
        "03_alternative_defect_provisional_defect_targets.csv"
    ),

    "pilot_inclusive": read_csv(
        VALIDATED_DIR /
        "03_pilot_inclusive_provisional_defect_targets.csv"
    )
}

for collection, columns in [
    (CLASSIFICATION_TARGETS, TARGET_COLUMNS),
    (DEFECT_TARGETS, DEFECT_COLUMNS)
]:

    for name, targets in collection.items():

        assert targets["requirementID"].is_unique

        assert set(
            targets["requirementID"]
        ) == POPULATION_IDS[name]

        assert targets[columns].isin(
            ["0", "1"]
        ).all().all()

log("Target alignment: PASS")

# ============================================================
# 3. GROUPED SPLIT UTILITIES
# ============================================================

def grouped_splits(data, n_splits):

    data = data.reset_index(drop=True)

    assert data["requirementID"].is_unique

    assert data[
        "leakage_group"
    ].nunique() >= n_splits

    splitter = GroupKFold(
        n_splits=n_splits
    )

    for number, (fit_idx, holdout_idx) in enumerate(
        splitter.split(
            data,
            groups=data["leakage_group"]
        ),
        start=1
    ):

        fit = data.iloc[fit_idx].copy()
        holdout = data.iloc[holdout_idx].copy()

        yield number, fit, holdout


def verify_disjoint(
    named_partitions,
    expected_ids=None
):

    fields = [
        "requirementID",
        "projectID",
        "leakage_group"
    ]

    for a, b in combinations(
        named_partitions, 2
    ):

        for field in fields:

            overlap = (
                set(named_partitions[a][field])
                & set(named_partitions[b][field])
            )

            if overlap:

                raise ValueError(
                    f"{a}/{b} overlap in {field}: "
                    f"{sorted(overlap)}"
                )

    if expected_ids is not None:

        observed = set().union(*[
            set(data["requirementID"])
            for data in named_partitions.values()
        ])

        assert observed == expected_ids


def make_assignment(
    partitions,
    outer_fold,
    stage,
    crossfit_fold=0,
    tuning_fold=0
):

    frames = []

    for role, data in partitions.items():

        frame = data[
            [
                "requirementID",
                "projectID",
                "leakage_group"
            ]
        ].copy()

        frame.insert(
            0, "outer_fold", outer_fold
        )

        frame["stage"] = stage
        frame["crossfit_fold"] = crossfit_fold
        frame["tuning_fold"] = tuning_fold
        frame["role"] = role

        frames.append(frame)

    return pd.concat(
        frames,
        ignore_index=True
    )


def profile_partition(
    assignment,
    stage,
    outer_fold,
    crossfit_fold=0,
    tuning_fold=0
):

    for population, ids in POPULATION_IDS.items():

        for role in assignment["role"].unique():

            subset = assignment.loc[
                assignment["role"].eq(role)
                & assignment["requirementID"].isin(ids)
            ]

            PARTITION_PROFILES.append({
                "stage": stage,
                "outer_fold": outer_fold,
                "crossfit_fold": crossfit_fold,
                "tuning_fold": tuning_fold,
                "population": population,
                "role": role,
                "records": len(subset),
                "projects": subset["projectID"].nunique(),
                "components": subset[
                    "leakage_group"
                ].nunique()
            })


def audit_target_support(
    assignment,
    stage,
    outer_fold,
    crossfit_fold=0,
    tuning_fold=0
):

    for target_type, collection, columns, output in [
        (
            "classification",
            CLASSIFICATION_TARGETS,
            TARGET_COLUMNS,
            LABEL_SUPPORT
        ),
        (
            "defect",
            DEFECT_TARGETS,
            DEFECT_COLUMNS,
            DEFECT_SUPPORT
        )
    ]:

        for population, targets in collection.items():

            aligned = assignment.merge(
                targets,
                on=["requirementID", "projectID"],
                validate="one_to_one",
                how="inner"
            )

            for role in assignment["role"].unique():

                subset = aligned.loc[
                    aligned["role"].eq(role)
                ]

                for column in columns:

                    positive = subset[column].eq("1")
                    negative = subset[column].eq("0")

                    output.append({
                        "stage": stage,
                        "outer_fold": outer_fold,
                        "crossfit_fold": crossfit_fold,
                        "tuning_fold": tuning_fold,
                        "population": population,
                        "target_type": target_type,
                        "target": column,
                        "role": role,
                        "records": len(subset),
                        "positive_records": int(
                            positive.sum()
                        ),
                        "negative_records": int(
                            negative.sum()
                        ),
                        "positive_components": subset.loc[
                            positive, "leakage_group"
                        ].nunique(),
                        "negative_components": subset.loc[
                            negative, "leakage_group"
                        ].nunique(),
                        "both_classes_available": bool(
                            positive.any()
                            and negative.any()
                        )
                    })


# ============================================================
# 4. OUTER DEVELOPMENT RECONCILIATION
# ============================================================

log("\n3. OUTER DEVELOPMENT BOUNDARIES")
log("-" * 80)

EXPECTED_DEVELOPMENT = {
    1: 860,
    2: 934,
    3: 779
}

for outer_fold in range(1, OUTER_FOLDS + 1):

    outer_data = outer.loc[
        outer["fold"].eq(outer_fold)
    ].copy()

    development = outer_data.loc[
        outer_data["partition"].eq("train")
    ].reset_index(drop=True)

    calibration = outer_data.loc[
        outer_data["partition"].eq("calibration")
    ].reset_index(drop=True)

    test = outer_data.loc[
        outer_data["partition"].eq("test")
    ].reset_index(drop=True)

    verify_disjoint(
        {
            "development": development,
            "calibration": calibration,
            "test": test
        },
        expected_ids=POPULATION_IDS["full_corpus"]
    )

    development_ids = set(
        development["requirementID"]
    )

    primary_development_ids = (
        development_ids
        & POPULATION_IDS["primary"]
    )

    assert len(primary_development_ids) == (
        EXPECTED_DEVELOPMENT[outer_fold]
    )

    log(f"\nOUTER FOLD {outer_fold}")

    log(
        f"Development records: {len(development)}"
    )

    log(
        "Development components: "
        f"{development['leakage_group'].nunique()}"
    )

    log(
        "Primary development records: "
        f"{len(primary_development_ids)}"
    )

    log("Outer boundaries: PASS")

    # ========================================================
    # 5. CROSS-FITTING CONSTRUCTION
    # ========================================================

    oof_ids = []
    oof_group_ids = []

    log("\nCross-fitting partitions:")

    for crossfit_fold, crossfit_fit, crossfit_holdout in (
        grouped_splits(
            development,
            CROSSFIT_FOLDS
        )
    ):

        verify_disjoint(
            {
                "crossfit_fit": crossfit_fit,
                "crossfit_holdout": crossfit_holdout,
                "calibration": calibration,
                "outer_test": test
            },
            expected_ids=POPULATION_IDS["full_corpus"]
        )

        crossfit_fit_ids = set(
            crossfit_fit["requirementID"]
        )

        oof_ids.extend(
            crossfit_holdout["requirementID"]
        )

        oof_group_ids.extend(
            crossfit_holdout[
                "leakage_group"
            ].unique()
        )

        assignment = make_assignment(
            {
                "crossfit_fit": crossfit_fit,
                "crossfit_holdout": crossfit_holdout
            },
            outer_fold=outer_fold,
            stage="crossfit",
            crossfit_fold=crossfit_fold
        )

        CROSSFIT_ASSIGNMENTS.append(
            assignment
        )

        profile_partition(
            assignment,
            stage="crossfit",
            outer_fold=outer_fold,
            crossfit_fold=crossfit_fold
        )

        audit_target_support(
            assignment,
            stage="crossfit",
            outer_fold=outer_fold,
            crossfit_fold=crossfit_fold
        )

        LEAKAGE_CHECKS.append({
            "stage": "crossfit",
            "outer_fold": outer_fold,
            "crossfit_fold": crossfit_fold,
            "tuning_fold": 0,
            "record_overlap": 0,
            "project_overlap": 0,
            "component_overlap": 0,
            "reserved_calibration_excluded": True,
            "outer_test_excluded": True,
            "crossfit_holdout_excluded_from_fit": True
        })

        primary_fit = len(
            crossfit_fit_ids
            & POPULATION_IDS["primary"]
        )

        primary_holdout = len(
            set(crossfit_holdout["requirementID"])
            & POPULATION_IDS["primary"]
        )

        log(
            f"  Crossfit {crossfit_fold} | "
            f"Primary fit={primary_fit:4d} | "
            f"Primary OOF={primary_holdout:4d}"
        )

        # ====================================================
        # 6. NESTED BASE MODEL HYPERPARAMETER TUNING
        # ====================================================

        # Tune the base models only inside the
        # crossfit-fit population.
        #
        # The crossfit holdout must not influence
        # feature fitting, hyperparameter selection,
        # early stopping or threshold selection.

        tuning_validation_ids = []

        for tuning_fold, tuning_fit, tuning_validation in (
            grouped_splits(
                crossfit_fit,
                TUNING_FOLDS
            )
        ):

            verify_disjoint(
                {
                    "tuning_fit": tuning_fit,
                    "tuning_validation": tuning_validation,
                    "crossfit_holdout": crossfit_holdout,
                    "calibration": calibration,
                    "outer_test": test
                },
                expected_ids=POPULATION_IDS["full_corpus"]
            )

            tuning_validation_ids.extend(
                tuning_validation["requirementID"]
            )

            tuning_assignment = make_assignment(
                {
                    "tuning_fit": tuning_fit,
                    "tuning_validation": tuning_validation
                },
                outer_fold=outer_fold,
                stage="nested_base_tuning",
                crossfit_fold=crossfit_fold,
                tuning_fold=tuning_fold
            )

            TUNING_ASSIGNMENTS.append(
                tuning_assignment
            )

            profile_partition(
                tuning_assignment,
                stage="nested_base_tuning",
                outer_fold=outer_fold,
                crossfit_fold=crossfit_fold,
                tuning_fold=tuning_fold
            )

            audit_target_support(
                tuning_assignment,
                stage="nested_base_tuning",
                outer_fold=outer_fold,
                crossfit_fold=crossfit_fold,
                tuning_fold=tuning_fold
            )

            LEAKAGE_CHECKS.append({
                "stage": "nested_base_tuning",
                "outer_fold": outer_fold,
                "crossfit_fold": crossfit_fold,
                "tuning_fold": tuning_fold,
                "record_overlap": 0,
                "project_overlap": 0,
                "component_overlap": 0,
                "reserved_calibration_excluded": True,
                "outer_test_excluded": True,
                "crossfit_holdout_excluded_from_fit": True
            })

            n_fit = len(
                set(tuning_fit["requirementID"])
                & POPULATION_IDS["primary"]
            )

            n_validation = len(
                set(tuning_validation["requirementID"])
                & POPULATION_IDS["primary"]
            )

            log(
                f"    Tuning {tuning_fold} | "
                f"Primary fit={n_fit:4d} | "
                f"Validation={n_validation:4d}"
            )

        assert Counter(
            tuning_validation_ids
        ) == Counter(
            crossfit_fit["requirementID"]
        )

    # ========================================================
    # 7. COMPLETE OUT-OF-FOLD COVERAGE
    # ========================================================

    assert Counter(oof_ids) == Counter(
        development["requirementID"]
    )

    assert Counter(oof_group_ids) == Counter(
        development[
            "leakage_group"
        ].unique()
    )

    for population, ids in POPULATION_IDS.items():

        expected = development_ids & ids

        observed = [
            item for item in oof_ids
            if item in ids
        ]

        assert Counter(observed) == Counter(
            expected
        )

        COVERAGE_CHECKS.append({
            "outer_fold": outer_fold,
            "population": population,
            "expected_oof_records": len(expected),
            "actual_oof_records": len(observed),
            "duplicate_oof_records": (
                len(observed) - len(set(observed))
            ),
            "missing_oof_records": len(
                expected - set(observed)
            ),
            "coverage_status": "PASS"
        })

    log("\nComplete development OOF coverage: PASS")

    # ========================================================
    # 8. FINAL BASE MODEL REFIT TUNING
    # ========================================================

    # After generating strictly held-out OOF predictions,
    # choose the final base model configuration using
    # only the complete outer development population.
    #
    # Then refit on all development records.
    # Calibration and test groups remain excluded.

    refit_validation_ids = []

    log("\nFinal base-model tuning partitions:")

    for tuning_fold, refit_fit, refit_validation in (
        grouped_splits(
            development,
            TUNING_FOLDS
        )
    ):

        verify_disjoint(
            {
                "refit_tuning_fit": refit_fit,
                "refit_tuning_validation": refit_validation,
                "calibration": calibration,
                "outer_test": test
            },
            expected_ids=POPULATION_IDS["full_corpus"]
        )

        refit_validation_ids.extend(
            refit_validation["requirementID"]
        )

        refit_assignment = make_assignment(
            {
                "refit_tuning_fit": refit_fit,
                "refit_tuning_validation": refit_validation
            },
            outer_fold=outer_fold,
            stage="final_base_refit_tuning",
            tuning_fold=tuning_fold
        )

        REFIT_TUNING_ASSIGNMENTS.append(
            refit_assignment
        )

        profile_partition(
            refit_assignment,
            stage="final_base_refit_tuning",
            outer_fold=outer_fold,
            tuning_fold=tuning_fold
        )

        audit_target_support(
            refit_assignment,
            stage="final_base_refit_tuning",
            outer_fold=outer_fold,
            tuning_fold=tuning_fold
        )

        LEAKAGE_CHECKS.append({
            "stage": "final_base_refit_tuning",
            "outer_fold": outer_fold,
            "crossfit_fold": 0,
            "tuning_fold": tuning_fold,
            "record_overlap": 0,
            "project_overlap": 0,
            "component_overlap": 0,
            "reserved_calibration_excluded": True,
            "outer_test_excluded": True,
            "crossfit_holdout_excluded_from_fit": None
        })

        log(
            f"  Refit tuning {tuning_fold} | "
            f"Full fit={len(refit_fit)} | "
            f"Full validation={len(refit_validation)}"
        )

    assert Counter(
        refit_validation_ids
    ) == Counter(
        development["requirementID"]
    )

    log("Final refit tuning coverage: PASS")

# ============================================================
# 9. COMBINE NESTED PARTITION ASSIGNMENTS
# ============================================================

log("\n4. COMBINE NESTED ASSIGNMENTS")
log("-" * 80)

crossfit_df = pd.concat(
    CROSSFIT_ASSIGNMENTS,
    ignore_index=True
)

tuning_df = pd.concat(
    TUNING_ASSIGNMENTS,
    ignore_index=True
)

refit_df = pd.concat(
    REFIT_TUNING_ASSIGNMENTS,
    ignore_index=True
)

profile_df = pd.DataFrame(
    PARTITION_PROFILES
)

label_df = pd.DataFrame(
    LABEL_SUPPORT
)

defect_df = pd.DataFrame(
    DEFECT_SUPPORT
)

leakage_df = pd.DataFrame(
    LEAKAGE_CHECKS
)

coverage_df = pd.DataFrame(
    COVERAGE_CHECKS
)

assert len(CROSSFIT_ASSIGNMENTS) == 9
assert len(TUNING_ASSIGNMENTS) == 27
assert len(REFIT_TUNING_ASSIGNMENTS) == 9

assert not crossfit_df.duplicated(
    [
        "outer_fold",
        "crossfit_fold",
        "requirementID"
    ]
).any()

assert not tuning_df.duplicated(
    [
        "outer_fold",
        "crossfit_fold",
        "tuning_fold",
        "requirementID"
    ]
).any()

assert not refit_df.duplicated(
    [
        "outer_fold",
        "tuning_fold",
        "requirementID"
    ]
).any()

log(
    f"Cross-fitting assignments: {len(crossfit_df)}"
)

log(
    f"Nested tuning assignments: {len(tuning_df)}"
)

log(
    f"Final refit assignments: {len(refit_df)}"
)

# ============================================================
# 10. PRIMARY CROSS-FITTING SUPPORT
# ============================================================

log("\n5. PRIMARY CROSS-FITTING SUPPORT")
log("-" * 80)

primary_profiles = profile_df.loc[
    profile_df["population"].eq("primary")
    & profile_df["stage"].eq("crossfit")
]

log(
    primary_profiles[
        [
            "outer_fold",
            "crossfit_fold",
            "role",
            "records",
            "projects",
            "components"
        ]
    ].to_string(index=False)
)

primary_oof = crossfit_df.loc[
    crossfit_df["role"].eq("crossfit_holdout")
    & crossfit_df["requirementID"].isin(
        POPULATION_IDS["primary"]
    )
].copy()

assert not primary_oof.duplicated(
    ["outer_fold", "requirementID"]
).any()

for fold, expected in EXPECTED_DEVELOPMENT.items():

    observed = int(
        primary_oof["outer_fold"].eq(fold).sum()
    )

    assert observed == expected

log(
    "\nPrimary OOF prediction slots: "
    f"{len(primary_oof)}"
)

assert len(primary_oof) == 2573

# ============================================================
# 11. LABEL SUPPORT AND TRAINING-ABSENT TARGETS
# ============================================================

log("\n6. NESTED CLASSIFICATION SUPPORT")
log("-" * 80)

primary_labels = label_df.loc[
    label_df["population"].eq("primary")
].copy()

fit_roles = {
    "crossfit": "crossfit_fit",
    "nested_base_tuning": "tuning_fit",
    "final_base_refit_tuning": "refit_tuning_fit"
}

holdout_roles = {
    "crossfit": "crossfit_holdout",
    "nested_base_tuning": "tuning_validation",
    "final_base_refit_tuning":
        "refit_tuning_validation"
}

merge_keys = [
    "stage",
    "outer_fold",
    "crossfit_fold",
    "tuning_fold",
    "population",
    "target"
]

unseen_results = []
training_support = []

for stage in fit_roles:

    subset = label_df.loc[
        label_df["stage"].eq(stage)
    ]

    fit_support = subset.loc[
        subset["role"].eq(fit_roles[stage])
    ].copy()

    holdout_support = subset.loc[
        subset["role"].eq(
            holdout_roles[stage]
        )
    ].copy()

    paired = fit_support.merge(
        holdout_support,
        on=merge_keys,
        suffixes=("_fit", "_holdout"),
        validate="one_to_one"
    )

    unseen = paired.loc[
        paired["positive_records_fit"].eq(0)
        & paired["positive_records_holdout"].gt(0)
    ]

    unseen_results.extend(
        unseen.to_dict("records")
    )

    training_support.extend(
        fit_support.to_dict("records")
    )

    primary_unseen = unseen.loc[
        unseen["population"].eq("primary")
    ]

    log(f"\nStage: {stage}")

    log(
        "Primary training-absent parent events: "
        f"{primary_unseen['target'].str.startswith('parent__').sum()}"
    )

    log(
        "Primary training-absent child events: "
        f"{primary_unseen['target'].str.startswith('child__').sum()}"
    )

unseen_df = pd.DataFrame(
    unseen_results
)

training_support_df = pd.DataFrame(
    training_support
)

log("\nAll unsupported target dimensions retained.")

# ============================================================
# 12. DEFECT SUPPORT VERIFICATION
# ============================================================

log("\n7. NESTED DEFECT TARGET SUPPORT")
log("-" * 80)

defect_summary = (
    defect_df.groupby(
        [
            "stage",
            "population",
            "target",
            "role"
        ],
        as_index=False
    )
    .agg(
        minimum_positive=(
            "positive_records", "min"
        ),
        minimum_negative=(
            "negative_records", "min"
        ),
        minimum_positive_components=(
            "positive_components", "min"
        ),
        minimum_negative_components=(
            "negative_components", "min"
        ),
        all_partitions_both_classes=(
            "both_classes_available", "all"
        )
    )
)

log(
    defect_summary.loc[
        defect_summary["population"].eq("primary")
    ].to_string(index=False)
)

missing_defect_classes = defect_df.loc[
    ~defect_df["both_classes_available"]
]

log(
    "\nDefect partition events missing a class: "
    f"{len(missing_defect_classes)}"
)

# Do not automatically regenerate splits if
# one or more target classes are missing.

if len(missing_defect_classes):

    log(
        "REVIEW REQUIRED: Defect support "
        "limitations must be addressed in the protocol."
    )

else:

    log("Nested defect class support: PASS")

# ============================================================
# 13. GLOBAL LEAKAGE VALIDATION
# ============================================================

log("\n8. GLOBAL NESTED LEAKAGE VALIDATION")
log("-" * 80)

for field in [
    "record_overlap",
    "project_overlap",
    "component_overlap"
]:

    assert leakage_df[field].eq(0).all()

assert leakage_df[
    "reserved_calibration_excluded"
].all()

assert leakage_df[
    "outer_test_excluded"
].all()

assert coverage_df[
    "coverage_status"
].eq("PASS").all()

assert len(leakage_df) == 45

log(f"Validated partition designs: {len(leakage_df)}")
log("Record overlap: NONE")
log("Project overlap: NONE")
log("Leakage-component overlap: NONE")
log("Reserved calibration contamination: NONE")
log("Outer test contamination: NONE")
log("Complete OOF coverage: PASS")

# ============================================================
# 14. CROSS-FITTING PROTOCOL
# ============================================================

log("\n9. CROSS-FITTING PROTOCOL")
log("-" * 80)

PROTOCOL = [
    {
        "step": 1,
        "operation": "Outer development selection",
        "allowed_data": "Current outer development only",
        "restriction": (
            "Exclude reserved calibration and outer test."
        )
    },
    {
        "step": 2,
        "operation": "Nested base-model hyperparameter tuning",
        "allowed_data": (
            "Tuning fit and validation within "
            "the crossfit-fit population"
        ),
        "restriction": (
            "Crossfit holdout cannot influence tuning, "
            "preprocessing or early stopping."
        )
    },
    {
        "step": 3,
        "operation": "Crossfit base-model refitting",
        "allowed_data": (
            "Complete crossfit-fit population"
        ),
        "restriction": (
            "Use selected hyperparameters and "
            "training duration from nested tuning."
        )
    },
    {
        "step": 4,
        "operation": "OOF classification and defect prediction",
        "allowed_data": "Crossfit holdout text",
        "restriction": (
            "Generate predictions before accessing "
            "holdout gold targets for error construction."
        )
    },
    {
        "step": 5,
        "operation": "OOF classification error construction",
        "allowed_data": (
            "OOF predictions and aligned gold "
            "classification targets"
        ),
        "restriction": (
            "Define error outcomes and decision rules "
            "before evaluating outer test predictions."
        )
    },
    {
        "step": 6,
        "operation": "Error-estimator training",
        "allowed_data": (
            "Combined development OOF features "
            "and OOF error outcomes"
        ),
        "restriction": (
            "Do not report in-sample estimator performance "
            "as generalization."
        )
    },
    {
        "step": 7,
        "operation": "Final base-model configuration selection",
        "allowed_data": (
            "Grouped tuning inside outer development"
        ),
        "restriction": (
            "Do not use calibration or test performance."
        )
    },
    {
        "step": 8,
        "operation": "Final base-model fitting",
        "allowed_data": "Complete outer development",
        "restriction": (
            "Retain the shared auxiliary population "
            "group restrictions."
        )
    },
    {
        "step": 9,
        "operation": "Reserved calibration",
        "allowed_data": (
            "Predictions on reserved calibration groups"
        ),
        "restriction": (
            "Do not fit base models or the underlying "
            "error-estimator model on calibration records."
        )
    },
    {
        "step": 10,
        "operation": "Outer test evaluation",
        "allowed_data": "Current held-out outer test",
        "restriction": (
            "Freeze model settings, calibration mappings "
            "and decision policies before evaluation."
        )
    }
]

for step in PROTOCOL:

    log(
        f"{step['step']:2d}. "
        f"{step['operation']}"
    )

# ============================================================
# 15. ERROR-ESTIMATOR FEATURE CONTRACT
# ============================================================

log("\n10. ERROR-ESTIMATOR FEATURE CONTRACT")
log("-" * 80)

feature_contract = [
    {
        "feature_family": "Classification probabilities",
        "development_source": "Cross-fitted base models",
        "heldout_source": "Final development-fitted models",
        "role": "UNCERTAINTY_BASELINE"
    },
    {
        "feature_family": "Confidence and entropy",
        "development_source": "OOF classification probabilities",
        "heldout_source": "Held-out classification probabilities",
        "role": "UNCERTAINTY_BASELINE"
    },
    {
        "feature_family": "Predicted label multiplicity",
        "development_source": "OOF classification decisions",
        "heldout_source": "Held-out classification decisions",
        "role": "CLASSIFICATION_CONTROL"
    },
    {
        "feature_family": "Predicted label frequency",
        "development_source": (
            "Crossfit-fit label frequencies"
        ),
        "heldout_source": (
            "Outer development label frequencies"
        ),
        "role": "CLASSIFICATION_CONTROL"
    },
    {
        "feature_family": "Text length and linguistic cues",
        "development_source": "Requirement text",
        "heldout_source": "Requirement text",
        "role": "TEXT_ONLY_CONTROL"
    },
    {
        "feature_family": "Predicted non-conformance",
        "development_source": "Cross-fitted defect model",
        "heldout_source": "Final defect model",
        "role": "PRIMARY_DEFECT_CANDIDATE"
    },
    {
        "feature_family": "Predicted non-singularity",
        "development_source": "Cross-fitted defect model",
        "heldout_source": "Final defect model",
        "role": "SECONDARY_DEFECT_CANDIDATE"
    },
    {
        "feature_family": "Predicted ambiguity cue",
        "development_source": "Cross-fitted defect model",
        "heldout_source": "Final defect model",
        "role": "EXPLORATORY_DEFECT_CANDIDATE"
    },
    {
        "feature_family": "Gold specification defects",
        "development_source": "Released annotations",
        "heldout_source": "Released annotations",
        "role": "ORACLE_ANALYSIS_ONLY"
    },
    {
        "feature_family": "Gold classification errors",
        "development_source": "OOF prediction errors",
        "heldout_source": "Held-out prediction errors",
        "role": "ERROR_ESTIMATOR_TARGET_ONLY"
    }
]

for feature in feature_contract:

    log(
        f"{feature['feature_family']:35s} | "
        f"{feature['role']}"
    )

# ============================================================
# 16. ERROR-ESTIMATOR TUNING RESTRICTIONS
# ============================================================

log("\n11. ERROR-ESTIMATOR TUNING RESTRICTIONS")
log("-" * 80)

# OOF base predictions do not automatically make
# arbitrary meta-model cross-validation leakage-free.
#
# Predictions belonging to one meta-training fold
# may have been produced by base models that saw
# the proposed meta-validation records.
#
# Therefore, use a prespecified error-estimator
# configuration initially.
#
# If later tuning is required, regenerate base-model
# features within an additional nested structure.

meta_policy = {
    "initial_error_estimator_configuration": (
        "PRESPECIFIED_BEFORE_MODEL_EVALUATION"
    ),

    "meta_model_hyperparameter_search": (
        "NOT_AUTHORIZED_BY_CURRENT_SPLITS"
    ),

    "additional_meta_tuning_requirement": (
        "Reconstruct base-model OOF features inside "
        "each meta-development partition while excluding "
        "its meta-validation groups from all base fitting."
    ),

    "in_sample_meta_performance_reportable": False,

    "reserved_calibration_for_meta_model_fitting": False,

    "outer_test_for_configuration_selection": False
}

for name, value in meta_policy.items():

    log(f"{name}: {value}")

# ============================================================
# 17. EXPORT PER-FOLD NESTED ID FILES
# ============================================================

log("\n12. EXPORT NESTED ID FILES")
log("-" * 80)

for outer_fold in range(1, OUTER_FOLDS + 1):

    base_folder = (
        SPLIT_DIR /
        f"fold_{outer_fold:02d}" /
        "nested"
    )

    for crossfit_fold in range(
        1, CROSSFIT_FOLDS + 1
    ):

        subset = crossfit_df.loc[
            crossfit_df["outer_fold"].eq(outer_fold)
            & crossfit_df[
                "crossfit_fold"
            ].eq(crossfit_fold)
        ]

        for population, ids in POPULATION_IDS.items():

            population_subset = subset.loc[
                subset["requirementID"].isin(ids)
            ]

            for role in [
                "crossfit_fit",
                "crossfit_holdout"
            ]:

                save_csv(
                    base_folder /
                    f"crossfit_{crossfit_fold:02d}" /
                    population /
                    f"{role}_ids.csv",

                    population_subset.loc[
                        population_subset["role"].eq(role)
                    ]
                )

        for tuning_fold in range(
            1, TUNING_FOLDS + 1
        ):

            nested_subset = tuning_df.loc[
                tuning_df["outer_fold"].eq(outer_fold)
                & tuning_df[
                    "crossfit_fold"
                ].eq(crossfit_fold)
                & tuning_df[
                    "tuning_fold"
                ].eq(tuning_fold)
            ]

            save_csv(
                base_folder /
                f"crossfit_{crossfit_fold:02d}" /
                f"tuning_{tuning_fold:02d}" /
                "assignments.csv",

                nested_subset
            )

    for tuning_fold in range(
        1, TUNING_FOLDS + 1
    ):

        subset = refit_df.loc[
            refit_df["outer_fold"].eq(outer_fold)
            & refit_df[
                "tuning_fold"
            ].eq(tuning_fold)
        ]

        save_csv(
            base_folder /
            "final_refit_tuning" /
            f"tuning_{tuning_fold:02d}_assignments.csv",

            subset
        )

# ============================================================
# 18. SAVE MASTER ARTIFACTS
# ============================================================

master_artifacts = {
    "06_crossfit_assignments.csv":
        crossfit_df,

    "06_nested_base_tuning_assignments.csv":
        tuning_df,

    "06_final_refit_tuning_assignments.csv":
        refit_df,

    "06_primary_oof_prediction_slots.csv":
        primary_oof
}

for filename, data in master_artifacts.items():

    path = SPLIT_DIR / filename

    save_csv(path, data)

    exported = read_csv(path)

    expected = data.astype(str).reset_index(
        drop=True
    )

    pd.testing.assert_frame_equal(
        exported,
        expected,
        check_dtype=False
    )

tables = {
    "06_nested_partition_profiles.csv":
        profile_df,

    "06_nested_classification_support.csv":
        label_df,

    "06_nested_defect_support.csv":
        defect_df,

    "06_nested_defect_support_summary.csv":
        defect_summary,

    "06_training_absent_target_events.csv":
        unseen_df,

    "06_training_only_class_support.csv":
        training_support_df,

    "06_nested_leakage_checks.csv":
        leakage_df,

    "06_oof_coverage_checks.csv":
        coverage_df,

    "06_cross_fitting_protocol.csv":
        PROTOCOL,

    "06_error_estimator_feature_contract.csv":
        feature_contract
}

for filename, data in tables.items():

    save_csv(
        TABLE_DIR / filename,
        data
    )

save_json(
    VALIDATED_DIR /
    "06_error_estimator_tuning_policy.json",

    meta_policy
)

assert sha256(SOURCE) == source_hash

log("Master partition reconstruction: PASS")
log("Source dataset preservation: PASS")

# ============================================================
# 19. SAVE NESTED VALIDATION MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",
    "phase": 3,
    "script": "06",

    "created_at": datetime.now().isoformat(),

    "source_dataset_sha256": source_hash,

    "outer_folds": OUTER_FOLDS,
    "crossfit_folds": CROSSFIT_FOLDS,
    "nested_tuning_folds": TUNING_FOLDS,

    "crossfit_designs": len(
        CROSSFIT_ASSIGNMENTS
    ),

    "nested_tuning_designs": len(
        TUNING_ASSIGNMENTS
    ),

    "final_refit_tuning_designs": len(
        REFIT_TUNING_ASSIGNMENTS
    ),

    "validated_partition_designs": len(
        leakage_df
    ),

    "primary_oof_prediction_slots": len(
        primary_oof
    ),

    "primary_oof_slots_by_outer_fold": {
        str(key): value
        for key, value in EXPECTED_DEVELOPMENT.items()
    },

    "split_construction": (
        "Deterministic GroupKFold over full-corpus "
        "development records, inherited by all populations"
    ),

    "label_based_split_search_performed": False,

    "nested_partitions_constructed": True,
    "nested_partitions_validated": True,

    "complete_development_oof_coverage": True,

    "reserved_calibration_excluded_from_fitting": True,

    "outer_test_excluded_from_fitting": True,

    "nested_defect_missing_class_events": len(
        missing_defect_classes
    ),

    "cross_population_boundaries_preserved": True,

    "training_absent_labels_retained": True,

    "error_estimator_tuning_policy": meta_policy,

    "cross_fitting_protocol": PROTOCOL,

    "error_estimator_feature_contract": (
        feature_contract
    ),

    "actual_oof_predictions_generated": False,

    "base_model_configuration_finalized": False,

    "error_estimator_configuration_finalized": False,

    "calibration_policy_finalized": False,

    "binary_polarities_approved": outer_manifest[
        "binary_polarities_approved"
    ],

    "experimental_protocol_finalized": False,
    "dataset_frozen": False,
    "modeling_approved": False,
    "model_training_performed": False,

    "records_removed": 0,
    "labels_modified": 0,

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
    "06_nested_validation_cross_fitting_manifest.json"
)

save_json(
    manifest_path,
    manifest
)

# ============================================================
# 20. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("06 | FINAL NESTED VALIDATION SUMMARY")
log("=" * 80)

log(f"Outer folds                  : {OUTER_FOLDS}")
log(f"Cross-fitting folds          : {CROSSFIT_FOLDS}")
log(f"Nested tuning folds          : {TUNING_FOLDS}")

log(
    f"Cross-fitting designs        : "
    f"{len(CROSSFIT_ASSIGNMENTS)}"
)

log(
    f"Nested tuning designs        : "
    f"{len(TUNING_ASSIGNMENTS)}"
)

log(
    f"Final refit tuning designs   : "
    f"{len(REFIT_TUNING_ASSIGNMENTS)}"
)

log(
    f"Validated partition designs  : "
    f"{len(leakage_df)}"
)

log(
    f"Primary OOF prediction slots : "
    f"{len(primary_oof)}"
)

log(
    f"Missing defect class events  : "
    f"{len(missing_defect_classes)}"
)

log("\nOOF COVERAGE SUMMARY")

log(
    coverage_df.to_string(index=False)
)

log("\nPRIMARY NESTED PARTITION SUPPORT")

log(
    profile_df.loc[
        profile_df["population"].eq("primary")
    ]
    .groupby(["stage", "role"])
    .agg(
        minimum_records=("records", "min"),
        maximum_records=("records", "max"),
        minimum_components=("components", "min")
    )
    .reset_index()
    .to_string(index=False)
)

log("\nRESEARCH STATUS")

log("Nested validation construction   : COMPLETED")
log("Cross-fitting construction       : COMPLETED")
log("Nested partition integrity       : PASS")
log("OOF coverage verification        : PASS")
log("Calibration boundary protection  : PASS")
log("Outer test boundary protection   : PASS")
log("Actual OOF predictions           : NOT GENERATED")
log("Baseline specification           : PENDING")
log("Error-estimator configuration    : PENDING")
log("Calibration policy               : PENDING")
log("Binary polarity approval         : PENDING")
log("Dataset freeze                   : PENDING")
log("Modeling approval                : PENDING")
log("Model training                   : NO")
log("Records removed                  : 0")
log("Labels modified                  : 0")

log("\nMETHODOLOGICAL RESTRICTIONS")

log(
    "OOF prediction slots are not actual "
    "out-of-fold predictions."
)

log(
    "All learned preprocessing, class weighting "
    "and model selection must use permitted fitting data."
)

log(
    "The crossfit holdout cannot be used for "
    "base-model hyperparameter selection."
)

log(
    "Naive meta-model tuning on combined OOF "
    "features is not authorized."
)

log(
    "The final refitted base models may differ "
    "from cross-fitted models in training size "
    "and probability distributions."
)

log(
    "Calibration and selective prediction "
    "policies require separate protocol approval."
)

log("\nSAVED OUTPUTS")
log("-" * 80)

log(f"Generated artifacts: {len(SAVED)}")

for filename in master_artifacts:

    log(f"splits/{filename}")

for filename in tables:

    log(f"tables/{filename}")

log(str(manifest_path.relative_to(ROOT)))

report_path = (
    REPORT_DIR /
    "06_nested_validation_cross_fitting_report.txt"
)

log(str(report_path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("06 | NESTED VALIDATION AND CROSS-FITTING COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
