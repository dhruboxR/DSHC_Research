from pathlib import Path
from datetime import datetime

import hashlib
import json
import sys

import pandas as pd
import numpy as np

# ============================================================
# DSHC RESEARCH
# PHASE 3 | DATASET PREPARATION
# 11 | FINAL PROTOCOL VALIDATION AND DATASET FREEZE READINESS
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

EXP = ROOT / "dataset/exploration/outputs"
PREP = ROOT / "dataset/preparation/outputs"

REPORT_DIR = PREP / "reports"
TABLE_DIR = PREP / "tables"
VALIDATED_DIR = PREP / "validated"
SPLIT_DIR = PREP / "splits"
SCRIPT_DIR = ROOT / "dataset/preparation/scripts"

PROTOCOL_DIR = ROOT / "documentation/experimental_protocol"

SOURCE = EXP / "validated/Promise++_utf8_candidate.csv"

REPORT = []
SAVED = []
CHECKS = []
BLOCKERS = []
RISKS = []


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


def check(name, condition, blocking=True):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL",
        "blocking": blocking
    })

    log(
        f"{name:60s}: "
        f"{'PASS' if passed else 'FAIL'}"
    )

    return passed


def register_blocker(
    blocker_id,
    issue,
    evidence,
    required_action
):

    BLOCKERS.append({
        "blocker_id": blocker_id,
        "issue": issue,
        "evidence": evidence,
        "required_action": required_action,
        "status": "OPEN"
    })


def register_risk(
    risk_id,
    issue,
    mitigation
):

    RISKS.append({
        "risk_id": risk_id,
        "issue": issue,
        "mitigation": mitigation,
        "status": "DOCUMENTED"
    })


log("=" * 80)
log("DSHC RESEARCH")
log("PHASE 3 | DATASET PREPARATION")
log("11 | FINAL PROTOCOL VALIDATION AND FREEZE READINESS")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. PHASE 3 MANIFEST INVENTORY
# ============================================================

log("\n1. PHASE 3 MANIFEST INVENTORY")
log("-" * 80)

MANIFEST_FILES = {
    "00": "00_phase3_initialization_manifest.json",

    "01": "01_annotation_semantics_version_manifest.json",

    "02": "02_research_population_manifest.json",

    "03": "03_hierarchical_target_encoding_manifest.json",

    "04": "04_duplicate_conflict_handling_manifest.json",

    "05": "05_leakage_controlled_partition_manifest.json",

    "06": "06_nested_validation_cross_fitting_manifest.json",

    "07": "07_baseline_control_feature_manifest.json",

    "08": "08_evaluation_metrics_hierarchical_loss_manifest.json",

    "09": "09_statistical_evaluation_protocol_manifest.json",

    "10": "10_experimental_hypotheses_decision_gates_manifest.json"
}

manifests = {}
manifest_inventory = []

source_hash = sha256(SOURCE)

for script_id, filename in MANIFEST_FILES.items():

    path = VALIDATED_DIR / filename

    if not path.is_file():

        raise FileNotFoundError(path)

    manifest = read_json(path)

    manifests[script_id] = manifest

    recorded_hash = manifest.get(
        "source_dataset_sha256",
        manifest.get("dataset_sha256")
    )

    if recorded_hash != source_hash:

        raise ValueError(
            f"Source checksum discrepancy: {filename}"
        )

    manifest_inventory.append({
        "script": script_id,
        "manifest": filename,
        "sha256": sha256(path),
        "source_checksum_matches": True,
        "model_training_performed": manifest.get(
            "model_training_performed",
            False
        ),
        "modeling_approved": manifest.get(
            "modeling_approved",
            False
        )
    })

    log(f"{script_id} | {filename} | PASS")

check(
    "All previous Phase 3 manifests available",
    len(manifests) == 11
)

# ============================================================
# 2. COMPLETE ARTIFACT INTEGRITY VERIFICATION
# ============================================================

log("\n2. COMPLETE ARTIFACT INTEGRITY VERIFICATION")
log("-" * 80)

artifact_register = {}

for script_id, manifest in manifests.items():

    artifacts = manifest.get(
        "exported_artifacts",
        manifest.get("source_inventory", [])
    )

    for artifact in artifacts:

        relative_path = artifact["path"]
        expected = artifact["sha256"]

        path = ROOT / relative_path

        if relative_path in artifact_register:

            previous = artifact_register[
                relative_path
            ]["expected_sha256"]

            if previous != expected:

                raise ValueError(
                    f"Conflicting recorded hashes: {relative_path}"
                )

            artifact_register[
                relative_path
            ]["source_scripts"].add(script_id)

            continue

        exists = path.is_file()

        actual = sha256(path) if exists else ""

        artifact_register[relative_path] = {
            "path": relative_path,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "exists": exists,
            "checksum_matches": actual == expected,
            "source_scripts": {script_id},
            "verification_type": "HISTORICAL_CHECKSUM"
        }

artifact_inventory = []

for item in artifact_register.values():

    record = dict(item)

    record["source_scripts"] = "; ".join(
        sorted(item["source_scripts"])
    )

    artifact_inventory.append(record)

historical_failures = [
    item for item in artifact_inventory
    if not item["checksum_matches"]
]

log(
    f"Historically fingerprinted artifacts: "
    f"{len(artifact_inventory)}"
)

log(
    f"Checksum failures: "
    f"{len(historical_failures)}"
)

check(
    "Historical artifact integrity",
    len(historical_failures) == 0
)

if historical_failures:

    save_csv(
        TABLE_DIR / "11_artifact_integrity_failures.csv",
        historical_failures
    )

    raise RuntimeError(
        "Artifact integrity failure. Freeze prohibited."
    )

# ============================================================
# 3. PHASE 3 REPORT AND SCRIPT INVENTORY
# ============================================================

log("\n3. PHASE 3 REPORT AND SCRIPT INVENTORY")
log("-" * 80)

completion_inventory = []

for number in range(11):

    script_id = f"{number:02d}"

    scripts = sorted(
        SCRIPT_DIR.glob(f"{script_id}_*.py")
    )

    reports = sorted(
        REPORT_DIR.glob(f"{script_id}_*.txt")
    )

    passed = bool(scripts) and bool(reports)

    completion_inventory.append({
        "script": script_id,
        "scripts": "; ".join(
            path.name for path in scripts
        ),
        "reports": "; ".join(
            path.name for path in reports
        ),
        "status": "PASS" if passed else "MISSING"
    })

    log(
        f"{script_id} | "
        f"Scripts={len(scripts)} | "
        f"Reports={len(reports)} | "
        f"{'PASS' if passed else 'MISSING'}"
    )

check(
    "All previous Phase 3 scripts and reports available",
    all(
        item["status"] == "PASS"
        for item in completion_inventory
    )
)

# ============================================================
# 4. DATASET RECONCILIATION
# ============================================================

log("\n4. FINAL DATASET RECONCILIATION")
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

POPULATIONS = {
    "full_corpus": source,
    "primary": primary,
    "alternative_defect": alternative,
    "pilot_inclusive": pilot_inclusive
}

EXPECTED = {
    "full_corpus": (3650, 88),
    "primary": (1726, 82),
    "alternative_defect": (3281, 85),
    "pilot_inclusive": (1861, 85)
}

source_index = source.set_index(
    "requirementID"
)

population_summary = []

for name, data in POPULATIONS.items():

    expected_records, expected_projects = EXPECTED[name]

    check(
        f"{name}: expected record count",
        len(data) == expected_records
    )

    check(
        f"{name}: expected project count",
        data["projectID"].nunique() == expected_projects
    )

    check(
        f"{name}: unique identifiers",
        data["requirementID"].is_unique
    )

    aligned = source_index.loc[
        data["requirementID"]
    ].reset_index()

    pd.testing.assert_frame_equal(
        aligned[data.columns],
        data.reset_index(drop=True),
        check_dtype=False
    )

    population_summary.append({
        "population": name,
        "records": len(data),
        "projects": int(
            data["projectID"].nunique()
        ),
        "raw_annotation_preservation": "PASS"
    })

check(
    "Primary population excludes pilot requirements",
    primary["pilotFlag"].eq("0").all()
)

check(
    "Primary population has child annotations",
    primary["subCharacteristic"].str.strip().ne("").all()
)

check(
    "Primary population included in alternative defect data",
    set(primary["requirementID"]).issubset(
        alternative["requirementID"]
    )
)

check(
    "Primary population included in pilot-inclusive data",
    set(primary["requirementID"]).issubset(
        pilot_inclusive["requirementID"]
    )
)

log(
    pd.DataFrame(population_summary)
    .to_string(index=False)
)

# ============================================================
# 5. TAXONOMY AND TARGET VALIDATION
# ============================================================

log("\n5. TAXONOMY AND TARGET VALIDATION")
log("-" * 80)

taxonomy = read_json(
    VALIDATED_DIR /
    "03_hierarchical_taxonomy.json"
)

targets = read_csv(
    VALIDATED_DIR /
    "03_primary_hierarchical_targets.csv"
)

defects = read_csv(
    VALIDATED_DIR /
    "03_primary_provisional_defect_targets.csv"
)

PARENT_COLUMNS = taxonomy[
    "parent_target_columns"
]

CHILD_COLUMNS = taxonomy[
    "child_target_columns"
]

TARGET_COLUMNS = (
    PARENT_COLUMNS + CHILD_COLUMNS
)

incidence = np.asarray(
    taxonomy["incidence_matrix"],
    dtype=int
)

check(
    "Documented parent dimensions",
    len(PARENT_COLUMNS) == 9
)

check(
    "Documented child dimensions",
    len(CHILD_COLUMNS) == 40
)

check(
    "Incidence matrix dimensions",
    incidence.shape == (9, 40)
)

check(
    "Every child has exactly one parent",
    np.all(incidence.sum(axis=0) == 1)
)

check(
    "Classification targets are binary",
    targets[TARGET_COLUMNS].isin(
        ["0", "1"]
    ).all().all()
)

check(
    "Classification identifier alignment",
    targets["requirementID"].is_unique
    and set(targets["requirementID"])
    == set(primary["requirementID"])
)

check(
    "Defect identifier alignment",
    defects["requirementID"].is_unique
    and set(defects["requirementID"])
    == set(primary["requirementID"])
)

Y_PARENT = targets[
    PARENT_COLUMNS
].to_numpy(dtype=int)

Y_CHILD = targets[
    CHILD_COLUMNS
].to_numpy(dtype=int)

check(
    "Gold parent-child consistency",
    np.array_equal(
        Y_PARENT,
        (Y_CHILD @ incidence.T > 0).astype(int)
    )
)

check(
    "No empty gold child annotations",
    np.all(Y_CHILD.sum(axis=1) > 0)
)

zero_support = [
    label
    for label, count in zip(
        taxonomy["child_labels"],
        Y_CHILD.sum(axis=0)
    )
    if count == 0
]

check(
    "Documented unsupported category retained",
    zero_support == ["SF.SIN"]
)

check(
    "Multilabel child population reconciled",
    int(
        (Y_CHILD.sum(axis=1) > 1).sum()
    ) == 185
)

DEFECT_MAPPING = {
    "non_conformance": (
        "isConforming", "0"
    ),

    "non_singularity": (
        "isAtomic", "0"
    ),

    "ambiguity_cue_present": (
        "isAmbiguous", "1"
    )
}

aligned_defects = defects.set_index(
    "requirementID"
).loc[
    primary["requirementID"]
]

defect_summary = []

for target, (column, defect_value) in (
    DEFECT_MAPPING.items()
):

    expected = primary[column].eq(
        defect_value
    ).astype(int).to_numpy()

    actual = aligned_defects[
        target
    ].to_numpy(dtype=int)

    check(
        f"Reversible provisional encoding: {target}",
        np.array_equal(expected, actual)
    )

    defect_summary.append({
        "target": target,
        "source_variable": column,
        "defect_value": defect_value,
        "positive_records": int(actual.sum()),
        "negative_records": int(
            (actual == 0).sum()
        ),
        "status": "PROVISIONAL"
    })

log(
    pd.DataFrame(defect_summary)
    .to_string(index=False)
)

# ============================================================
# 6. OUTER PARTITION INTEGRITY
# ============================================================

log("\n6. OUTER PARTITION INTEGRITY")
log("-" * 80)

outer = read_csv(
    SPLIT_DIR /
    "05_outer_partition_assignments.csv"
)

outer["fold"] = outer["fold"].astype(int)

groups = read_csv(
    VALIDATED_DIR /
    "04_requirement_leakage_groups.csv"
)

check(
    "Outer assignment count",
    len(outer) == 10950
)

check(
    "Three outer folds available",
    set(outer["fold"]) == {1, 2, 3}
)

check(
    "Outer assignment uniqueness",
    not outer.duplicated(
        ["fold", "requirementID"]
    ).any()
)

check(
    "Full-corpus leakage component count",
    groups["leakage_group"].nunique() == 78
)

group_index = groups.set_index(
    "requirementID"
)

check(
    "Outer assignments match validated leakage mapping",
    outer["leakage_group"].eq(
        outer["requirementID"].map(
            group_index["leakage_group"]
        )
    ).all()
)

outer_profiles = []

for fold in [1, 2, 3]:

    subset = outer.loc[
        outer["fold"].eq(fold)
    ]

    check(
        f"Fold {fold}: complete corpus coverage",
        set(subset["requirementID"])
        == set(source["requirementID"])
    )

    check(
        f"Fold {fold}: project separation",
        subset.groupby("projectID")[
            "partition"
        ].nunique().max() == 1
    )

    check(
        f"Fold {fold}: component separation",
        subset.groupby("leakage_group")[
            "partition"
        ].nunique().max() == 1
    )

    for partition in [
        "train",
        "calibration",
        "test"
    ]:

        part = subset.loc[
            subset["partition"].eq(partition)
            & subset["requirementID"].isin(
                primary["requirementID"]
            )
        ]

        outer_profiles.append({
            "fold": fold,
            "partition": partition,
            "primary_records": len(part),
            "projects": part[
                "projectID"
            ].nunique(),
            "components": part[
                "leakage_group"
            ].nunique()
        })

test = outer.loc[
    outer["partition"].eq("test")
    & outer["requirementID"].isin(
        primary["requirementID"]
    )
]

check(
    "Every primary requirement tested exactly once",
    len(test) == 1726
    and test["requirementID"].is_unique
    and set(test["requirementID"])
    == set(primary["requirementID"])
)

check(
    "Primary evaluation component count",
    test["leakage_group"].nunique() == 75
)

log(
    pd.DataFrame(outer_profiles)
    .to_string(index=False)
)

# ============================================================
# 7. DETECTED DUPLICATE LEAKAGE REVALIDATION
# ============================================================

log("\n7. DETECTED DUPLICATE LEAKAGE REVALIDATION")
log("-" * 80)

duplicates = read_csv(
    EXP / "tables/09_duplicate_records.csv"
)

duplicates = duplicates.loc[
    duplicates["mode"].eq("normalized")
]

near_pairs = read_csv(
    TABLE_DIR /
    "04_near_duplicate_review_candidates.csv"
)

reference_groups = read_csv(
    EXP / "tables/12_reference_leakage_groups.csv"
)

for fold in [1, 2, 3]:

    fold_mapping = outer.loc[
        outer["fold"].eq(fold)
    ].set_index("requirementID")[
        "partition"
    ]

    duplicate_partitions = duplicates[
        "requirementID"
    ].map(fold_mapping)

    duplicate_check = duplicates.assign(
        partition=duplicate_partitions
    )

    check(
        f"Fold {fold}: normalized duplicate separation",
        duplicate_check.groupby("group_id")[
            "partition"
        ].nunique().max() == 1
    )

    near_a = near_pairs[
        "requirementID_a"
    ].map(fold_mapping)

    near_b = near_pairs[
        "requirementID_b"
    ].map(fold_mapping)

    check(
        f"Fold {fold}: detected near-duplicate separation",
        near_a.notna().all()
        and near_b.notna().all()
        and near_a.eq(near_b).all()
    )

    reference_check = reference_groups.assign(
        partition=reference_groups[
            "RequirementID"
        ].map(fold_mapping)
    )

    check(
        f"Fold {fold}: author reference group separation",
        reference_check["partition"].notna().all()
        and reference_check.groupby("leakage_group")[
            "partition"
        ].nunique().max() == 1
    )

# ============================================================
# 8. NESTED PARTITION REVALIDATION
# ============================================================

log("\n8. NESTED PARTITION REVALIDATION")
log("-" * 80)

nested_files = {
    "crossfit": (
        "06_crossfit_assignments.csv",
        ["outer_fold", "crossfit_fold"]
    ),

    "nested_tuning": (
        "06_nested_base_tuning_assignments.csv",
        [
            "outer_fold",
            "crossfit_fold",
            "tuning_fold"
        ]
    ),

    "final_refit_tuning": (
        "06_final_refit_tuning_assignments.csv",
        ["outer_fold", "tuning_fold"]
    )
}

nested_profiles = []

for name, (filename, group_columns) in (
    nested_files.items()
):

    data = read_csv(
        SPLIT_DIR / filename
    )

    data["outer_fold"] = data[
        "outer_fold"
    ].astype(int)

    check(
        f"{name}: assignment uniqueness",
        not data.duplicated(
            group_columns + ["requirementID"]
        ).any()
    )

    design_count = 0
    leakage_violations = 0

    for _, design in data.groupby(
        group_columns
    ):

        design_count += 1

        fold = int(
            design["outer_fold"].iloc[0]
        )

        development = outer.loc[
            outer["fold"].eq(fold)
            & outer["partition"].eq("train")
        ]

        allowed_ids = set(
            development["requirementID"]
        )

        observed_ids = set(
            design["requirementID"]
        )

        if not observed_ids <= allowed_ids:

            leakage_violations += 1

        if design.groupby("leakage_group")[
            "role"
        ].nunique().max() > 1:

            leakage_violations += 1

        if design.groupby("projectID")[
            "role"
        ].nunique().max() > 1:

            leakage_violations += 1

        if not design["leakage_group"].eq(
            design["requirementID"].map(
                group_index["leakage_group"]
            )
        ).all():

            leakage_violations += 1

    nested_profiles.append({
        "design": name,
        "assignment_rows": len(data),
        "partition_designs": design_count,
        "leakage_violations": leakage_violations
    })

    check(
        f"{name}: development boundary protection",
        leakage_violations == 0
    )

nested_df = pd.DataFrame(
    nested_profiles
)

check(
    "Total nested validation designs",
    nested_df["partition_designs"].sum() == 45
)

log(
    nested_df.to_string(index=False)
)

# Confirm nested tuning excludes its crossfit holdout.

crossfit = read_csv(
    SPLIT_DIR / "06_crossfit_assignments.csv"
)

tuning = read_csv(
    SPLIT_DIR /
    "06_nested_base_tuning_assignments.csv"
)

nested_exclusion_pass = True

for (fold, crossfit_fold), subset in tuning.groupby(
    ["outer_fold", "crossfit_fold"]
):

    fit = crossfit.loc[
        crossfit["outer_fold"].eq(fold)
        & crossfit["crossfit_fold"].eq(crossfit_fold)
        & crossfit["role"].eq("crossfit_fit")
    ]

    if set(subset["requirementID"]) != set(
        fit["requirementID"]
    ):

        nested_exclusion_pass = False

check(
    "Nested tuning restricted to corresponding crossfit-fit data",
    nested_exclusion_pass
)

oof = read_csv(
    SPLIT_DIR /
    "06_primary_oof_prediction_slots.csv"
)

check(
    "Primary OOF slot count",
    len(oof) == 2573
)

check(
    "Primary OOF slot uniqueness",
    not oof.duplicated(
        ["outer_fold", "requirementID"]
    ).any()
)

expected_oof = outer.loc[
    outer["partition"].eq("train")
    & outer["requirementID"].isin(
        primary["requirementID"]
    )
]

expected_pairs = set(zip(
    expected_oof["fold"].astype(str),
    expected_oof["requirementID"]
))

actual_pairs = set(zip(
    oof["outer_fold"],
    oof["requirementID"]
))

check(
    "Primary OOF development coverage",
    expected_pairs == actual_pairs
)

# ============================================================
# 9. FEATURE AND ESTIMATOR CONTRACT VALIDATION
# ============================================================

log("\n9. FEATURE AND ESTIMATOR CONTRACT")
log("-" * 80)

features = read_csv(
    VALIDATED_DIR /
    "07_primary_text_control_features.csv"
)

feature_definition = read_json(
    VALIDATED_DIR /
    "07_text_feature_definition.json"
)

feature_sets = read_json(
    VALIDATED_DIR /
    "07_error_estimator_feature_sets.json"
)

feature_register = read_csv(
    TABLE_DIR /
    "07_feature_availability_register.csv"
)

check(
    "Primary text-control record count",
    len(features) == 1726
)

check(
    "Text-control feature count",
    len(feature_definition["feature_columns"]) == 29
)

check(
    "Text feature identifiers aligned",
    features["requirementID"].is_unique
    and set(features["requirementID"])
    == set(primary["requirementID"])
)

check(
    "Text-control columns match specification",
    list(features.columns) == (
        ["requirementID"]
        + feature_definition["feature_columns"]
    )
)

check(
    "Text-control features finite",
    np.isfinite(
        features[
            feature_definition["feature_columns"]
        ].to_numpy(dtype=float)
    ).all()
)

check(
    "E03 baseline feature count",
    len(feature_sets["E03"]) == 155
)

check(
    "E04 defect-informed feature count",
    len(feature_sets["E04"]) == 156
)

check(
    "E04 differs only by predicted non-conformance",
    set(feature_sets["E03"]) < set(
        feature_sets["E04"]
    )
    and set(feature_sets["E04"])
    - set(feature_sets["E03"])
    == {
        "predicted_non_conformance_probability"
    }
)

allowed = set(
    feature_register.loc[
        feature_register[
            "operational_input"
        ].str.lower().eq("true"),
        "feature"
    ]
)

for model_id, columns in feature_sets.items():

    if model_id == "E07":

        continue

    check(
        f"{model_id}: operational allowlist compliance",
        set(columns) <= allowed
    )

check(
    "Gold non-conformance isolated to oracle",
    "gold_non_conformance"
    in feature_sets["E07"]
    and all(
        "gold_non_conformance" not in columns
        for model_id, columns in feature_sets.items()
        if model_id != "E07"
    )
)

# ============================================================
# 10. EVALUATION AND STATISTICAL MODULE VALIDATION
# ============================================================

log("\n10. EVALUATION AND STATISTICAL MODULE VALIDATION")
log("-" * 80)

modules = [
    "dshc_evaluation_metrics.py",
    "dshc_statistical_inference.py",
    "dshc_selective_policy.py"
]

for filename in modules:

    path = SCRIPT_DIR / filename

    check(
        f"Reusable module available: {filename}",
        path.is_file()
    )

    compile(
        path.read_text(encoding="utf-8"),
        str(path),
        "exec"
    )

    log(f"Compilation: {filename} | PASS")

from dshc_evaluation_metrics import (
    multilabel_metrics,
    hierarchical_decision_loss
)

from dshc_statistical_inference import (
    hierarchical_micro_f1,
    fixed_budget_risk
)

from dshc_selective_policy import (
    construct_action_candidates,
    choose_automated_action
)

perfect = multilabel_metrics(
    Y_CHILD,
    Y_CHILD
)

check(
    "Integrated perfect child micro-F1",
    np.isclose(
        perfect["micro_f1"],
        1.0
    )
)

check(
    "Integrated hierarchical micro-F1",
    np.isclose(
        hierarchical_micro_f1(
            Y_PARENT,
            Y_CHILD,
            Y_PARENT,
            Y_CHILD,
            incidence
        ),
        1.0
    )
)

child = taxonomy["child_labels"][0]

parent = taxonomy[
    "child_to_parent"
][child]

check(
    "Integrated parent back-off loss",
    np.isclose(
        hierarchical_decision_loss(
            {child},
            {parent},
            taxonomy["child_to_parent"]
        )["loss"],
        0.5
    )
)

candidate = construct_action_candidates(
    [parent],
    [child],
    taxonomy["child_to_parent"]
)

decision = choose_automated_action(
    candidate,
    {
        "FINE": 0.2,
        "PARENT": 0.5
    }
)

check(
    "Integrated selective action utility",
    decision["action"] == "FINE"
)

check(
    "Integrated matched-budget risk",
    np.isclose(
        fixed_budget_risk(
            losses=[0.0, 0.5, 1.0],
            scores=[0.1, 0.2, 0.9],
            eligible=[1, 1, 1],
            ids=["1", "2", "3"],
            coverage=2 / 3
        )["risk"],
        0.25
    )
)

# Reconcile earlier synthetic validation results.

validation_tables = {
    "hierarchical_loss": (
        "08_hierarchical_loss_synthetic_tests.csv",
        11
    ),

    "evaluation_metrics": (
        "08_evaluation_metric_sanity_checks.csv",
        35
    ),

    "statistical_inference": (
        "09_statistical_validation_tests.csv",
        26
    ),

    "experimental_policy": (
        "10_experimental_policy_validation_tests.csv",
        27
    )
}

validation_summary = []

for name, (filename, expected) in (
    validation_tables.items()
):

    results = read_csv(
        TABLE_DIR / filename
    )

    passed = int(
        results["status"].eq("PASS").sum()
    )

    check(
        f"Historical validation results: {name}",
        len(results) == expected
        and passed == expected
    )

    validation_summary.append({
        "validation": name,
        "tests": len(results),
        "passed": passed
    })

log(
    pd.DataFrame(validation_summary)
    .to_string(index=False)
)

# ============================================================
# 11. PROTOCOL CONSISTENCY VALIDATION
# ============================================================

log("\n11. PROTOCOL CONSISTENCY VALIDATION")
log("-" * 80)

evaluation = manifests["08"]
statistics = manifests["09"]
hypotheses = manifests["10"]

practical = read_json(
    VALIDATED_DIR /
    "10_practical_effect_criteria.json"
)

selective = read_json(
    VALIDATED_DIR /
    "10_selective_action_policy.json"
)

comparison = read_json(
    VALIDATED_DIR /
    "10_matched_comparison_policy.json"
)

meta_config = read_json(
    VALIDATED_DIR /
    "07_error_estimator_configuration.json"
)

action_config = read_json(
    VALIDATED_DIR /
    "10_action_risk_estimator_configuration.json"
)

check(
    "Primary error target consistency",
    evaluation["primary_error_target"]
    == "child_exact_set_error"
)

check(
    "Primary error-detection metric consistency",
    evaluation["primary_error_detection_metric"]
    == "average_precision"
)

check(
    "Primary error comparison consistency",
    comparison[
        "primary_error_detection_comparison"
    ] == ["E03", "E04"]
)

check(
    "Primary selective comparison consistency",
    comparison[
        "primary_selective_comparison"
    ] == ["S04", "S05"]
)

check(
    "Primary coverage consistency",
    np.isclose(
        practical["H3_primary_coverage"],
        statistics[
            "selective_inference_policy"
        ]["primary_coverage_candidate"]
    )
)

check(
    "Back-off cost consistency",
    np.isclose(
        selective["backoff_cost"],
        evaluation[
            "hierarchical_loss_policy"
        ]["correct_parent_backoff_cost"]
    )
)

check(
    "Meta-model tuning remains prohibited",
    meta_config["hyperparameter_search"]
    is False
)

check(
    "Action-risk estimator tuning remains prohibited",
    action_config["hyperparameter_tuning"]
    is False
)

check(
    "No formal risk guarantee claimed",
    statistics[
        "formal_risk_guarantee_established"
    ] is False
)

check(
    "No empirical effect sizes claimed",
    statistics[
        "empirical_effect_sizes_estimated"
    ] is False
)

check(
    "No empirical hypotheses tested",
    hypotheses[
        "empirical_hypotheses_tested"
    ] is False
)

# ============================================================
# 12. INTEGRATION ISSUE DETECTION
# ============================================================

log("\n12. INTEGRATION ISSUE DETECTION")
log("-" * 80)

# Issue 1:
# The selective utility permits NaN scores for
# ineligible records, whereas the statistical
# utility currently requires finite scores/losses
# for every record.

selective_module = (
    SCRIPT_DIR / "dshc_selective_policy.py"
)

statistical_module = (
    SCRIPT_DIR / "dshc_statistical_inference.py"
)

try:

    fixed_budget_risk(
        losses=[0.0, np.nan],
        scores=[0.2, np.nan],
        eligible=[1, 0],
        ids=["1", "2"],
        coverage=0.5
    )

    ineligible_nan_supported = True

except ValueError:

    ineligible_nan_supported = False

log(
    "Statistical utility handles undefined ineligible "
    f"scores: {ineligible_nan_supported}"
)

if not ineligible_nan_supported:

    register_blocker(
        "FB01",
        "Selective/statistical missing-value contract",
        (
            "Ineligible records may carry undefined "
            "action scores or losses, but the current "
            "statistical function rejects them."
        ),
        (
            "Implement eligibility-aware validation "
            "and test paired bootstrap behavior."
        )
    )

# Issue 2:
# The fine action can include independently
# predicted parents without predicted children.

fine_parent_only = construct_action_candidates(
    [parent],
    [],
    taxonomy["child_to_parent"]
)["FINE"]

if fine_parent_only == {parent}:

    register_blocker(
        "FB02",
        "Fine-action naming and eligibility semantics",
        (
            "The FINE candidate can be a parent-only "
            "prediction when no child is predicted."
        ),
        (
            "Define FINE as child-containing or rename "
            "it to the initial nonredundant prediction. "
            "Keep comparator eligibility consistent."
        )
    )

# Issue 3:
# The same calibration score may be used for
# probability recalibration and threshold search.

register_risk(
    "FR01",
    "Calibration reuse",
    (
        "Keep the primary fixed-budget analysis separate. "
        "Treat calibration-selected thresholds as empirical "
        "policies and evaluate them on held-out test groups."
    )
)

# Issue 4:
# AP and other nonlinear metrics may be affected
# by score differences across fitted outer models.

register_risk(
    "FR02",
    "Cross-fold probability comparability",
    (
        "Report fold-specific AP and pooled AP separately. "
        "Do not assume all fold-specific scores have "
        "identical calibration."
    )
)

# Issue 5:
# A deterministic requirement-ID tie break can
# correlate with dataset ordering or provenance.

register_risk(
    "FR03",
    "Identifier-based tie-breaking",
    (
        "Report tie frequency and perform a "
        "prespecified seeded tie-breaking sensitivity "
        "when extensive score ties occur."
    )
)

# ============================================================
# 13. ANNOTATION APPROVAL REVIEW
# ============================================================

log("\n13. ANNOTATION APPROVAL REVIEW")
log("-" * 80)

annotation = manifests["01"]

polarity_approved = annotation[
    "all_binary_polarities_approved"
]

version_policy_approved = annotation[
    "annotation_version_policy_finalized"
]

log(
    f"Binary polarity approved: {polarity_approved}"
)

log(
    "Annotation-version policy approved: "
    f"{version_policy_approved}"
)

log(
    "Codebook checksum matches: "
    f"{annotation['codebook_checksum_matches']}"
)

if not polarity_approved:

    register_blocker(
        "FB03",
        "Binary annotation polarity",
        (
            "Explicit numerical polarity evidence remains "
            "unapproved for conformance and singularity."
        ),
        (
            "Review original annotation documentation "
            "and record evidence-based approval."
        )
    )

if not version_policy_approved:

    register_blocker(
        "FB04",
        "Annotation-version suitability",
        (
            "Codebook checksum mismatch, singularity "
            "revisions and ambiguity reference differences "
            "remain documented but unresolved."
        ),
        (
            "Approve a version-specific analysis policy "
            "and retain mandatory sensitivity analyses."
        )
    )

register_risk(
    "FR04",
    "Non-conformance annotation validity",
    (
        "Evaluate the released annotation construct, "
        "not independently verified real-world defects."
    )
)

register_risk(
    "FR05",
    "Non-singularity annotation revisions",
    (
        "Keep non-singularity secondary and report "
        "unchanged consensus-preserved sensitivity."
    )
)

register_risk(
    "FR06",
    "Ambiguity reference-version disagreement",
    (
        "Keep ambiguity cue prediction exploratory "
        "and distinguish each reference version."
    )
)

# ============================================================
# 14. IMPLEMENTATION READINESS REVIEW
# ============================================================

log("\n14. IMPLEMENTATION READINESS REVIEW")
log("-" * 80)

implementation_register = [
    {
        "component": "Dataset validation",
        "status": "IMPLEMENTED"
    },
    {
        "component": "Classification target encoding",
        "status": "IMPLEMENTED"
    },
    {
        "component": "Provisional defect encoding",
        "status": "IMPLEMENTED_PROVISIONAL"
    },
    {
        "component": "Outer and nested partitions",
        "status": "IMPLEMENTED"
    },
    {
        "component": "Text control features",
        "status": "IMPLEMENTED"
    },
    {
        "component": "Classification evaluation utilities",
        "status": "IMPLEMENTED"
    },
    {
        "component": "Hierarchical decision loss",
        "status": "IMPLEMENTED_PROVISIONAL"
    },
    {
        "component": "Paired cluster bootstrap",
        "status": "IMPLEMENTED"
    },
    {
        "component": "Selective decision utilities",
        "status": "IMPLEMENTED_WITH_INTEGRATION_ISSUES"
    },
    {
        "component": "Baseline classifier training",
        "status": "NOT_IMPLEMENTED"
    },
    {
        "component": "Defect model training",
        "status": "NOT_IMPLEMENTED"
    },
    {
        "component": "Actual OOF prediction generation",
        "status": "NOT_IMPLEMENTED"
    },
    {
        "component": "Uncertainty feature computation",
        "status": "SPECIFIED_NOT_IMPLEMENTED"
    },
    {
        "component": "Adjusted association regression",
        "status": "SPECIFIED_NOT_IMPLEMENTED"
    },
    {
        "component": "Error-estimator training",
        "status": "SPECIFIED_NOT_IMPLEMENTED"
    },
    {
        "component": "Action-risk estimator fitting",
        "status": "SPECIFIED_NOT_IMPLEMENTED"
    },
    {
        "component": "Probability recalibration",
        "status": "SPECIFIED_NOT_IMPLEMENTED"
    },
    {
        "component": "Equal-component nonlinear metric weighting",
        "status": "PARTIALLY_IMPLEMENTED"
    },
    {
        "component": "Common-range selective AURC",
        "status": "SPECIFIED_NOT_IMPLEMENTED"
    }
]

log(
    pd.DataFrame(implementation_register)
    .to_string(index=False)
)

# These components belong to later experimental phases.
# They are not evidence that training has occurred.

register_risk(
    "FR07",
    "Prediction-only bootstrap intervals",
    (
        "Intervals remain conditional on fitted models "
        "and do not fully capture training variability."
    )
)

register_risk(
    "FR08",
    "Rare and unsupported labels",
    (
        "Retain the full taxonomy and report "
        "training-absent label diagnostics."
    )
)

register_risk(
    "FR09",
    "Full-corpus prior exploration",
    (
        "Describe the protocol as specified after "
        "dataset exploration, not independent preregistration."
    )
)

register_risk(
    "FR10",
    "Conditional research population",
    (
        "Restrict conclusions to known product-quality "
        "requirements within the investigated corpus."
    )
)

register_risk(
    "FR11",
    "Transformer computational budget",
    (
        "Verify hardware and development-only pilot "
        "runtime before approving the full budget."
    )
)

# ============================================================
# 15. PRETRAINING APPROVAL MATRIX
# ============================================================

log("\n15. PRETRAINING APPROVAL MATRIX")
log("-" * 80)

approval = read_csv(
    TABLE_DIR /
    "10_pretraining_approval_requirements.csv"
)

approval["technical_status"] = approval[
    "approval_id"
].map({
    "AP01": "VALIDATED",
    "AP02": "EVIDENCE_REVIEW_REQUIRED",
    "AP03": "LIMITATIONS_DOCUMENTED",
    "AP04": "CANDIDATE_VALIDATED",
    "AP05": "CANDIDATE_VALIDATED",
    "AP06": "CANDIDATE_VALIDATED",
    "AP07": "CANDIDATE_VALIDATED",
    "AP08": "SPECIFIED",
    "AP09": "IMPLEMENTED_PROVISIONAL",
    "AP10": "PARTIALLY_IMPLEMENTED",
    "AP11": "SPECIFIED",
    "AP12": "INTEGRATION_REVIEW_REQUIRED",
    "AP13": "CANDIDATE_FREEZE_ONLY"
})

approval["final_approval"] = np.where(
    approval["approval_id"].eq("AP01"),
    "APPROVED",
    "PENDING"
)

approval["approval_evidence"] = np.where(
    approval["approval_id"].eq("AP01"),
    "Structural and checksum validation",
    "Explicit review and documented decision required"
)

check(
    "Pretraining approval requirement count",
    len(approval) == 13
)

pending_approvals = int(
    approval["final_approval"].eq(
        "PENDING"
    ).sum()
)

log(
    approval[
        [
            "approval_id",
            "technical_status",
            "final_approval"
        ]
    ].to_string(index=False)
)

log(f"\nPending approvals: {pending_approvals}")

register_blocker(
    "FB05",
    "Final scientific protocol approval",
    (
        f"{pending_approvals} approval requirements "
        "remain pending."
    ),
    (
        "Review each requirement and document "
        "the accepted experimental policy."
    )
)

# ============================================================
# 16. CHECKSUM-BASED CANDIDATE FREEZE INVENTORY
# ============================================================

log("\n16. CANDIDATE FREEZE INVENTORY")
log("-" * 80)

# Fingerprint every relevant preparation artifact.
#
# Historical hashes establish preservation from
# earlier scripts. Newly fingerprinted files only
# establish their current state.

freeze_paths = set()

for folder in [
    SCRIPT_DIR,
    REPORT_DIR,
    TABLE_DIR,
    VALIDATED_DIR,
    SPLIT_DIR,
    PREP / "figures",
    PROTOCOL_DIR
]:

    for path in folder.rglob("*"):

        if not path.is_file():
            continue

        if "__pycache__" in path.parts:
            continue

        if path.suffix == ".pyc":
            continue

        # Exclude generated outputs from an earlier
        # execution of Script 11 to avoid circular hashes.

        if path.name.startswith("11_"):

            if path != Path(__file__).resolve():
                continue

        freeze_paths.add(path)

freeze_paths.add(SOURCE)

freeze_paths.add(
    ROOT / "dataset/raw/Promise++_full.csv"
)

freeze_paths.add(
    ROOT / "replication/Archive.zip"
)

freeze_paths.add(
    ROOT / "replication/replication_package.zip"
)

freeze_paths.update(
    ROOT / item["path"]
    for item in artifact_inventory
)

freeze_inventory = []

for path in sorted(freeze_paths):

    relative = str(
        path.relative_to(ROOT)
    )

    freeze_inventory.append({
        "path": relative,
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
        "verification_type": (
            "HISTORICAL_CHECKSUM_VERIFIED"
            if relative in artifact_register
            else "CURRENT_SNAPSHOT_ONLY"
        )
    })

inventory_digest = hashlib.sha256(
    json.dumps(
        freeze_inventory,
        sort_keys=True,
        ensure_ascii=False
    ).encode("utf-8")
).hexdigest()

log(
    f"Candidate snapshot artifacts: "
    f"{len(freeze_inventory)}"
)

log(f"Inventory SHA-256: {inventory_digest}")

# ============================================================
# 17. CONSOLIDATED READINESS DECISION
# ============================================================

log("\n17. CONSOLIDATED READINESS DECISION")
log("-" * 80)

check(
    "Source dataset remains unchanged",
    sha256(SOURCE) == source_hash
)

check(
    "No earlier manifest authorizes model training",
    all(
        manifest.get(
            "modeling_approved",
            False
        ) is False

        for manifest in manifests.values()
    )
)

check(
    "No earlier manifest reports model training",
    all(
        manifest.get(
            "model_training_performed",
            False
        ) is False

        for manifest in manifests.values()
    )
)

failed_checks = [
    item for item in CHECKS
    if item["status"] == "FAIL"
]

blocking_failures = [
    item for item in failed_checks
    if item["blocking"]
]

technical_validation_passed = (
    len(blocking_failures) == 0
)

candidate_snapshot_ready = (
    technical_validation_passed
)

# A candidate fingerprint does not constitute
# final dataset or scientific protocol approval.

dataset_frozen = False
protocol_finalized = False
modeling_approved = False

if technical_validation_passed:

    readiness = (
        "TECHNICALLY_VALIDATED_APPROVAL_PENDING"
    )

else:

    readiness = (
        "TECHNICAL_VALIDATION_FAILED"
    )

log(
    f"Technical validation checks: "
    f"{len(CHECKS)}"
)

log(
    f"Passed checks: "
    f"{len(CHECKS) - len(failed_checks)}"
)

log(
    f"Failed checks: "
    f"{len(failed_checks)}"
)

log(f"Open blockers: {len(BLOCKERS)}")
log(f"Documented risks: {len(RISKS)}")

log(f"\nReadiness decision: {readiness}")

# ============================================================
# 18. SAVE FINAL TECHNICAL AUDIT ARTIFACTS
# ============================================================

log("\n18. SAVE FINAL AUDIT ARTIFACTS")
log("-" * 80)

tables = {
    "11_manifest_inventory.csv":
        manifest_inventory,

    "11_historical_artifact_integrity.csv":
        artifact_inventory,

    "11_phase3_completion_inventory.csv":
        completion_inventory,

    "11_final_population_summary.csv":
        population_summary,

    "11_final_defect_encoding_summary.csv":
        defect_summary,

    "11_final_outer_partition_profile.csv":
        outer_profiles,

    "11_final_nested_partition_profile.csv":
        nested_df,

    "11_validation_test_reconciliation.csv":
        validation_summary,

    "11_final_validation_checks.csv":
        CHECKS,

    "11_implementation_readiness.csv":
        implementation_register,

    "11_open_blockers.csv":
        BLOCKERS,

    "11_methodological_risk_register.csv":
        RISKS,

    "11_pretraining_approval_matrix.csv":
        approval,

    "11_candidate_freeze_inventory.csv":
        freeze_inventory
}

for filename, data in tables.items():

    save_csv(
        TABLE_DIR / filename,
        data
    )

# ============================================================
# 19. CANDIDATE DATASET FREEZE MANIFEST
# ============================================================

candidate_freeze = {
    "research_name": "DSHC",

    "phase": 3,

    "script": "11",

    "created_at": datetime.now().isoformat(),

    "source_dataset": str(
        SOURCE.relative_to(ROOT)
    ),

    "source_dataset_sha256": source_hash,

    "snapshot_inventory_sha256": inventory_digest,

    "snapshot_artifact_count": len(
        freeze_inventory
    ),

    "snapshot_artifacts": freeze_inventory,

    "primary_population": {
        "records": len(primary),
        "projects": int(
            primary["projectID"].nunique()
        ),
        "leakage_components": int(
            test["leakage_group"].nunique()
        ),

        "task_scope": (
            "Conditional hierarchical classification "
            "of known product-quality requirements"
        )
    },

    "taxonomy": {
        "parents": len(PARENT_COLUMNS),
        "children": len(CHILD_COLUMNS),
        "observed_children": int(
            (Y_CHILD.sum(axis=0) > 0).sum()
        ),
        "unsupported_children": zero_support
    },

    "partitions": {
        "outer_folds": 3,
        "crossfit_folds": 3,
        "nested_tuning_folds": 3,
        "nested_partition_designs": 45,
        "primary_oof_slots": len(oof)
    },

    "primary_hypotheses": [
        "H1", "H2", "H3"
    ],

    "exploratory_hypotheses": ["H4"],

    "primary_error_comparison": [
        "E03", "E04"
    ],

    "primary_selective_comparison": [
        "S04", "S05"
    ],

    "primary_selective_coverage": (
        practical["H3_primary_coverage"]
    ),

    "technical_validation_passed": (
        technical_validation_passed
    ),

    "candidate_snapshot_ready": (
        candidate_snapshot_ready
    ),

    "candidate_snapshot_is_immutable": False,

    "pending_approvals": pending_approvals,

    "open_blockers": BLOCKERS,

    "binary_polarities_approved": (
        polarity_approved
    ),

    "annotation_version_policy_finalized": (
        version_policy_approved
    ),

    "dataset_frozen": dataset_frozen,

    "experimental_protocol_finalized": (
        protocol_finalized
    ),

    "modeling_approved": modeling_approved,

    "model_training_performed": False,

    "empirical_hypotheses_tested": False
}

candidate_path = (
    VALIDATED_DIR /
    "11_candidate_dataset_freeze_manifest.json"
)

save_json(
    candidate_path,
    candidate_freeze
)

# ============================================================
# 20. CONSOLIDATED PROTOCOL DOCUMENT
# ============================================================

log("\n19. CONSOLIDATED PROTOCOL DOCUMENT")
log("-" * 80)

protocol_path = (
    PROTOCOL_DIR /
    "11_consolidated_experimental_protocol.md"
)

protocol_lines = [
    "# DSHC Research",
    "",
    "## Consolidated Experimental Protocol",
    "",
    f"Status: {readiness}",
    "",
    "## Research scope",
    "",
    (
        "Defect-informed selective hierarchical software "
        "requirements classification across unseen projects."
    ),
    "",
    (
        "The study investigates a conditional classification "
        "task involving known product-quality requirements."
    ),
    "",
    "## Dataset",
    "",
    f"- Primary requirements: {len(primary)}",
    "- Primary projects: 82",
    "- Primary leakage components: 75",
    "- Parent characteristics: 9",
    "- Documented child categories: 40",
    "- Observed child categories: 39",
    "- Unsupported child category: SF.SIN",
    "",
    "## Experimental design",
    "",
    "- Three leakage-controlled outer folds.",
    "- Reserved calibration groups in each outer fold.",
    "- Three development cross-fitting folds.",
    "- Three nested tuning folds.",
    "- 2,573 primary OOF prediction slots.",
    "- No gold annotation inputs in operational estimators.",
    "",
    "## Primary research comparisons",
    "",
    "- H1: Adjusted non-conformance/error risk difference.",
    "- H2: Average precision improvement, E04 versus E03.",
    "- H3: Hierarchical risk reduction, S05 versus S04.",
    "- H4: Exploratory joint learning comparison.",
    "",
    "## Statistical evaluation",
    "",
    "- Paired fold-stratified leakage-component bootstrap.",
    "- Proposed 10,000 bootstrap replicates.",
    "- Ordinary 95% confidence intervals.",
    "- Adjusted intervals for three primary estimands.",
    "- No causal or formal risk-guarantee claims.",
    "",
    "## Candidate selective policy",
    "",
    "- Fine-grained prediction.",
    "- Parent-level back-off.",
    "- Defer for review.",
    "- Separate action-specific expected loss estimators.",
    "- Primary matched coverage of 80%.",
    "",
    "## Outstanding approval requirements",
    ""
]

for _, row in approval.iterrows():

    protocol_lines.append(
        f"- {row['approval_id']}: "
        f"{row['requirement']} "
        f"({row['final_approval']})"
    )

protocol_lines.extend([
    "",
    "## Open integration and approval blockers",
    ""
])

for item in BLOCKERS:

    protocol_lines.extend([
        f"### {item['blocker_id']}: {item['issue']}",
        "",
        item["evidence"],
        "",
        f"Required action: {item['required_action']}",
        ""
    ])

protocol_lines.extend([
    "## Methodological limitations",
    ""
])

for item in RISKS:

    protocol_lines.append(
        f"- {item['risk_id']}: "
        f"{item['issue']}. "
        f"{item['mitigation']}"
    )

protocol_lines.extend([
    "",
    "## Freeze status",
    "",
    (
        "A checksum-based candidate snapshot exists. "
        "It is not an approved immutable dataset release."
    ),
    "",
    "Final dataset freeze: PENDING.",
    "",
    "Final experimental protocol approval: PENDING.",
    "",
    "Modeling approval: PENDING.",
    "",
    "No empirical models have been trained."
])

protocol_path.write_text(
    "\n".join(protocol_lines) + "\n",
    encoding="utf-8"
)

SAVED.append(protocol_path)

# ============================================================
# 21. FINAL PHASE 3 READINESS MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",
    "phase": 3,
    "script": "11",

    "created_at": datetime.now().isoformat(),

    "source_dataset_sha256": source_hash,

    "previous_manifests_verified": len(
        manifests
    ),

    "historical_artifacts_verified": len(
        artifact_inventory
    ),

    "candidate_snapshot_artifacts": len(
        freeze_inventory
    ),

    "historical_synthetic_validation_tests": sum(
        item["tests"]
        for item in validation_summary
    ),

    "final_technical_validation_checks": len(
        CHECKS
    ),

    "final_validation_passed_checks": (
        len(CHECKS) - len(failed_checks)
    ),

    "final_validation_failed_checks": len(
        failed_checks
    ),

    "open_blocker_count": len(BLOCKERS),

    "documented_risk_count": len(RISKS),

    "pending_approval_count": (
        pending_approvals
    ),

    "phase3_planned_script_sequence_completed": True,

    "technical_validation_passed": (
        technical_validation_passed
    ),

    "candidate_snapshot_ready": (
        candidate_snapshot_ready
    ),

    "phase3_scientifically_approved": False,

    "binary_polarities_approved": (
        polarity_approved
    ),

    "annotation_version_policy_finalized": (
        version_policy_approved
    ),

    "dataset_frozen": False,

    "experimental_protocol_finalized": False,

    "modeling_approved": False,

    "model_training_performed": False,

    "actual_oof_predictions_generated": False,

    "empirical_hypotheses_tested": False,

    "formal_statistical_power_established": False,

    "formal_risk_guarantee_established": False,

    "readiness_decision": readiness,

    "candidate_freeze_manifest": str(
        candidate_path.relative_to(ROOT)
    ),

    "candidate_freeze_manifest_sha256": (
        sha256(candidate_path)
    ),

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
    "11_final_protocol_readiness_manifest.json"
)

save_json(
    manifest_path,
    manifest
)

# ============================================================
# 22. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("11 | FINAL PHASE 3 READINESS SUMMARY")
log("=" * 80)

log("Research name                  : DSHC")
log("Planned scripts                : 12/12")

log(
    "Previous manifests verified    : "
    f"{len(manifests)}"
)

log(
    "Historical artifacts verified  : "
    f"{len(artifact_inventory)}"
)

log(
    "Candidate snapshot artifacts   : "
    f"{len(freeze_inventory)}"
)

log(
    "Historical validation tests    : "
    f"{manifest['historical_synthetic_validation_tests']}"
)

log(
    "Final technical checks          : "
    f"{len(CHECKS)}"
)

log(
    "Passed technical checks         : "
    f"{len(CHECKS) - len(failed_checks)}"
)

log(
    "Failed technical checks         : "
    f"{len(failed_checks)}"
)

log(f"Primary requirements           : {len(primary)}")
log("Primary projects               : 82")
log("Primary leakage components     : 75")
log("Parent dimensions              : 9")
log("Child dimensions               : 40")
log("Outer folds                    : 3")
log("Nested designs                 : 45")
log(f"Primary OOF slots              : {len(oof)}")
log(f"Open blockers                  : {len(BLOCKERS)}")
log(f"Pending approvals              : {pending_approvals}")
log(f"Documented risks               : {len(RISKS)}")

log("\nOPEN BLOCKERS")

for item in BLOCKERS:

    log(
        f"{item['blocker_id']} | "
        f"{item['issue']}"
    )

log("\nFINAL RESEARCH STATUS")

log(
    "Technical validation           : "
    f"{'PASS' if technical_validation_passed else 'FAIL'}"
)

log(
    "Candidate snapshot             : "
    f"{'READY' if candidate_snapshot_ready else 'NOT READY'}"
)

log("Planned Phase 3 script sequence: COMPLETED")
log("Final scientific approval      : PENDING")
log("Binary polarity approval       : PENDING")
log("Final dataset freeze           : PENDING")
log("Final protocol approval         : PENDING")
log("Modeling approval              : PENDING")
log("Model training                 : NO")
log("Actual OOF predictions         : NO")
log("Empirical hypotheses tested    : NO")
log("Formal statistical power       : NOT ESTABLISHED")
log("Formal risk guarantees         : NOT ESTABLISHED")
log(f"\nREADINESS DECISION: {readiness}")

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED:

    log(str(path.relative_to(ROOT)))

report_path = (
    REPORT_DIR /
    "11_final_protocol_validation_dataset_freeze_report.txt"
)

log(str(report_path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("11 | FINAL PHASE 3 TECHNICAL AUDIT COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)

if not technical_validation_passed:

    sys.exit(1)
