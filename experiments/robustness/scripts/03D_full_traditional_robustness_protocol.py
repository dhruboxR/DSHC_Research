from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.cwd()

WORK = ROOT / "experiments/robustness"

FROZEN = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

CONFIGS = WORK / "configs"
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"
REPORTS = WORK / "outputs/reports"

for directory in [CONFIGS, TABLES, VALIDATED, REPORTS]:
    directory.mkdir(parents=True, exist_ok=True)

SCRIPT = "03D"

parser = argparse.ArgumentParser()
parser.add_argument(
    "--approve-full",
    action="store_true"
)
args = parser.parse_args()

CHECKS = []
VERIFIED = {}


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL"
    })

    if not passed:
        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def relative(path):
    return str(path.relative_to(ROOT))


def verify(path):

    check(
        f"Artifact exists: {relative(path)}",
        path.is_file()
    )

    VERIFIED[relative(path)] = sha256(path)


def find_unique(directory, pattern):

    matches = sorted(directory.rglob(pattern))

    check(
        f"Unique artifact: {pattern}",
        len(matches) == 1
    )

    return matches[0]


def save_json(path, value):

    path.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


def read_partition(path):

    return pd.read_csv(
        path,
        dtype={
            "requirementID": str,
            "projectID": str,
            "leakage_group": str
        }
    )


def find_column(frame, alternatives):

    matches = [
        column
        for column in alternatives
        if column in frame.columns
    ]

    if not matches:
        raise RuntimeError(
            f"Required column missing: {alternatives}"
        )

    return matches[0]


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 8 | ABLATION AND ROBUSTNESS EVALUATION")
print("03D | FULL TRADITIONAL ROBUSTNESS PROTOCOL")
print("=" * 72)


# ============================================================
# 1. INHERITED EVIDENCE
# ============================================================

pilot_manifest_path = find_unique(
    VALIDATED,
    "03C*manifest.json"
)

pilot_results_path = find_unique(
    TABLES,
    "03C*classification_profiles.csv"
)

selected_c_path = find_unique(
    TABLES,
    "03B*selected_C.csv"
)

baseline_amendment_path = (
    ROOT
    / "experiments/baselines/configs"
    / "10_approved_baseline_amendment.json"
)

pilot_source_path = (
    WORK
    / "scripts"
    / "03C_traditional_classifier_pilot.py"
)

for path in [
    pilot_manifest_path,
    pilot_results_path,
    selected_c_path,
    baseline_amendment_path,
    pilot_source_path
]:
    verify(path)

pilot_manifest = json.loads(
    pilot_manifest_path.read_text()
)

check(
    "Pilot manifest is readable",
    isinstance(pilot_manifest, dict)
    and bool(pilot_manifest)
)

amendment = json.loads(
    baseline_amendment_path.read_text()
)

check(
    "Scientific baseline amendment approved",
    amendment["researcher_explicit_approval"] is True
)

check(
    "Primary classifier remains B02",
    amendment["primary_classifier"] == "B02"
)

check(
    "Primary defect predictor remains D02",
    amendment["primary_defect_predictor"] == "D02"
)

check(
    "Primary threshold unchanged",
    amendment["classification_threshold"] == 0.5
)

check(
    "Outer test authorization absent",
    amendment["outer_test_execution_authorized"] is False
)

check(
    "Calibration authorization absent",
    amendment[
        "reserved_calibration_access_authorized"
    ] is False
)


# ============================================================
# 2. FROZEN RELEASE INTEGRITY
# ============================================================

expected_manifest_hash = amendment[
    "frozen_release_manifest_sha256"
]

expected_inventory_hash = amendment[
    "frozen_inventory_sha256"
]


release_path = FROZEN / "DSHC_v1_release_manifest.json"

verify(release_path)

check(
    "Frozen release manifest checksum verified",
    sha256(release_path) == expected_manifest_hash
)

release = json.loads(
    release_path.read_text(encoding="utf-8")
)

inventory = release["artifacts"]

inventory_digest = hashlib.sha256(
    json.dumps(
        inventory,
        sort_keys=True,
        ensure_ascii=False
    ).encode("utf-8")
).hexdigest()


check(
    "Frozen inventory checksum verified",
    inventory_digest
    == release["inventory_sha256"]
    == expected_inventory_hash
)

check(
    "Frozen inventory contains 422 artifacts",
    len(inventory) == 422
    and release["artifact_count"] == 422
)

inventory_entries = []

for artifact in inventory:

    artifact_path = Path(artifact["path"])

    check(
        f"Safe frozen artifact path: {artifact_path}",
        not artifact_path.is_absolute()
        and ".." not in artifact_path.parts
    )

    inventory_entries.append(
        (
            artifact["path"],
            artifact["sha256"]
        )
    )

frozen_verified = {}

for stored_path, expected in inventory_entries:

    if isinstance(expected, dict):
        expected = expected["sha256"]

    stored_path = Path(str(stored_path))

    candidates = {
        (FROZEN / stored_path).resolve(),
        (ROOT / stored_path).resolve()
    }

    candidates = [
        path for path in candidates
        if path.is_file()
        and path.is_relative_to(FROZEN.resolve())
    ]

    matches = [
        path for path in candidates
        if sha256(path) == expected
    ]

    check(
        f"Frozen artifact verified: {stored_path}",
        len(matches) == 1
    )

    frozen_verified[
        relative(matches[0])
    ] = expected

check(
    "All 422 frozen artifacts verified",
    len(frozen_verified) == 422
)


# ============================================================
# 3. REGISTERED PILOT RESULTS
# ============================================================

pilot_results = pd.read_csv(
    pilot_results_path
)

required_configs = {
    "B02",
    "R-B01",
    "R-B02",
    "R-B03"
}

check(
    "All four pilot configurations available",
    set(pilot_results["configuration"])
    == required_configs
)

check(
    "Unique pilot configurations",
    pilot_results["configuration"].is_unique
)

pilot = pilot_results.set_index(
    "configuration"
)

for config in required_configs:

    for metric in [
        "child_micro_f1",
        "child_macro_f1",
        "maximum_automated_coverage"
    ]:

        value = float(pilot.loc[config, metric])

        check(
            f"Valid pilot metric: {config}/{metric}",
            0 <= value <= 1
        )

check(
    "Original B02 pilot reproduced",
    abs(
        float(pilot.loc["B02", "child_micro_f1"])
        - 0.31522
    ) < 0.00002
)

check(
    "Weighted threshold-tuned pilot improvement",
    pilot.loc["R-B03", "child_micro_f1"]
    > pilot.loc["B02", "child_micro_f1"]
)

for config in ["R-B02", "R-B03"]:

    check(
        f"Pilot 80% coverage feasible: {config}",
        pilot.loc[
            config,
            "maximum_automated_coverage"
        ] >= 0.80
    )


# ============================================================
# 4. FROZEN PARTITION SOURCES
# ============================================================

crossfit_path = find_unique(
    FROZEN,
    "06_crossfit_assignments.csv"
)

nested_path = find_unique(
    FROZEN,
    "06_nested_base_tuning_assignments.csv"
)

slots_path = find_unique(
    FROZEN,
    "06_primary_oof_prediction_slots.csv"
)

for path in [
    crossfit_path,
    nested_path,
    slots_path
]:

    check(
        f"Partition source in frozen inventory: {path.name}",
        relative(path) in frozen_verified
    )

crossfit = read_partition(crossfit_path)
nested = read_partition(nested_path)
slots = read_partition(slots_path)

check(
    "Expected primary development slots",
    len(slots) == 2573
)

check(
    "Unique OOF slots within outer folds",
    not slots.duplicated(
        ["outer_fold", "requirementID"]
    ).any()
)

crossfit_column = find_column(
    crossfit,
    ["crossfit_fold", "crossfit_id"]
)

nested_crossfit_column = find_column(
    nested,
    ["crossfit_fold", "crossfit_id"]
)

slot_crossfit_column = find_column(
    slots,
    ["crossfit_fold", "crossfit_id"]
)

tuning_column = find_column(
    nested,
    ["tuning_fold", "tuning_id"]
)


# ============================================================
# 5. RECOVER MATCHED B02 C VALUES
# ============================================================

selected_c = pd.read_csv(
    selected_c_path
)

c_column = find_column(
    selected_c,
    ["selected_C", "selected_c", "C"]
)

c_crossfit_column = find_column(
    selected_c,
    ["crossfit_fold", "crossfit_id"]
)


def recover_c(outer, split):

    rows = selected_c[
        (
            selected_c["outer_fold"].astype(str)
            == str(outer)
        )
        &
        (
            selected_c[c_crossfit_column].astype(str)
            == str(split)
        )
    ]

    check(
        f"Unique selected C: {outer}/{split}",
        len(rows) == 1
    )

    value = float(rows.iloc[0][c_column])

    check(
        f"Registered C: {outer}/{split}",
        value in [0.1, 1.0, 10.0]
    )

    return value


# ============================================================
# 6. PARTITION ISOLATION AND BUDGET
# ============================================================

profiles = []
nested_profiles = []

LABEL_DIMENSIONS = 49
WEIGHTING_CONDITIONS = 2

expected_holdout_sizes = {
    1: 860,
    2: 934,
    3: 779
}


def identifiers(frame):

    return set(
        frame["requirementID"].astype(str)
    )


def check_isolation(train, validation, context):

    for column in [
        "requirementID",
        "projectID",
        "leakage_group"
    ]:

        check(
            f"{context}: {column} isolation",
            set(train[column]).isdisjoint(
                set(validation[column])
            )
        )


for outer in [1, 2, 3]:

    outer_slots = slots[
        slots["outer_fold"].astype(str)
        == str(outer)
    ].copy()

    primary_ids = identifiers(outer_slots)

    check(
        f"Outer {outer}: primary development size",
        len(primary_ids)
        == expected_holdout_sizes[outer]
    )

    accumulated_holdout = set()

    for split in [1, 2, 3]:

        context = f"Outer {outer}/Crossfit {split}"

        assignment = crossfit[
            (
                crossfit["outer_fold"].astype(str)
                == str(outer)
            )
            &
            (
                crossfit[crossfit_column].astype(str)
                == str(split)
            )
            &
            (
                crossfit["requirementID"].isin(primary_ids)
            )
        ].copy()

        fit = assignment[
            assignment["role"] == "crossfit_fit"
        ]

        holdout = assignment[
            assignment["role"] == "crossfit_holdout"
        ]

        fit_ids = identifiers(fit)
        holdout_ids = identifiers(holdout)

        check(
            f"{context}: nonempty partitions",
            len(fit) > 0 and len(holdout) > 0
        )

        check(
            f"{context}: unique fit identifiers",
            len(fit) == len(fit_ids)
        )

        check(
            f"{context}: unique holdout identifiers",
            len(holdout) == len(holdout_ids)
        )

        check(
            f"{context}: complete primary partition",
            fit_ids | holdout_ids == primary_ids
        )

        check_isolation(
            fit,
            holdout,
            context
        )

        expected_slots = outer_slots[
            outer_slots[
                slot_crossfit_column
            ].astype(str) == str(split)
        ]

        check(
            f"{context}: frozen OOF alignment",
            holdout_ids == identifiers(expected_slots)
        )

        check(
            f"{context}: crossfit holdouts disjoint",
            accumulated_holdout.isdisjoint(
                holdout_ids
            )
        )

        accumulated_holdout.update(
            holdout_ids
        )

        selected_C = recover_c(
            outer,
            split
        )

        accumulated_nested = set()

        for tuning in [1, 2, 3]:

            tuning_context = (
                f"{context}/Tuning {tuning}"
            )

            subset = nested[
                (
                    nested["outer_fold"].astype(str)
                    == str(outer)
                )
                &
                (
                    nested[
                        nested_crossfit_column
                    ].astype(str) == str(split)
                )
                &
                (
                    nested[tuning_column].astype(str)
                    == str(tuning)
                )
                &
                (
                    nested["requirementID"].isin(
                        primary_ids
                    )
                )
            ].copy()

            tuning_fit = subset[
                subset["role"] == "tuning_fit"
            ]

            tuning_validation = subset[
                subset["role"] == "tuning_validation"
            ]

            train_ids = identifiers(
                tuning_fit
            )

            validation_ids = identifiers(
                tuning_validation
            )

            check(
                f"{tuning_context}: nonempty partitions",
                len(train_ids) > 0
                and len(validation_ids) > 0
            )

            check(
                f"{tuning_context}: unique identifiers",
                len(tuning_fit) == len(train_ids)
                and
                len(tuning_validation)
                == len(validation_ids)
            )

            check(
                f"{tuning_context}: nested population",
                train_ids | validation_ids
                == fit_ids
            )

            check_isolation(
                tuning_fit,
                tuning_validation,
                tuning_context
            )

            check(
                f"{tuning_context}: crossfit holdout excluded",
                (
                    train_ids | validation_ids
                ).isdisjoint(holdout_ids)
            )

            check(
                f"{tuning_context}: validation uniqueness",
                accumulated_nested.isdisjoint(
                    validation_ids
                )
            )

            accumulated_nested.update(
                validation_ids
            )

            nested_profiles.append({
                "outer_fold": outer,
                "crossfit_fold": split,
                "tuning_fold": tuning,
                "fit_records": len(tuning_fit),
                "validation_records": len(
                    tuning_validation
                ),
                "selected_C": selected_C,
                "maximum_binary_fits": (
                    LABEL_DIMENSIONS
                    * WEIGHTING_CONDITIONS
                )
            })

        check(
            f"{context}: complete nested validation coverage",
            accumulated_nested == fit_ids
        )

        profiles.append({
            "outer_fold": outer,
            "crossfit_fold": split,
            "fit_records": len(fit),
            "holdout_records": len(holdout),
            "nested_folds": 3,
            "selected_C": selected_C,
            "maximum_binary_fits": (
                LABEL_DIMENSIONS
                * WEIGHTING_CONDITIONS
                * 4
            )
        })

    check(
        f"Outer {outer}: complete OOF coverage",
        accumulated_holdout == primary_ids
    )

profiles = pd.DataFrame(profiles)
nested_profiles = pd.DataFrame(nested_profiles)

check(
    "Nine crossfit partitions validated",
    len(profiles) == 9
)

check(
    "27 nested tuning partitions validated",
    len(nested_profiles) == 27
)

check(
    "Complete development OOF quota",
    profiles["holdout_records"].sum() == 2573
)

maximum_fits = int(
    profiles["maximum_binary_fits"].sum()
)

check(
    "Full robustness fit ceiling",
    maximum_fits == 3528
)


# ============================================================
# 7. MATCHED CONFIGURATIONS
# ============================================================

configurations = [
    {
        "configuration": "B02",
        "class_weight": None,
        "threshold_policy": "FIXED",
        "fixed_threshold": 0.5
    },
    {
        "configuration": "R-B01",
        "class_weight": "balanced",
        "threshold_policy": "FIXED",
        "fixed_threshold": 0.5
    },
    {
        "configuration": "R-B02",
        "class_weight": None,
        "threshold_policy": "NESTED_GLOBAL",
        "fixed_threshold": None
    },
    {
        "configuration": "R-B03",
        "class_weight": "balanced",
        "threshold_policy": "NESTED_GLOBAL",
        "fixed_threshold": None
    }
]

comparisons = [
    {
        "comparison": "RC01",
        "reference": "B02",
        "candidate": "R-B01",
        "factor": "Class weighting at threshold 0.5"
    },
    {
        "comparison": "RC02",
        "reference": "B02",
        "candidate": "R-B02",
        "factor": "Nested threshold selection"
    },
    {
        "comparison": "RC03",
        "reference": "R-B01",
        "candidate": "R-B03",
        "factor": "Threshold selection with weighting"
    },
    {
        "comparison": "RC04",
        "reference": "R-B02",
        "candidate": "R-B03",
        "factor": "Weighting under nested threshold selection"
    },
    {
        "comparison": "RC05",
        "reference": "B02",
        "candidate": "R-B03",
        "factor": "Combined weighting and threshold selection"
    }
]

threshold_grid = [
    round(i / 100, 2)
    for i in range(10, 91, 5)
]

check(
    "Registered threshold grid",
    len(threshold_grid) == 17
    and 0.5 in threshold_grid
)

check(
    "Five matched robustness comparisons",
    len(comparisons) == 5
)


# ============================================================
# 8. REGISTER AUTHORIZATION CONTRACT
# ============================================================

authorization_path = (
    CONFIGS
    / "03D_full_traditional_robustness_authorization.json"
)

execution_manifests = list(
    VALIDATED.glob("03E*manifest.json")
)

check(
    "No completed full robustness execution overwritten",
    len(execution_manifests) == 0
)

if authorization_path.exists():

    previous = json.loads(
        authorization_path.read_text()
    )

    check(
        "Existing approval is not revoked",
        not previous.get(
            "full_robustness_training_authorized",
            False
        )
        or args.approve_full
    )

authorization = {
    "research_name": "DSHC",
    "phase": 8,
    "script": "03D",
    "protocol_id": "DSHC_v1_Traditional_Robustness_01",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "researcher_explicit_approval": args.approve_full,

    "full_robustness_training_authorized": (
        args.approve_full
    ),

    "execution_scope": (
        "PRIMARY_DEVELOPMENT_CROSSFIT_ONLY"
    ),

    "research_role": "EXPLORATORY_ROBUSTNESS",

    "primary_classifier": "B02",
    "primary_defect_predictor": "D02",
    "primary_threshold": 0.5,
    "primary_coverage_target": 0.80,

    "configurations": configurations,
    "matched_comparisons": comparisons,

    "outer_folds": [1, 2, 3],
    "crossfit_folds_per_outer_fold": 3,
    "nested_tuning_folds_per_crossfit": 3,

    "classification_dimensions": 49,
    "parent_dimensions": 9,
    "child_dimensions": 40,

    "C_selection": "REUSE_MATCHED_B02_C",
    "C_reoptimization_allowed": False,

    "threshold_selection": {
        "grid": threshold_grid,
        "metric": "mean_inner_validation_child_micro_f1",
        "scope": "CURRENT_NESTED_VALIDATION_ONLY",
        "global_threshold": True,
        "tie_break": [
            "CLOSEST_TO_0.5",
            "HIGHER_THRESHOLD"
        ],
        "tie_tolerance": 1e-12,
        "decision_rule": "PROBABILITY_GREATER_THAN_OR_EQUAL",
        "crossfit_holdout_selection_allowed": False
    },

    "training_rules": {
        "tfidf_fit_scope": "CURRENT_TRAINING_PARTITION_ONLY",
        "weight_calculation_scope": "CURRENT_TRAINING_PARTITION_ONLY",
        "constant_target_fallback": True,
        "reuse_fitted_probabilities_across_thresholds": True,
        "top_k_prediction_allowed": False,
        "gold_defect_operational_inputs": False,
        "one_model_per_label": True,
        "refit_after_nested_selection": True,
        "pilot_split_rerun": True,
        "mandatory_B02_reproduction": True
    },

    "computational_budget": {
        "maximum_binary_model_fits": maximum_fits,
        "maximum_binary_fits_per_crossfit": 392,
        "maximum_runtime_seconds": 600,
        "cpu_threads": 1,
        "gpu_training": False
    },

    "expected_oof_slots_per_configuration": 2573,
    "expected_total_prediction_rows": 10292,

    "outer_final_refit_authorized": False,
    "transformer_training_authorized": False,
    "joint_model_training_authorized": False,
    "downstream_error_estimator_training_authorized": False,
    "reserved_calibration_access_authorized": False,
    "outer_test_access_authorized": False,
    "formal_hypothesis_testing_authorized": False,

    "primary_hypotheses_modified": False,
    "primary_classifier_replaced": False,
    "primary_threshold_modified": False,
    "primary_coverage_modified": False,
    "frozen_dataset_modified": False,
    "model_training_performed": False,

    "source_fingerprints": VERIFIED,
    "frozen_artifact_count": len(frozen_verified)
}


# ============================================================
# 9. SAVE ARTIFACTS
# ============================================================

profiles_path = (
    TABLES
    / "03D_full_crossfit_training_budget.csv"
)

nested_profiles_path = (
    TABLES
    / "03D_nested_partition_profiles.csv"
)

configurations_path = (
    TABLES
    / "03D_registered_classifier_configurations.csv"
)

comparisons_path = (
    TABLES
    / "03D_matched_robustness_comparisons.csv"
)

checks_path = (
    TABLES
    / "03D_protocol_validation_checks.csv"
)

profiles.to_csv(
    profiles_path,
    index=False
)

nested_profiles.to_csv(
    nested_profiles_path,
    index=False
)

pd.DataFrame(configurations).to_csv(
    configurations_path,
    index=False
)

pd.DataFrame(comparisons).to_csv(
    comparisons_path,
    index=False
)

check(
    "Frozen artifacts remain unchanged",
    all(
        sha256(ROOT / path) == checksum
        for path, checksum in frozen_verified.items()
    )
)

check(
    "Inherited source artifacts remain unchanged",
    all(
        sha256(ROOT / path) == checksum
        for path, checksum in VERIFIED.items()
    )
)

pd.DataFrame(CHECKS).to_csv(
    checks_path,
    index=False
)

save_json(
    authorization_path,
    authorization
)

approval_status = (
    "AUTHORIZED"
    if args.approve_full
    else "PENDING APPROVAL"
)

summary = f"""
========================================================================
03D | FINAL FULL TRADITIONAL ROBUSTNESS PROTOCOL SUMMARY
========================================================================
Source artifacts checked     : {len(VERIFIED)}
Frozen artifacts verified    : {len(frozen_verified)}
Crossfit partitions          : {len(profiles)}
Nested tuning partitions     : {len(nested_profiles)}
Classifier configurations    : {len(configurations)}
Matched comparisons          : {len(comparisons)}
Threshold candidates         : {len(threshold_grid)}
Expected OOF slots/config    : 2573
Expected prediction rows     : 10292
Maximum binary model fits    : {maximum_fits}
Runtime ceiling seconds      : 600
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

RESEARCH STATUS
Traditional protocol          : REGISTERED
Partition isolation           : VALIDATED
B02 selected C values         : RECONCILED
Full robustness training      : {approval_status}
Actual model training         : NO
Primary classifier            : B02 PRESERVED
Primary threshold             : 0.5 PRESERVED
Primary coverage target       : 80% PRESERVED
Transformer training          : BLOCKED
Primary hypotheses H1/H2/H3    : UNTESTED
Formal hypothesis testing     : BLOCKED
Reserved calibration access   : BLOCKED
Outer test access              : BLOCKED
Frozen artifacts modified      : NO
"""

report_path = (
    REPORTS
    / "03D_full_traditional_robustness_protocol_report.txt"
)

report_path.write_text(
    summary,
    encoding="utf-8"
)

exported = [
    authorization_path,
    profiles_path,
    nested_profiles_path,
    configurations_path,
    comparisons_path,
    checks_path,
    report_path
]

manifest = {
    "script": "03D",
    "validation_passed": True,
    "protocol_registered": True,
    "full_robustness_training_authorized": (
        args.approve_full
    ),
    "research_role": "EXPLORATORY_ROBUSTNESS",
    "frozen_artifacts_verified": len(frozen_verified),
    "crossfit_partitions": 9,
    "nested_tuning_partitions": 27,
    "maximum_binary_fits": maximum_fits,
    "validation_checks": len(CHECKS),
    "failed_validation_checks": 0,
    "model_training_performed": False,
    "outer_test_accessed": False,
    "calibration_accessed": False,
    "inherited_artifacts": VERIFIED,
    "exported_artifacts": {
        relative(path): sha256(path)
        for path in exported
    }
}

save_json(
    VALIDATED
    / "03D_full_traditional_robustness_protocol_manifest.json",
    manifest
)

print(summary)
