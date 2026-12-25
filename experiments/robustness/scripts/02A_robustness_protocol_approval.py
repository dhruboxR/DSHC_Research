from pathlib import Path
from datetime import datetime, timezone
from decimal import Decimal
import argparse
import hashlib
import json

import pandas as pd


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

BASE = ROOT / "experiments/baselines"
ASSOC = ROOT / "experiments/defect_error_association"
ERROR = ROOT / "experiments/error_prediction"
SELECT = ROOT / "experiments/selective_classification"
WORK = ROOT / "experiments/robustness"

OUT = WORK / "outputs"
V = OUT / "validated"
T = OUT / "tables"
C = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

CHECKS, SAVED, VERIFIED = [], [], {}

parser = argparse.ArgumentParser()

parser.add_argument(
    "--approve-pilot",
    action="store_true"
)

args = parser.parse_args()
APPROVED = args.approve_pilot


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL"
    })

    if not passed:
        raise RuntimeError(name)


def save_csv(path, data):

    pd.DataFrame(data).to_csv(path, index=False)
    SAVED.append(path)


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )
    )

    SAVED.append(path)


def verified_file(path):

    relative = str(path.relative_to(ROOT))

    check(
        f"Verified source: {relative}",
        relative in VERIFIED
        and sha256(path) == VERIFIED[relative]
    )

    return path


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 8 | ABLATION AND ROBUSTNESS EVALUATION")
print("02A | ROBUSTNESS PROTOCOL RECONCILIATION")
print("=" * 72)


# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

check(
    "No subsequent Phase 8 manifests",
    not any(
        p.name[:2].isdigit()
        and int(p.name[:2]) >= 3
        for p in V.glob("*manifest.json")
    )
)

collections = {}

for phase, directory in [
    ("phase4", BASE / "outputs/validated"),
    ("phase5", ASSOC / "outputs/validated"),
    ("phase6", ERROR / "outputs/validated"),
    ("phase7", SELECT / "outputs/validated"),
    ("phase8", V)
]:

    manifests = {}

    for path in sorted(directory.glob("*manifest.json")):

        if phase == "phase8" and path.name.startswith("02A_"):
            continue

        manifest = read_json(path)

        if "exported_artifacts" not in manifest:
            continue

        script = str(manifest["script"])

        check(
            f"{phase}/{script}: validation passed",
            manifest["all_validation_checks_passed"]
        )

        check(
            f"{phase}/{script}: unique manifest",
            script not in manifests
        )

        manifests[script] = manifest

        for artifact in manifest["exported_artifacts"]:

            relative = artifact["path"]
            expected = artifact["sha256"]

            check(
                f"Artifact integrity: {relative}",
                sha256(ROOT / relative) == expected
            )

            if relative in VERIFIED:

                check(
                    f"Consistent checksum: {relative}",
                    VERIFIED[relative] == expected
                )

            VERIFIED[relative] = expected

    collections[phase] = manifests


p4 = collections["phase4"]
p7 = collections["phase7"]
p8 = collections["phase8"]

check(
    "Previous Phase 8 scripts completed",
    {"00", "01", "02"} <= set(p8)
)

check(
    "Previous scientific closures approved",
    p4["13A"]["phase4_scientific_closure_approved"]
    and collections["phase5"]["09"][
        "phase5_scientific_closure_approved"
    ]
    and collections["phase6"]["09"][
        "phase6_scientific_closure_approved"
    ]
    and p7["09"]["phase7_scientific_closure_approved"]
)


# ============================================================
# 2. FROZEN RELEASE VERIFICATION
# ============================================================

release_path = FREEZE / "DSHC_v1_release_manifest.json"

release = read_json(release_path)
release_hash = sha256(release_path)

check(
    "Frozen release unchanged",
    release_hash == p8["00"]["frozen_release_manifest_sha256"]
)

inventory = {
    item["path"]: item["sha256"]
    for item in release["artifacts"]
}

check(
    "Frozen artifact count",
    len(inventory) == len(release["artifacts"]) == 422
)

for relative, expected in inventory.items():

    check(
        f"Frozen artifact integrity: {relative}",
        sha256(FREEZE / relative) == expected
    )


def frozen_file(filename):

    matches = [
        relative for relative in inventory
        if Path(relative).name == filename
    ]

    check(
        f"Unique frozen source: {filename}",
        len(matches) == 1
    )

    return FREEZE / matches[0]


# ============================================================
# 3. AUTHORIZATION AND PRIMARY PROTOCOL
# ============================================================

initial_auth = read_json(
    verified_file(C / "00_phase8_authorization.json")
)

draft = read_json(
    verified_file(
        C / "02_draft_stronger_classifier_protocol.json"
    )
)

check(
    "Protocol development authorized",
    initial_auth["development_planning_allowed"]
    and initial_auth["protocol_verification_allowed"]
)

check(
    "Draft protocol recovered",
    draft["protocol_status"]
    == "DRAFT_PENDING_SEMANTIC_REVIEW"
)

check(
    "Empirical training previously blocked",
    not initial_auth["empirical_robustness_training_allowed"]
    and not draft["empirical_robustness_training_authorized"]
)

check(
    "Primary modifications prohibited",
    not initial_auth["primary_baseline_replacement_allowed"]
    and not initial_auth["primary_threshold_modification_allowed"]
    and not initial_auth["primary_population_modification_allowed"]
    and not initial_auth["primary_hypothesis_modification_allowed"]
)

check(
    "Reserved evaluation remains blocked",
    not initial_auth["outer_test_access_allowed"]
    and not initial_auth["reserved_calibration_access_allowed"]
    and not initial_auth["formal_hypothesis_testing_allowed"]
)

amendment = read_json(
    verified_file(
        BASE / "configs/10_approved_baseline_amendment.json"
    )
)

check(
    "Approved primary baseline amendment",
    amendment["researcher_explicit_approval"]
    and amendment["primary_classifier"] == "B02"
    and amendment["primary_defect_predictor"] == "D02"
    and amendment["classification_threshold"] == 0.5
    and amendment["primary_error_comparison"] == ["E03", "E04"]
    and amendment["primary_selective_comparison"] == ["S04", "S05"]
)

check(
    "Original population and hypotheses preserved",
    not amendment["dataset_modified"]
    and not amendment["partitions_modified"]
    and not amendment["hypotheses_modified"]
    and not amendment["taxonomy_modified"]
)


# ============================================================
# 4. EXACT CLASSIFIER CONFIGURATION
# ============================================================

configuration = read_json(
    frozen_file("07_base_model_configurations.json")
)

selection = read_json(
    frozen_file("08_model_selection_metric_policy.json")
)

tfidf = configuration["tfidf"]
logistic = configuration["logistic_regression"]

expected_tfidf = {
    "analyzer": "word",
    "ngram_range": [1, 2],
    "lowercase": True,
    "min_df": 2,
    "max_features": 20000,
    "sublinear_tf": True,
    "norm": "l2",
    "stop_words": None,
    "fit_scope": "CURRENT_TRAINING_PARTITION_ONLY"
}

expected_logistic = {
    "penalty": "l2",
    "solver": "lbfgs",
    "max_iter": 2000,
    "class_weight": None,
    "C_candidates": [0.1, 1.0, 10.0],
    "random_state": 42,
    "classification_strategy": "ONE_VS_REST"
}

for key, value in expected_tfidf.items():

    check(
        f"Frozen TF-IDF: {key}",
        tfidf[key] == value
    )

for key, value in expected_logistic.items():

    check(
        f"Frozen logistic configuration: {key}",
        logistic[key] == value
    )

check(
    "Frozen selection metric",
    selection["classification_selection_metric"]
    == "Mean inner-validation child micro-F1"
)

check(
    "Frozen initial threshold",
    selection["classification_threshold"] == 0.5
)

check(
    "Frozen hyperparameter tie-breaking",
    selection["classification_hyperparameter_tie_break"]
    == "Use first configuration in prespecified grid."
)

check(
    "Frozen training-only selection scope",
    not selection["calibration_for_base_model_selection"]
    and not selection["outer_test_for_model_selection"]
)

check(
    "Class weighting permitted as controlled extension",
    configuration["class_weighting_extension"]
    == "Training-only weights in controlled ablation"
)


# ============================================================
# 5. HISTORICAL EXPERIMENT RECONCILIATION
# ============================================================

transformer_status = amendment["transformer_status"]

check(
    "Historical B03 feasibility preserved",
    transformer_status["B03"]
    == "Preserved feasibility evidence"
)

check(
    "Historical W1 exploratory evidence preserved",
    transformer_status["B03_W1"]
    == "Preserved exploratory evidence"
)

check(
    "Historical W2 remains deferred",
    transformer_status["B03_W2"]
    == "Deferred optional extension"
)

check(
    "Additional transformer configurations deferred",
    transformer_status["B04"] == "Deferred"
    and transformer_status["D03"] == "Deferred"
)

historical_register = [
    {
        "configuration": identifier,
        "historical_status": status,
        "phase8_decision": "PRESERVE_AND_DEFER",
        "new_training_authorized": False
    }
    for identifier, status in transformer_status.items()
]

save_csv(
    T / "02A_historical_experiment_reconciliation.csv",
    historical_register
)


# ============================================================
# 6. BASELINE EVIDENCE
# ============================================================

reference = read_json(
    verified_file(
        V / "02_B02_reference_diagnostics.json"
    )
)

check(
    "B02 development reference preserved",
    reference["classifier"] == "B02"
    and reference["development_slots"] == 2573
    and reference["classification_threshold"] == 0.5
)

check(
    "B02 child micro-F1 reconciled",
    abs(
        reference["mean_fold_child_micro_f1"]
        - amendment["decision_evidence"][
            "B02_mean_child_micro_f1"
        ]
    ) <= 1e-12
)

check(
    "Development coverage limitation retained",
    reference["primary_coverage_feasible_folds"] == 0
    and abs(
        reference["maximum_automated_coverage"]
        - 976 / 2573
    ) <= 1e-12
)


# ============================================================
# 7. FINAL TRADITIONAL ROBUSTNESS DESIGN
# ============================================================

threshold_grid = [
    float(Decimal(i) / Decimal(100))
    for i in range(10, 91, 5)
]

check(
    "Seventeen unique threshold candidates",
    len(threshold_grid) == 17
    and len(set(threshold_grid)) == 17
    and 0.5 in threshold_grid
)

# The threshold tie-break favors the original
# threshold, then the higher threshold.

threshold_priority = sorted(
    threshold_grid,
    key=lambda value: (
        abs(Decimal(str(value)) - Decimal("0.5")),
        -Decimal(str(value))
    )
)

check(
    "Original threshold first in tie priority",
    threshold_priority[0] == 0.5
)

models = [
    {
        "configuration": "B02",
        "class_weight": None,
        "threshold_mode": "FIXED",
        "threshold": 0.5,
        "role": "PRIMARY_REFERENCE"
    },
    {
        "configuration": "R-B01",
        "class_weight": "balanced",
        "threshold_mode": "FIXED",
        "threshold": 0.5,
        "role": "WEIGHTING_ROBUSTNESS"
    },
    {
        "configuration": "R-B02",
        "class_weight": None,
        "threshold_mode": "NESTED_SELECTED",
        "threshold": None,
        "role": "THRESHOLD_ROBUSTNESS"
    },
    {
        "configuration": "R-B03",
        "class_weight": "balanced",
        "threshold_mode": "NESTED_SELECTED",
        "threshold": None,
        "role": "COMBINED_ROBUSTNESS"
    }
]

for row in models:

    row["C_policy"] = (
        "Reuse corresponding B02 crossfit selected C"
    )

    row["primary_baseline_replacement"] = False
    row["confirmatory_configuration"] = False

save_csv(
    T / "02A_final_traditional_configurations.csv",
    models
)

comparisons = [
    {
        "comparison": "RC01",
        "reference": "B02",
        "alternative": "R-B01",
        "factor": "Class weighting at fixed threshold"
    },
    {
        "comparison": "RC02",
        "reference": "B02",
        "alternative": "R-B02",
        "factor": "Threshold selection without weighting"
    },
    {
        "comparison": "RC03",
        "reference": "R-B01",
        "alternative": "R-B03",
        "factor": "Threshold selection with weighting"
    },
    {
        "comparison": "RC04",
        "reference": "R-B02",
        "alternative": "R-B03",
        "factor": "Weighting under nested threshold policy"
    },
    {
        "comparison": "RC05",
        "reference": "B02",
        "alternative": "R-B03",
        "factor": "Combined weighting and threshold changes"
    }
]

for row in comparisons:

    row["scope"] = "DEVELOPMENT_ROBUSTNESS"

    row["same_crossfit_population"] = True
    row["same_selected_C"] = True
    row["formal_inference_authorized"] = False

save_csv(
    T / "02A_final_matched_comparisons.csv",
    comparisons
)


# ============================================================
# 8. EXACT TRAINING ARTIFACT DISCOVERY
# ============================================================

# Recover relevant source and tuning artifact paths.
# Do not read requirement-level or reserved data.

source_register = []

for relative, digest in sorted(VERIFIED.items()):

    path = ROOT / relative

    if not path.is_relative_to(BASE):
        continue

    name = path.name.lower()

    relevant = (
        path.suffix == ".py"
        or (
            path.suffix in [".csv", ".json"]
            and any(
                term in name
                for term in [
                    "tuning",
                    "hyperparameter",
                    "configuration",
                    "selection",
                    "baseline_contract",
                    "b02",
                    "traditional"
                ]
            )
        )
    )

    if relevant:

        source_register.append({
            "path": relative,
            "filename": path.name,
            "sha256": digest
        })

save_csv(
    T / "02A_classifier_implementation_sources.csv",
    source_register
)

check(
    "Existing classifier source evidence available",
    any(
        row["filename"].endswith(".py")
        for row in source_register
    )
)

split_register = []

for filename in [
    "05_outer_partition_assignments.csv",
    "06_crossfit_assignments.csv",
    "06_nested_base_tuning_assignments.csv",
    "06_primary_oof_prediction_slots.csv"
]:

    path = frozen_file(filename)

    split_register.append({
        "filename": filename,
        "frozen_path": str(path.relative_to(FREEZE)),
        "sha256": sha256(path),
        "content_read": False
    })

save_csv(
    T / "02A_frozen_partition_source_register.csv",
    split_register
)


# ============================================================
# 9. TRAINING AND SELECTION RULES
# ============================================================

selection_contract = {

    "classification_metric":
        "Mean inner-validation child micro-F1",

    "C_policy":
        "Reuse checksum-verified corresponding B02 selected C",

    "allowed_C_values": [0.1, 1.0, 10.0],

    "C_reoptimization_allowed": False,

    "threshold_grid": threshold_grid,

    "threshold_priority": threshold_priority,

    "threshold_selection_rule":
        "Maximize mean inner-validation child micro-F1",

    "threshold_tie_break":
        "Closest to 0.5, then higher threshold",

    "metric_tie_tolerance": 1e-12,

    "threshold_scope":
        "Single global threshold for 49 outputs",

    "same_threshold_for_parent_and_child": True,

    "per_label_thresholds_allowed": False,

    "inner_validation_only": True,

    "crossfit_holdout_labels_used_for_selection": False,

    "refit_after_threshold_selection": True,

    "tfidf_fit_inside_each_inner_training_partition": True,

    "class_weights_computed_inside_each_training_partition": True,

    "constant_label_probability_fallback": True,

    "training_absent_label_probability": 0.0,

    "training_universal_label_probability": 1.0,

    "prediction_rule": "Probability >= selected threshold",

    "forced_top_k_predictions_allowed": False,

    "undefined_selection_metric_policy":
        "Mark configuration infeasible",

    "independent_confirmatory_evaluation": False
}

save_json(
    C / "02A_threshold_selection_contract.json",
    selection_contract
)


# ============================================================
# 10. PILOT FEASIBILITY AND RESOURCE BUDGET
# ============================================================

pilot = {
    "pilot_id": "TRADITIONAL_ROBUSTNESS_PILOT_01",

    "outer_fold_selection":
        "First outer fold in frozen development register",

    "crossfit_fold_selection":
        "First crossfit fold in selected outer fold",

    "outer_folds_authorized": 1,

    "crossfit_splits_authorized": 1,

    "model_configurations": [
        "B02",
        "R-B01",
        "R-B02",
        "R-B03"
    ],

    "distinct_weighting_conditions": 2,

    "threshold_candidates": 17,

    "maximum_binary_logistic_fits": 400,

    "maximum_cpu_runtime_seconds": 600,

    "maximum_parallel_training_jobs": 1,

    "gpu_training_allowed": False,

    "transformer_training_allowed": False,

    "joint_training_allowed": False,

    "full_nine_crossfit_execution_allowed": False,

    "automatic_budget_expansion_allowed": False,

    "required_before_fitting": [
        "Recover actual B02 selected C",
        "Verify original B02 implementation settings",
        "Verify frozen nested partition schema",
        "Verify leakage-component separation",
        "Verify development-only data loader",
        "Calculate planned binary fit count",
        "Enforce CPU execution budget"
    ],

    "required_after_fitting": [
        "Reproduce original B02 reference predictions",
        "Verify threshold selection provenance",
        "Verify constant-label handling",
        "Verify matched prediction population",
        "Report convergence warnings",
        "Report candidate availability",
        "Report descriptive classification metrics",
        "Preserve all negative findings"
    ],

    "pilot_training_conditionally_approved": APPROVED,

    "training_interface_validated": False,

    "immediate_model_fitting_allowed": False,

    "reserved_partition_access_allowed": False
}

save_json(
    C / "02A_traditional_pilot_budget.json",
    pilot
)


# ============================================================
# 11. FINAL PROTOCOL DECISION REGISTER
# ============================================================

decisions = [
    (
        "PD01",
        "Historical transformer experiments",
        "PRESERVED_AND_DEFERRED"
    ),
    (
        "PD02",
        "Traditional threshold robustness",
        "SPECIFIED"
    ),
    (
        "PD03",
        "Original B02 selected C per split",
        "RECOVERY_REQUIRED_BEFORE_FITTING"
    ),
    (
        "PD04",
        "Nested child micro-F1 selection",
        "SPECIFIED"
    ),
    (
        "PD05",
        "Threshold grid and tie-breaking",
        "SPECIFIED"
    ),
    (
        "PD06",
        "Transformer architecture",
        "DEFERRED"
    ),
    (
        "PD07",
        "Transformer execution budget",
        "DEFERRED"
    ),
    (
        "PD08",
        "Fold-matched D02 reuse",
        "PENDING_DOWNSTREAM_INTEGRATION"
    ),
    (
        "PD09",
        "Robustness versus confirmatory evidence",
        "SEPARATED"
    ),
    (
        "PD10",
        "Researcher pilot approval",
        "APPROVED" if APPROVED else "PENDING"
    )
]

save_csv(
    T / "02A_protocol_decision_register.csv",
    [
        {
            "decision_id": identifier,
            "decision": description,
            "status": status
        }
        for identifier, description, status in decisions
    ]
)


# ============================================================
# 12. AUTHORIZATION CONTRACT
# ============================================================

authorization = {

    "research_name": "DSHC",
    "phase": 8,
    "script": "02A",

    "protocol_status":
        "TRADITIONAL_PILOT_CONDITIONALLY_APPROVED"
        if APPROVED else
        "TRADITIONAL_PILOT_PENDING_APPROVAL",

    "primary_classifier": "B02",
    "primary_defect_predictor": "D02",

    "primary_classification_threshold": 0.5,

    "primary_error_comparison": ["E03", "E04"],
    "primary_selective_comparison": ["S04", "S05"],

    "primary_coverage_target": 0.8,

    "frozen_tfidf_configuration": tfidf,
    "frozen_logistic_configuration": logistic,

    "traditional_configurations": models,

    "threshold_selection": selection_contract,

    "pilot_budget": pilot,

    "class_weighting_threshold_factorial": True,

    "threshold_grid_finalized": True,

    "traditional_protocol_specified": True,

    "frozen_classifier_configuration_reconciled": True,

    "historical_transformer_status_reconciled": True,

    "actual_B02_selected_C_recovery_pending": True,

    "actual_partition_schema_verification_pending": True,

    "guarded_training_interface_pending": True,

    "researcher_explicit_pilot_approval": APPROVED,

    "pilot_preflight_authorized": APPROVED,

    "traditional_pilot_training_conditionally_authorized":
        APPROVED,

    "immediate_training_authorized": False,

    "full_traditional_robustness_training_authorized": False,

    "transformer_training_authorized": False,

    "joint_model_training_authorized": False,

    "full_transformer_budget_authorized": False,

    "primary_classifier_changed": False,

    "primary_threshold_changed": False,

    "primary_population_changed": False,

    "primary_hypotheses_changed": False,

    "H1_status": "UNTESTED",
    "H2_status": "UNTESTED",
    "H3_status": "UNTESTED",

    "negative_findings_preserved": True,

    "gold_operational_features_allowed": False,

    "in_sample_policy_selection_allowed": False,

    "naive_meta_cross_validation_allowed": False,

    "empirical_robustness_training_performed": False,

    "independent_evaluation_performed": False,

    "empirical_hypotheses_tested": False,

    "formal_hypothesis_testing_authorized": False,

    "reserved_calibration_access_authorized": False,

    "outer_test_execution_authorized": False,

    "frozen_artifacts_modified": False
}

save_json(
    C / "02A_robustness_protocol_authorization.json",
    authorization
)


# ============================================================
# 13. ARTIFACT PRESERVATION
# ============================================================

for relative, expected in VERIFIED.items():

    if sha256(ROOT / relative) != expected:

        raise RuntimeError(
            f"Inherited artifact modified: {relative}"
        )

for relative, expected in inventory.items():

    if sha256(FREEZE / relative) != expected:

        raise RuntimeError(
            f"Frozen artifact modified: {relative}"
        )

check(
    "Frozen release manifest preserved",
    sha256(release_path) == release_hash
)

check("Inherited artifacts preserved", True)

save_csv(
    T / "02A_protocol_validation_checks.csv",
    CHECKS
)


# ============================================================
# 14. COMPACT FINAL REPORT
# ============================================================

approval_status = (
    "APPROVED" if APPROVED else "PENDING"
)

pilot_status = (
    "CONDITIONAL" if APPROVED else "BLOCKED"
)

report = f"""
========================================================================
02A | FINAL ROBUSTNESS PROTOCOL SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Traditional configurations   : {len(models)}
Matched comparisons          : {len(comparisons)}
Threshold candidates         : {len(threshold_grid)}
Historical configurations    : {len(historical_register)}
Implementation sources       : {len(source_register)}
Frozen partition sources     : {len(split_register)}
Protocol decisions           : {len(decisions)}
New models trained           : 0
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

PILOT CONFIGURATION
Outer folds                  : 1
Crossfit splits              : 1
Weighting conditions         : 2
Threshold range              : 0.10 - 0.90
Threshold increment          : 0.05
Maximum binary model fits    : 400
Maximum CPU runtime seconds  : 600
C selection                  : REUSE MATCHED B02 C
Selection metric             : CHILD MICRO-F1
Transformer training         : DEFERRED

RESEARCH STATUS
Frozen classifier settings   : RECONCILED
Historical pilot status      : RECONCILED
Traditional protocol         : SPECIFIED
Threshold selection protocol : SPECIFIED
B02 selected C recovery      : PENDING
Partition schema verification: PENDING
Training interface validation: PENDING
Researcher pilot approval    : {approval_status}
Traditional pilot permission : {pilot_status}
Immediate model fitting      : BLOCKED
Full robustness training     : BLOCKED
Primary classifier           : B02 PRESERVED
Primary threshold            : 0.5 PRESERVED
Primary coverage target      : 80% PRESERVED
Primary hypotheses H1/H2/H3   : UNTESTED
Formal hypothesis testing    : BLOCKED
Reserved calibration access  : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

report_path = (
    OUT / "reports/02A_robustness_protocol_report.txt"
)

report_path.write_text(report)
SAVED.append(report_path)

manifest = {

    **authorization,

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "verified_inherited_artifacts": len(VERIFIED),

    "frozen_artifacts_verified": 422,

    "frozen_release_manifest_sha256": release_hash,

    "traditional_configurations_registered": len(models),

    "matched_comparisons_registered": len(comparisons),

    "threshold_candidates_registered": len(threshold_grid),

    "historical_configurations_reconciled":
        len(historical_register),

    "implementation_sources_recovered":
        len(source_register),

    "frozen_partition_sources_registered":
        len(split_register),

    "validation_checks": len(CHECKS),

    "all_validation_checks_passed": True,

    "exported_artifacts": [
        {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]
}

save_json(
    V / "02A_robustness_protocol_manifest.json",
    manifest
)

print(report)
