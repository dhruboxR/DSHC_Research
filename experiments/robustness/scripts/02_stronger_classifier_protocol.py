from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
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
print("02 | STRONGER CLASSIFIER EXPERIMENTAL PROTOCOL")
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

        if phase == "phase8" and path.name.startswith("02_"):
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
    "Phase 8 preceding scripts completed",
    {"00", "01"} <= set(p8)
)

check(
    "Phase 7 scientific closure approved",
    p7["09"]["phase7_scientific_closure_approved"]
)


# ============================================================
# 2. FROZEN RELEASE VERIFICATION
# ============================================================

release_path = FREEZE / "DSHC_v1_release_manifest.json"

release = read_json(release_path)
release_hash = sha256(release_path)

check(
    "Frozen release preserved",
    release_hash
    == p8["00"]["frozen_release_manifest_sha256"]
)

inventory = {
    item["path"]: item["sha256"]
    for item in release["artifacts"]
}

check(
    "Frozen artifact count",
    len(inventory) == 422
)

for relative, expected in inventory.items():

    check(
        f"Frozen artifact: {relative}",
        sha256(FREEZE / relative) == expected
    )


def frozen_file(filename):

    matches = [
        relative
        for relative in inventory
        if Path(relative).name == filename
    ]

    check(
        f"Unique frozen source: {filename}",
        len(matches) == 1
    )

    return FREEZE / matches[0]


# ============================================================
# 3. SCIENTIFIC AUTHORIZATION
# ============================================================

auth = read_json(
    verified_file(C / "00_phase8_authorization.json")
)

check(
    "Protocol planning authorized",
    auth["development_planning_allowed"]
    and auth["protocol_verification_allowed"]
)

check(
    "Baseline diagnostic completed",
    p8["01"]["baseline_failure_audit_completed"]
    and p8["01"]["label_scarcity_diagnostics_completed"]
)

check(
    "Empirical training remains blocked",
    not auth["empirical_robustness_training_allowed"]
    and not auth["joint_model_training_allowed"]
    and not auth["full_transformer_budget_allowed"]
)

check(
    "Primary experiment preserved",
    auth["primary_classifier"] == "B02"
    and auth["primary_defect_predictor"] == "D02"
    and auth["primary_error_comparison"] == ["E03", "E04"]
    and auth["primary_selective_comparison"] == ["S04", "S05"]
    and auth["primary_coverage_target"] == 0.8
)

check(
    "Primary modifications prohibited",
    not auth["primary_baseline_replacement_allowed"]
    and not auth["primary_threshold_modification_allowed"]
    and not auth["primary_population_modification_allowed"]
    and not auth["primary_hypothesis_modification_allowed"]
)

check(
    "Reserved evaluation remains blocked",
    not auth["outer_test_access_allowed"]
    and not auth["reserved_calibration_access_allowed"]
    and not auth["formal_hypothesis_testing_allowed"]
)


# ============================================================
# 4. EXACT FROZEN PROTOCOL EVIDENCE
# ============================================================

snapshot = read_json(
    verified_file(
        V / "00_frozen_robustness_protocol_snapshot.json"
    )
)

check(
    "Twelve recovered protocol documents",
    len(snapshot) == 12
)

for filename, document in snapshot.items():

    actual = read_json(
        frozen_file(filename)
    )

    check(
        f"Exact frozen protocol reconciliation: {filename}",
        actual == document
    )

protocol_names = [
    "07_base_model_configurations.json",
    "07_hierarchical_baseline_policy.json",
    "08_model_selection_metric_policy.json",
    "07_error_estimator_configuration.json",
    "08_selective_comparison_policy.json",
    "11A_integration_protocol_amendments.json",
    "11C_final_experimental_specification.json"
]

protocol_evidence = {
    filename: snapshot[filename]
    for filename in protocol_names
}

amendment_path = verified_file(
    BASE / "configs/10_approved_baseline_amendment.json"
)

approved_amendment = read_json(amendment_path)

protocol_evidence[
    "phase4_approved_baseline_amendment"
] = approved_amendment

save_json(
    V / "02_exact_classifier_protocol_evidence.json",
    protocol_evidence
)


# ============================================================
# 5. RECOVER EXISTING CLASSIFIER IMPLEMENTATIONS
# ============================================================

source_register = []

for relative, digest in sorted(VERIFIED.items()):

    path = ROOT / relative

    if not path.is_relative_to(BASE / "scripts"):
        continue

    if path.suffix != ".py":
        continue

    source_register.append({
        "filename": path.name,
        "path": relative,
        "sha256": digest,
        "status": "VERIFIED_EXISTING_IMPLEMENTATION"
    })

save_csv(
    T / "02_existing_classifier_source_register.csv",
    source_register
)

check(
    "Existing classifier implementations recovered",
    len(source_register) > 0
)


# ============================================================
# 6. RECONCILE BASELINE DIAGNOSTIC EVIDENCE
# ============================================================

failure = read_json(
    verified_file(
        V / "01_baseline_failure_summary.json"
    )
)

folds = pd.read_csv(
    verified_file(
        T / "01_baseline_fold_performance.csv"
    )
)

bands = pd.read_csv(
    verified_file(
        T / "01_training_prevalence_band_profiles.csv"
    )
)

labels = pd.read_csv(
    verified_file(
        T / "01_child_label_failure_profiles.csv"
    )
)

check(
    "Development population reproduced",
    failure["development_slots"] == 2573
    and failure["exact_set_error_slots"] == 2191
    and failure["empty_child_prediction_slots"] == 2021
)

check(
    "Omission counts reproduced",
    failure["total_child_omissions"] == 2511
    and failure["training_absent_omissions"] == 50
    and failure["training_supported_omissions"] == 2461
    and failure["rare_supported_omissions"] == 284
)

check(
    "Label-profile population reproduced",
    len(labels) == 120
    and len(bands) == 15
)

child = folds.loc[
    folds["level"].eq("CHILD")
].copy()

check(
    "Three child classification profiles",
    len(child) == 3
    and child["emitted_labels"].eq(6).all()
)

gold_assignments = int(
    labels["gold_support"].sum()
)

true_positives = int(
    labels["true_positives"].sum()
)

false_positives = int(
    labels["false_positives"].sum()
)

false_negatives = int(
    labels["false_negatives"].sum()
)

check(
    "Child assignment counts reconciled",
    gold_assignments == 2912
    and true_positives == 401
    and false_negatives == 2511
    and true_positives + false_negatives == gold_assignments
)

pooled_recall = (
    true_positives / gold_assignments
)

pooled_precision = (
    true_positives / (true_positives + false_positives)
)

pooled_f1 = (
    2 * true_positives
    / (2 * true_positives + false_positives + false_negatives)
)

reference = {
    "classifier": "B02",
    "classification_threshold": 0.5,
    "development_slots": 2573,

    "mean_fold_child_micro_f1":
        float(child["micro_f1"].mean()),

    "mean_fold_child_macro_f1":
        float(child["macro_f1"].mean()),

    "pooled_slot_child_micro_f1":
        pooled_f1,

    "pooled_slot_child_precision":
        pooled_precision,

    "pooled_slot_child_recall":
        pooled_recall,

    "empty_child_prediction_rate":
        failure["empty_prediction_rate"],

    "supported_omission_fraction":
        failure["supported_omission_fraction"],

    "maximum_automated_coverage":
        p7["09"]["maximum_development_automated_coverage"],

    "common_automated_coverage_ceiling":
        p7["09"]["common_development_automated_coverage_ceiling"],

    "primary_coverage_feasible_folds": 0,

    "diagnostic_scope": "DEVELOPMENT_OOF",

    "independent_confirmatory_evidence": False
}

save_json(
    V / "02_B02_reference_diagnostics.json",
    reference
)


# ============================================================
# 7. PROPOSE CONTROLLED ROBUSTNESS CONFIGURATIONS
# ============================================================

# These are provisional research configurations.
# They do not establish that the frozen protocol
# authorizes the experiments.

configurations = [
    {
        "configuration": "B02",
        "classifier": "Existing TF-IDF logistic regression",
        "class_weight": "Original B02 setting",
        "threshold": "0.5",
        "comparison_role": "PRIMARY_REFERENCE",
        "new_training_required": False
    },
    {
        "configuration": "R-B01",
        "classifier": "Matched TF-IDF logistic regression",
        "class_weight": "Balanced",
        "threshold": "0.5",
        "comparison_role": "WEIGHTING_ROBUSTNESS",
        "new_training_required": True
    },
    {
        "configuration": "R-B02",
        "classifier": "Matched TF-IDF logistic regression",
        "class_weight": "Original B02 setting",
        "threshold": "Nested training-only selection",
        "comparison_role": "THRESHOLD_ROBUSTNESS",
        "new_training_required": False
    },
    {
        "configuration": "R-B03",
        "classifier": "Matched TF-IDF logistic regression",
        "class_weight": "Balanced",
        "threshold": "Nested training-only selection",
        "comparison_role": "COMBINED_ROBUSTNESS",
        "new_training_required": True
    },
    {
        "configuration": "R-B04",
        "classifier": "Contextual transformer classifier",
        "class_weight": "Pending protocol review",
        "threshold": "Pending protocol review",
        "comparison_role": "REPRESENTATION_ROBUSTNESS",
        "new_training_required": True
    }
]

for row in configurations:

    row["protocol_status"] = "PROVISIONAL"
    row["execution_authorized"] = False
    row["primary_baseline_replacement"] = False

save_csv(
    T / "02_proposed_classifier_configurations.csv",
    configurations
)


# ============================================================
# 8. MATCHED EXPERIMENTAL DESIGN
# ============================================================

comparisons = [
    {
        "comparison": "RC01",
        "reference": "B02",
        "alternative": "R-B01",
        "investigated_factor": "Class weighting",
        "controlled_factor": "Fixed threshold and matched pipeline"
    },
    {
        "comparison": "RC02",
        "reference": "B02",
        "alternative": "R-B02",
        "investigated_factor": "Threshold selection",
        "controlled_factor": "Identical underlying model"
    },
    {
        "comparison": "RC03",
        "reference": "R-B01",
        "alternative": "R-B03",
        "investigated_factor": "Threshold selection with weighting",
        "controlled_factor": "Identical weighted model"
    },
    {
        "comparison": "RC04",
        "reference": "B02",
        "alternative": "R-B03",
        "investigated_factor": "Combined weighting and threshold changes",
        "controlled_factor": "Matched population and features"
    },
    {
        "comparison": "RC05",
        "reference": "B02",
        "alternative": "R-B04",
        "investigated_factor": "Alternative classifier pipeline",
        "controlled_factor": "Matched dataset partitions and metrics"
    }
]

for row in comparisons:
    row["status"] = "PENDING_APPROVAL"

save_csv(
    T / "02_proposed_matched_comparisons.csv",
    comparisons
)


# ============================================================
# 9. LEAKAGE PREVENTION REQUIREMENTS
# ============================================================

requirements = [
    (
        "LP01",
        "Preserve frozen outer development partitions"
    ),
    (
        "LP02",
        "Preserve frozen leakage-component grouping"
    ),
    (
        "LP03",
        "Use the same development OOF prediction slots"
    ),
    (
        "LP04",
        "Fit text preprocessing inside each training partition"
    ),
    (
        "LP05",
        "Compute class weights using training labels only"
    ),
    (
        "LP06",
        "Choose thresholds using nested training validation only"
    ),
    (
        "LP07",
        "Exclude crossfit holdout labels from threshold selection"
    ),
    (
        "LP08",
        "Preserve absent-label and constant-label fallback rules"
    ),
    (
        "LP09",
        "Do not force predictions to reach target coverage"
    ),
    (
        "LP10",
        "Do not change B02 primary predictions"
    ),
    (
        "LP11",
        "Do not use reserved calibration or outer test outcomes"
    ),
    (
        "LP12",
        "Do not use gold defects as operational features"
    ),
    (
        "LP13",
        "Regenerate classifier-dependent operational features"
    ),
    (
        "LP14",
        "Require matched action availability within comparisons"
    ),
    (
        "LP15",
        "Separate model fitting diagnostics from independent evaluation"
    ),
    (
        "LP16",
        "Prevent naive meta-level cross-validation over dependent OOF scores"
    )
]

save_csv(
    T / "02_robustness_leakage_prevention_requirements.csv",
    [
        {
            "id": identifier,
            "requirement": description,
            "status": "MANDATORY"
        }
        for identifier, description in requirements
    ]
)


# ============================================================
# 10. PROPOSED EVALUATION REGISTER
# ============================================================

metric_groups = {
    "CLASSIFICATION": [
        "Parent micro-F1",
        "Parent macro-F1",
        "Child micro-F1",
        "Child macro-F1",
        "Child precision",
        "Child recall",
        "Child exact-set error"
    ],

    "LABEL_SCARCITY": [
        "Recall by training prevalence",
        "Training-absent omissions",
        "Training-supported omissions",
        "Emitted child categories"
    ],

    "CANDIDATE_AVAILABILITY": [
        "Empty child prediction rate",
        "FINE eligibility",
        "PARENT eligibility",
        "Maximum automated coverage",
        "Common feasible coverage",
        "Feasibility at registered coverage budgets"
    ],

    "DEFECT_INFORMATION": [
        "Matched E03/E04 error prediction AP",
        "Matched E03/E04 error prediction AUROC",
        "Matched E03/E04 Brier score"
    ],

    "SELECTIVE_CLASSIFICATION": [
        "Matched selective risk",
        "Common-range AURC",
        "Prediction specificity",
        "Correct child recall",
        "Overall decision cost"
    ]
}

metric_rows = []

for group, metrics in metric_groups.items():

    for metric in metrics:

        metric_rows.append({
            "group": group,
            "metric": metric,
            "status": "PROPOSED",
            "independent_evaluation_authorized": False
        })

save_csv(
    T / "02_proposed_robustness_metrics.csv",
    metric_rows
)


# ============================================================
# 11. COMPUTATIONAL FEASIBILITY REVIEW
# ============================================================

hardware = read_json(
    verified_file(
        V / "00_computational_environment.json"
    )
)

budget_plan = [
    {
        "stage": "CPU_TRADITIONAL_PILOT",
        "proposed_scope": "One development crossfit split",
        "purpose": "Verify weighting and threshold pipeline",
        "authorized": False
    },
    {
        "stage": "CPU_TRADITIONAL_FULL",
        "proposed_scope": "Nine development crossfit splits",
        "purpose": "Matched traditional robustness diagnostics",
        "authorized": False
    },
    {
        "stage": "GPU_TRANSFORMER_PILOT",
        "proposed_scope": "One fixed development training job",
        "purpose": "Measure memory, stability and execution cost",
        "authorized": False
    },
    {
        "stage": "GPU_TRANSFORMER_FULL",
        "proposed_scope": "Pending approved budget",
        "purpose": "Controlled contextual robustness evaluation",
        "authorized": False
    }
]

save_csv(
    T / "02_proposed_computational_budget.csv",
    budget_plan
)


# ============================================================
# 12. OUTSTANDING PROTOCOL DECISIONS
# ============================================================

decisions = [
    (
        "PD01",
        "Reconcile proposed weighted models with existing B03/W1/W2"
    ),
    (
        "PD02",
        "Identify previously approved threshold strategies"
    ),
    (
        "PD03",
        "Confirm exact B02 reference hyperparameters"
    ),
    (
        "PD04",
        "Confirm nested threshold-selection metric"
    ),
    (
        "PD05",
        "Specify threshold grid and deterministic tie-breaking"
    ),
    (
        "PD06",
        "Confirm existing transformer configurations and prior pilots"
    ),
    (
        "PD07",
        "Specify transformer memory and execution limits"
    ),
    (
        "PD08",
        "Specify fold-matched defect predictor reuse"
    ),
    (
        "PD09",
        "Separate robustness findings from primary hypothesis tests"
    ),
    (
        "PD10",
        "Obtain explicit researcher approval before training"
    )
]

save_csv(
    T / "02_pending_protocol_decisions.csv",
    [
        {
            "id": identifier,
            "decision": description,
            "status": "PENDING"
        }
        for identifier, description in decisions
    ]
)


# ============================================================
# 13. DRAFT PROTOCOL CONTRACT
# ============================================================

draft = {
    "research_name": "DSHC",
    "phase": 8,
    "script": "02",

    "protocol_status": "DRAFT_PENDING_SEMANTIC_REVIEW",

    "primary_classifier": "B02",
    "primary_defect_predictor": "D02",
    "primary_classification_threshold": 0.5,

    "primary_error_comparison": ["E03", "E04"],
    "primary_selective_comparison": ["S04", "S05"],
    "primary_coverage_target": 0.8,

    "primary_classifier_replacement_allowed": False,
    "primary_threshold_changed": False,
    "primary_hypotheses_changed": False,

    "frozen_protocol_documents_verified": True,
    "exact_protocol_evidence_recovered": True,

    "proposed_configurations": configurations,

    "proposed_design": {
        "class_weighting_and_threshold_factorial": True,

        "transformer_pipeline_comparison": True,

        "same_outer_partitions": True,
        "same_crossfit_holdout_slots": True,
        "same_leakage_groups": True,

        "nested_training_only_threshold_selection": True,

        "training_only_preprocessing": True,
        "training_only_class_weights": True,

        "classifier_dependent_features_regenerated": True,

        "threshold_grid_finalized": False,
        "model_selection_metric_finalized": False,
        "transformer_architecture_finalized": False,

        "prior_experiment_duplication_review_completed": False
    },

    "existing_development_results_are_reference_only": True,

    "robustness_protocol_finalized": False,
    "researcher_explicit_training_approval": False,

    "empirical_robustness_training_authorized": False,
    "joint_model_training_authorized": False,
    "full_transformer_budget_authorized": False,

    "additional_models_trained": 0,

    "gold_operational_features_allowed": False,
    "in_sample_policy_selection_allowed": False,
    "naive_meta_cross_validation_allowed": False,

    "independent_evaluation_performed": False,
    "empirical_hypotheses_tested": False,

    "formal_hypothesis_testing_authorized": False,
    "reserved_calibration_access_authorized": False,
    "outer_test_execution_authorized": False,

    "frozen_artifacts_modified": False
}

save_json(
    C / "02_draft_stronger_classifier_protocol.json",
    draft
)


# ============================================================
# 14. EXTRACT EXACT CLASSIFIER CONFIGURATIONS
# ============================================================

keywords = [
    "B01", "B02", "B03", "B04",
    "W1", "W2", "weight", "threshold",
    "transformer", "selection", "tuning"
]

extracts = []


def extract(value, source, path=""):

    if isinstance(value, dict):

        for key, item in value.items():

            current = (
                f"{path}.{key}" if path else key
            )

            if any(
                word.lower() in key.lower()
                for word in keywords
            ):

                extracts.append({
                    "source": source,
                    "path": current,
                    "value": item
                })

            else:
                extract(item, source, current)

    elif isinstance(value, list):

        for index, item in enumerate(value):

            extract(
                item,
                source,
                f"{path}[{index}]"
            )

    elif isinstance(value, str):

        if any(
            word.lower() in value.lower()
            for word in keywords
        ):

            extracts.append({
                "source": source,
                "path": path,
                "value": value
            })


for filename in [
    "07_base_model_configurations.json",
    "07_hierarchical_baseline_policy.json",
    "08_model_selection_metric_policy.json"
]:

    extract(
        snapshot[filename],
        filename
    )

extract(
    approved_amendment,
    "phase4_approved_baseline_amendment"
)

save_json(
    V / "02_classifier_protocol_extracts.json",
    extracts
)


# ============================================================
# 15. ARTIFACT PRESERVATION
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
    "Frozen release preserved",
    sha256(release_path) == release_hash
)

check("Inherited artifacts preserved", True)

save_csv(
    T / "02_protocol_validation_checks.csv",
    CHECKS
)


# ============================================================
# 16. FINAL REPORT AND MANIFEST
# ============================================================

report = f"""
========================================================================
02 | FINAL STRONGER CLASSIFIER PROTOCOL SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Frozen protocols reconciled   : {len(snapshot)}
Existing source scripts       : {len(source_register)}
Proposed classifier configs   : {len(configurations)}
Proposed matched comparisons  : {len(comparisons)}
Leakage prevention rules      : {len(requirements)}
Proposed evaluation metrics   : {len(metric_rows)}
Pending protocol decisions    : {len(decisions)}
Protocol extracts recovered   : {len(extracts)}
New models trained            : 0
Validation checks             : {len(CHECKS)}
Failed validation checks      : 0

B02 REFERENCE DIAGNOSTICS
Mean fold child micro-F1      : {reference["mean_fold_child_micro_f1"]:.5f}
Mean fold child macro-F1      : {reference["mean_fold_child_macro_f1"]:.5f}
Pooled child recall           : {pooled_recall:.5f}
Empty child prediction rate   : {reference["empty_child_prediction_rate"] * 100:.2f}%
Supported omission percentage : {reference["supported_omission_fraction"] * 100:.2f}%
Maximum automated coverage    : {reference["maximum_automated_coverage"] * 100:.2f}%

RESEARCH STATUS
Frozen protocol evidence      : RECOVERED AND VERIFIED
Controlled experiment design   : DRAFTED
Existing pilot reconciliation  : PENDING
Threshold configuration       : PENDING
Transformer configuration     : PENDING
Primary classifier            : B02 PRESERVED
Primary threshold             : 0.5 PRESERVED
Primary coverage target        : 80% PRESERVED
Researcher approval            : PENDING
Empirical robustness training  : BLOCKED
Full transformer budget        : BLOCKED
Primary hypotheses H1/H2/H3    : UNTESTED
Formal hypothesis testing      : BLOCKED
Reserved calibration access    : BLOCKED
Outer test access              : BLOCKED
Frozen artifacts modified      : NO
"""

report_path = (
    OUT / "reports/02_stronger_classifier_protocol_report.txt"
)

report_path.write_text(report)
SAVED.append(report_path)

manifest = {
    **draft,

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,

    "frozen_release_manifest_sha256": release_hash,

    "frozen_protocols_reconciled": len(snapshot),
    "existing_source_scripts_recovered": len(source_register),

    "proposed_classifier_configurations": len(configurations),
    "proposed_matched_comparisons": len(comparisons),

    "leakage_prevention_requirements": len(requirements),
    "proposed_evaluation_metrics": len(metric_rows),

    "pending_protocol_decisions": len(decisions),
    "protocol_extracts_recovered": len(extracts),

    "stronger_classifier_protocol_drafted": True,
    "stronger_classifier_protocol_approved": False,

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
    V / "02_stronger_classifier_protocol_manifest.json",
    manifest
)

print(report)

print("=" * 72)
print("FROZEN CLASSIFIER CONFIGURATION")
print("=" * 72)

print(json.dumps(
    snapshot["07_base_model_configurations.json"],
    indent=2
))

print("=" * 72)
print("FROZEN MODEL SELECTION POLICY")
print("=" * 72)

print(json.dumps(
    snapshot["08_model_selection_metric_policy.json"],
    indent=2
))

print("=" * 72)
print("PREVIOUSLY APPROVED BASELINE AMENDMENT")
print("=" * 72)

print(json.dumps(
    approved_amendment,
    indent=2
))
