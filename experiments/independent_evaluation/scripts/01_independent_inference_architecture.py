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

BASELINES = ROOT / "experiments/baselines"

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

CHECKS = []
SAVED = []
VERIFIED = {}
FROZEN_HASHES = {}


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


def verify_manifest(path):

    manifest = json.loads(
        path.read_text()
    )

    check(
        f"Manifest validation: {path.name}",
        manifest.get(
            "all_validation_checks_passed",
            manifest.get("validation_passed", False)
        ) is True
    )

    artifacts = manifest["exported_artifacts"]

    if isinstance(artifacts, dict):

        artifacts = [

            {
                "path": name,
                "sha256": (
                    value["sha256"]
                    if isinstance(value, dict)
                    else value
                )
            }

            for name, value in artifacts.items()

        ]

    for item in artifacts:

        target = ROOT / item["path"]

        check(
            f"Inherited artifact: {item['path']}",
            target.is_file()
            and sha256(target) == item["sha256"]
        )

        VERIFIED[relative(target)] = item["sha256"]

    return manifest


# ============================================================
# 1. INHERITED AUTHORIZATION
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
print("01 | INDEPENDENT INFERENCE ARCHITECTURE")
print("=" * 72)

verify_manifest(

    VALIDATED /
    "00_phase9_workspace_manifest.json"

)

authorization = json.loads(

    (
        CONFIGS /
        "00_phase9_authorization.json"
    ).read_text()

)

check(
    "Phase 9 planning authorized",
    authorization["phase9_planning_authorized"]
    is True
)

for field in [

    "additional_model_training_authorized",

    "independent_prediction_authorized",

    "reserved_calibration_access_authorized",

    "outer_test_access_authorized",

    "formal_hypothesis_testing_authorized"

]:

    check(
        f"Restricted authorization: {field}",
        authorization[field] is False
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
    authorization["frozen_release_manifest_sha256"]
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

spec_path = (

    ROOT /
    authorization["frozen_specification_source"]

)

check(
    "Frozen specification checksum",
    sha256(spec_path)
    == authorization["frozen_specification_sha256"]
)

spec = json.loads(
    spec_path.read_text()
)


# ============================================================
# 3. RECONCILE EXPERIMENTAL DESIGN
# ============================================================

population = spec["population"]

design = spec["experimental_design"]

criteria = spec["practical_effect_criteria"]

error_config = spec[
    "error_estimator_configuration"
]

check(
    "Primary research population",
    population["primary_records"] == 1726
)

check(
    "Primary project count",
    population["primary_projects"] == 82
)

check(
    "Primary leakage components",
    population["primary_leakage_components"] == 75
)

check(
    "Outer folds",
    design["outer_folds"] == 3
)

check(
    "Crossfit and tuning folds",
    design["crossfit_folds"] == 3
    and design["nested_tuning_folds"] == 3
)

check(
    "Primary OOF slots",
    design["primary_oof_slots"] == 2573
)

check(
    "Reserved calibration preserved",
    design["reserved_calibration"] is True
)

check(
    "Project separation required",
    design["project_disjoint"] is True
)

check(
    "Duplicate leakage control preserved",
    design[
        "detected_duplicate_leakage_controlled"
    ] is True
)

check(
    "Primary hypotheses preserved",
    spec["primary_hypotheses"]
    == ["H1", "H2", "H3"]
)

check(
    "Primary error comparison",
    error_config["primary_comparison"]
    == ["E03", "E04"]
)

check(
    "Error estimator scaling preserved",
    error_config["scaling"] == "StandardScaler"
)

check(
    "Error estimator tuning prohibited",
    error_config["hyperparameter_search"] is False
)

check(
    "Oracle separation required",
    error_config["gold_defect_oracle_separate"]
    is True
)

check(
    "Practical thresholds unchanged after evaluation",
    criteria["change_after_test_evaluation_allowed"]
    is False
)


# ============================================================
# 4. ORIGINAL DATASET LOADER AUDIT
# ============================================================

loader_manifest = (

    BASELINES / "outputs/validated" /

    "01_frozen_dataset_loader_manifest.json"

)

verify_manifest(loader_manifest)

loader_path = (

    BASELINES / "scripts" /

    "dshc_dataset_loader.py"

)

check(
    "Original loader registered",
    relative(loader_path) in VERIFIED
)

source = loader_path.read_text()

tree = ast.parse(source)

classes = [

    node

    for node in tree.body

    if isinstance(node, ast.ClassDef)

]

loader_class = next(

    node

    for node in classes

    if node.name == "FrozenDatasetLoader"

)

methods = {

    node.name: node

    for node in loader_class.body

    if isinstance(node, ast.FunctionDef)

}

check(
    "Original authorization interface exists",
    "_assert_authorized" in methods
)

check(
    "Original loader interface exists",
    "load" in methods
)

guard_source = ast.get_source_segment(

    source,

    methods["_assert_authorized"]

)

load_source = ast.get_source_segment(

    source,

    methods["load"]

)

check(
    "Original outer test restriction present",
    "outer_test_prediction_allowed"
    in guard_source
)

check(
    "Original development boundary present",
    "Partition crosses development boundary"
    in load_source
)

check(
    "Nested partition boundary present",
    "Nested tuning crosses crossfit-fit boundary"
    in load_source
)

original_loader_hash = sha256(loader_path)


# ============================================================
# 5. REGISTER LOGICAL INFERENCE STAGES
# ============================================================

# Logical roles below do not grant dataset access.
# Exact reserved partition mappings require later reconciliation.

stages = [

    (
        "I01",
        "Nested base-model tuning",
        "Current outer development tuning partitions",
        "Training and model selection"
    ),

    (
        "I02",
        "Crossfit model fitting",
        "Current development crossfit-fit partition",
        "Fit base estimators"
    ),

    (
        "I03",
        "Development OOF prediction",
        "Matching development crossfit holdout",
        "Generate downstream training predictions"
    ),

    (
        "I04",
        "Final base-model refit",
        "Authorized current outer development population",
        "Refit base models using development-selected settings"
    ),

    (
        "I05",
        "Error estimator fitting",
        "Current outer development OOF features",
        "Fit E03/E04 and registered comparators"
    ),

    (
        "I06",
        "Action-risk fitting",
        "Eligible current outer development OOF features",
        "Fit AR01 to AR04"
    ),

    (
        "I07",
        "Reserved calibration",
        "Registered calibration partition",
        "Only protocol-approved calibration operations"
    ),

    (
        "I08",
        "Independent prediction",
        "Current outer test features",
        "Generate predictions without gold outcomes"
    ),

    (
        "I09",
        "Independent policy decisions",
        "Current outer test operational predictions",
        "Apply locked selective policies"
    ),

    (
        "I10",
        "Independent scoring",
        "Matching outer test gold supervision",
        "Evaluate locked predictions and decisions"
    ),

    (
        "I11",
        "Statistical inference",
        "Independent paired predictions",
        "Registered clustered inference"
    )

]

stage_register = [

    {

        "stage_id": stage_id,

        "stage": stage,

        "permitted_population": population_name,

        "intended_operation": operation,

        "actual_execution_authorized": False

    }

    for stage_id, stage, population_name, operation
    in stages

]


# ============================================================
# 6. LEAKAGE PREVENTION CONTRACT
# ============================================================

rules = [

    {
        "rule_id": "LP01",
        "rule": "Preserve frozen dataset and partition assignments."
    },

    {
        "rule_id": "LP02",
        "rule": "Prevent project and leakage-component overlap "
                "within each outer-fold partition boundary."
    },

    {
        "rule_id": "LP03",
        "rule": "Fit base-model preprocessing on authorized "
                "training partitions only."
    },

    {
        "rule_id": "LP04",
        "rule": "Restrict model selection to registered nested partitions."
    },

    {
        "rule_id": "LP05",
        "rule": "Generate downstream supervision from development OOF "
                "predictions rather than fitted base-model predictions."
    },

    {
        "rule_id": "LP06",
        "rule": "Fit error estimators only on matching outer "
                "development OOF populations."
    },

    {
        "rule_id": "LP07",
        "rule": "Fit action-risk estimators only on eligible "
                "development OOF rows."
    },

    {
        "rule_id": "LP08",
        "rule": "Exclude gold defect annotations and realized "
                "outcomes from operational features."
    },

    {
        "rule_id": "LP09",
        "rule": "Preserve separate diagnostic oracle estimators."
    },

    {
        "rule_id": "LP10",
        "rule": "Require separately approved calibration operations."
    },

    {
        "rule_id": "LP11",
        "rule": "Keep outer test features and evaluation targets "
                "separate until predictions and decisions are locked."
    },

    {
        "rule_id": "LP12",
        "rule": "Preserve matched S04/S05 action availability "
                "and coverage budgets."
    },

    {
        "rule_id": "LP13",
        "rule": "Do not tune models or select configurations "
                "using outer test results."
    },

    {
        "rule_id": "LP14",
        "rule": "Preserve all infeasible comparisons and negative findings."
    },

    {
        "rule_id": "LP15",
        "rule": "Require explicit authorization before empirical execution."
    }

]


# ============================================================
# 7. SYNTHETIC LEAKAGE VALIDATION
# ============================================================

def validate_partition_separation(first, second):

    for column in [

        "requirementID",

        "projectID",

        "leakage_group"

    ]:

        if first[column].isna().any():

            raise ValueError(
                f"Missing partition metadata: {column}"
            )

        if second[column].isna().any():

            raise ValueError(
                f"Missing partition metadata: {column}"
            )

        overlap = (

            set(first[column])

            & set(second[column])

        )

        if overlap:

            raise PermissionError(
                f"Partition overlap: {column}"
            )

    return True


def require_current_access(role):

    # Current authorization permits synthetic validation only.

    if role != "synthetic":

        raise PermissionError(
            f"Empirical access not authorized: {role}"
        )

    return True


def expect_rejection(name, operation):

    rejected = False

    try:

        operation()

    except (PermissionError, ValueError):

        rejected = True

    check(name, rejected)


development = pd.DataFrame({

    "requirementID": ["D1", "D2", "D3"],

    "projectID": ["P1", "P2", "P3"],

    "leakage_group": ["L1", "L2", "L3"]

})

calibration = pd.DataFrame({

    "requirementID": ["C1"],

    "projectID": ["P4"],

    "leakage_group": ["L4"]

})

test = pd.DataFrame({

    "requirementID": ["T1", "T2"],

    "projectID": ["P5", "P6"],

    "leakage_group": ["L5", "L6"]

})

check(

    "Synthetic development/calibration separation",

    validate_partition_separation(
        development, calibration
    )

)

check(

    "Synthetic development/test separation",

    validate_partition_separation(
        development, test
    )

)

check(

    "Synthetic calibration/test separation",

    validate_partition_separation(
        calibration, test
    )

)

for column in [

    "requirementID",

    "projectID",

    "leakage_group"

]:

    contaminated = test.copy()

    contaminated.loc[0, column] = (
        development.iloc[0][column]
    )

    expect_rejection(

        f"Synthetic {column} leakage rejected",

        lambda frame=contaminated:
            validate_partition_separation(
                development, frame
            )

    )

check(
    "Synthetic access allowed",
    require_current_access("synthetic")
)

for role in [

    "development_fit",

    "final_refit",

    "reserved_calibration",

    "outer_test_prediction",

    "outer_test_scoring",

    "formal_hypothesis_testing"

]:

    expect_rejection(

        f"Unauthorized role rejected: {role}",

        lambda name=role:
            require_current_access(name)

    )


# ============================================================
# 8. PRACTICAL EFFECT AND APPROVAL AUDIT
# ============================================================

approval_candidates = []

for path in FROZEN_HASHES:

    if path.suffix != ".json":

        continue

    if any(

        term in path.name.lower()

        for term in [

            "11c",

            "approval",

            "authorization",

            "practical_effect",

            "scientific"

        ]

    ):

        approval_candidates.append({

            "source": relative(path),

            "sha256": FROZEN_HASHES[path],

            "approval_status": "REQUIRES_RECONCILIATION"

        })

criteria_register = [

    {

        "hypothesis": "H1",

        "criterion": "Minimum adjusted risk difference",

        "proposed_threshold":
            criteria["H1_minimum_adjusted_risk_difference"]

    },

    {

        "hypothesis": "H2",

        "criterion": "Minimum average precision gain",

        "proposed_threshold":
            criteria["H2_minimum_average_precision_gain"]

    },

    {

        "hypothesis": "H3",

        "criterion": "Minimum hierarchical risk reduction",

        "proposed_threshold":
            criteria["H3_minimum_hierarchical_risk_reduction"]

    },

    {

        "hypothesis": "H3",

        "criterion": "Maximum specificity loss",

        "proposed_threshold":
            criteria["H3_maximum_specificity_loss"]

    },

    {

        "hypothesis": "H3",

        "criterion": "Maximum correct child recall loss",

        "proposed_threshold":
            criteria["H3_maximum_correct_child_recall_loss"]

    }

]

for item in criteria_register:

    item["frozen_specification_approved"] = (

        criteria["thresholds_approved"]

    )

    item["final_approval_reconciled"] = False


# ============================================================
# 9. REGISTER INFERENCE ARCHITECTURE
# ============================================================

architecture = {

    "research_name": "DSHC",

    "architecture_registered": True,

    "architecture_status":
        "PROVISIONAL_PENDING_RECONCILIATION",

    "outer_folds": design["outer_folds"],

    "primary_classifier": "B02",

    "primary_defect_predictor": "D02",

    "primary_error_comparison": [
        "E03", "E04"
    ],

    "primary_selective_comparison": [
        "S04", "S05"
    ],

    "primary_coverage": 0.8,

    "classification_threshold": 0.5,

    "base_model_selection_scope":
        "REGISTERED_NESTED_DEVELOPMENT_PARTITIONS",

    "downstream_training_scope":
        "CURRENT_OUTER_DEVELOPMENT_OOF",

    "reserved_partition_mapping_reconciled": False,

    "calibration_protocol_reconciled": False,

    "practical_effect_approval_reconciled": False,

    "operational_and_gold_interfaces_separate": True,

    "outer_test_model_selection_allowed": False,

    "original_loader_modified": False,

    "synthetic_validation_completed": True,

    "actual_partition_isolation_validated": False,

    "independent_prediction_authorized": False,

    "additional_training_authorized": False,

    "reserved_calibration_access_authorized": False,

    "outer_test_access_authorized": False,

    "formal_hypothesis_testing_authorized": False,

    "original_loader_source": relative(loader_path),

    "original_loader_sha256": original_loader_hash,

    "frozen_release_manifest_sha256": release_hash

}


# ============================================================
# 10. ARTIFACT PRESERVATION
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
    "Original loader preserved",
    sha256(loader_path) == original_loader_hash
)

check(
    "Frozen release preserved",
    sha256(release_path) == release_hash
)


# ============================================================
# 11. SAVE ARCHITECTURE ARTIFACTS
# ============================================================

save_json(

    architecture,

    CONFIGS /
    "01_independent_inference_architecture.json"

)

save_csv(

    stage_register,

    TABLES /
    "01_inference_stage_register.csv"

)

save_csv(

    rules,

    TABLES /
    "01_leakage_prevention_register.csv"

)

save_csv(

    criteria_register,

    TABLES /
    "01_practical_effect_criteria_register.csv"

)

save_csv(

    approval_candidates,

    TABLES /
    "01_approval_evidence_candidates.csv"

)

save_csv(

    CHECKS,

    TABLES /
    "01_inference_architecture_validation_checks.csv"

)

save_json({

    "script": "01_independent_inference_architecture",

    "all_validation_checks_passed": True,

    "architecture_registered": True,

    "synthetic_validation_completed": True,

    "inference_stages": len(stage_register),

    "leakage_prevention_rules": len(rules),

    "practical_effect_criteria": len(criteria_register),

    "actual_partition_isolation_validated": False,

    "independent_prediction_performed": False,

    "additional_model_training_performed": False,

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
   "01_independent_inference_architecture_manifest.json")


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("01 | FINAL INDEPENDENT INFERENCE ARCHITECTURE SUMMARY")
print("=" * 72)

print(
    f"Inherited artifacts verified : {len(VERIFIED)}"
)

print("Frozen artifacts verified    : 422")

print(
    f"Inference stages             : {len(stage_register)}"
)

print(
    f"Leakage prevention rules     : {len(rules)}"
)

print(
    f"Practical effect criteria    : {len(criteria_register)}"
)

print(
    f"Approval evidence candidates : {len(approval_candidates)}"
)

print(
    f"Validation checks            : {len(CHECKS)}"
)

print("Failed validation checks     : 0")

print("\nRESEARCH STATUS")

print("Inference architecture        : REGISTERED")
print("Synthetic partition isolation : VALIDATED")
print("Original loader                : PRESERVED")
print("Reserved partition mapping     : PENDING")
print("Calibration reconciliation     : PENDING")
print("Practical effect approval      : PENDING RECONCILIATION")
print("Actual partition isolation     : NOT EVALUATED")
print("Primary classifier             : B02 PRESERVED")
print("Primary defect predictor       : D02 PRESERVED")
print("Primary hypotheses H1/H2/H3     : UNTESTED")
print("Additional model training       : BLOCKED")
print("Independent prediction          : BLOCKED")
print("Formal hypothesis testing       : BLOCKED")
print("Reserved calibration access     : BLOCKED")
print("Outer test access               : BLOCKED")
print("Frozen artifacts modified       : NO")

print("\n" + "=" * 72)
print("01 | INDEPENDENT INFERENCE ARCHITECTURE COMPLETED")
print("=" * 72)
