import hashlib
import json
import platform

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.cwd()

WORK = ROOT / "experiments/independent_evaluation"

ROBUSTNESS = ROOT / "experiments/robustness"

BASELINES = ROOT / "experiments/baselines"

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"
CONFIGS = WORK / "configs"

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

    check(
        f"Manifest exists: {path.name}",
        path.is_file()
    )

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
# 1. VERIFY PHASE 8 APPROVAL
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
print("00 | WORKSPACE INITIALIZATION AND PROTOCOL AUDIT")
print("=" * 72)

closure_manifest_path = (

    ROBUSTNESS / "outputs/validated" /

    "11_phase8_scientific_closure_manifest.json"

)

closure_manifest = verify_manifest(
    closure_manifest_path
)

closure_path = (

    ROBUSTNESS / "configs" /

    "11_phase8_scientific_closure.json"

)

closure = json.loads(
    closure_path.read_text()
)

check(
    "Phase 8 scientific closure approved",
    closure["phase8_scientific_closure_approved"]
    is True
)

check(
    "Explicit researcher approval",
    closure["researcher_explicit_approval"]
    is True
)

check(
    "Phase 9 planning authorized",
    closure["next_phase_planning_authorized"]
    is True
)

check(
    "Technical readiness gates passed",
    closure_manifest[
        "technical_readiness_gates_passed"
    ] == 12
)

for field in [

    "next_phase_empirical_execution_authorized",

    "formal_hypothesis_testing_authorized",

    "reserved_calibration_access_authorized",

    "outer_test_access_authorized"

]:

    check(
        f"Restricted operation remains blocked: {field}",
        closure[field] is False
    )


# ============================================================
# 2. VERIFY PHASE 8 INHERITED MANIFESTS
# ============================================================

manifest_register_path = (

    ROBUSTNESS / "outputs/tables" /

    "11_phase8_manifest_register.csv"

)

manifest_register = pd.read_csv(
    manifest_register_path
)

check(
    "Phase 8 manifest count",
    len(manifest_register) == 20
)

for row in manifest_register.itertuples(index=False):

    path = ROOT / row.manifest

    check(
        f"Phase 8 manifest preserved: {path.name}",
        sha256(path) == row.sha256
    )

    verify_manifest(path)


# ============================================================
# 3. FROZEN RELEASE VERIFICATION
# ============================================================

release_path = (
    FREEZE / "DSHC_v1_release_manifest.json"
)

release_hash = sha256(release_path)

check(
    "Frozen release checksum",
    release_hash ==
    closure["frozen_release_manifest_sha256"]
)

check(
    "Original frozen release identity",
    release_hash ==
    "a109f60d8e1aec0cf51440acf0724379ab0724a81796bf8dbb37790d8d81511b"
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
# 4. RECOVER FROZEN EXPERIMENTAL SPECIFICATION
# ============================================================

matches = list(

    FREEZE.rglob(
        "11C_final_experimental_specification.json"
    )

)

check(
    "Unique frozen experimental specification",
    len(matches) == 1
)

spec_path = matches[0]

check(
    "Specification in frozen inventory",
    spec_path in FROZEN_HASHES
)

spec = json.loads(
    spec_path.read_text()
)

check(
    "Primary selective comparison preserved",
    spec["primary_selective_comparison"]
    == ["S04", "S05"]
)

check(
    "Primary coverage preserved",
    spec["primary_coverage"] == 0.8
)

check(
    "Primary backoff cost preserved",
    spec["hierarchical_loss_policy"][
        "correct_parent_backoff_cost"
    ] == 0.5
)

check(
    "Registered backoff sensitivity preserved",
    spec["hierarchical_loss_policy"][
        "backoff_cost_sensitivity"
    ] == [0.25, 0.5, 0.75]
)

risk_config = spec[
    "action_risk_configuration"
]

check(
    "Frozen action-risk estimator",
    risk_config["estimator"]
    == "Ridge regression"
)

check(
    "Frozen Ridge regularization",
    risk_config["regularization_alpha"] == 1.0
)

check(
    "Frozen minimum action support",
    risk_config["minimum_eligible_training_records"] == 50
    and risk_config["minimum_eligible_training_components"] == 10
)

bootstrap = spec["bootstrap_policy"]

check(
    "Registered bootstrap repetitions",
    bootstrap["replicates"] == 10000
)

check(
    "Registered bootstrap seed",
    bootstrap["seed"] == 2026
)

check(
    "Registered bootstrap resampling",
    bootstrap["resampling_unit"] == "leakage_group"
    and bootstrap["stratification_variable"] == "outer_fold"
)

check(
    "Registered confidence level",
    bootstrap["confidence_level"] == 0.95
)


# ============================================================
# 5. RECOVER APPROVED BASELINE AMENDMENT
# ============================================================

baseline_manifest = (

    BASELINES / "outputs/validated" /

    "10_scientific_baseline_approval_manifest.json"

)

verify_manifest(baseline_manifest)

amendment_path = (

    BASELINES / "configs" /

    "10_approved_baseline_amendment.json"

)

check(
    "Approved baseline amendment registered",
    relative(amendment_path) in VERIFIED
)

amendment = json.loads(
    amendment_path.read_text()
)

check(
    "Baseline amendment approved",
    amendment["researcher_explicit_approval"]
    is True
)

check(
    "Primary classifier B02",
    amendment["primary_classifier"] == "B02"
)

check(
    "Primary defect predictor D02",
    amendment["primary_defect_predictor"] == "D02"
)

check(
    "Primary defect non-conformance",
    amendment["primary_defect"] == "non_conformance"
)

check(
    "Primary error comparison",
    amendment["primary_error_comparison"]
    == ["E03", "E04"]
)

check(
    "Primary classification threshold",
    amendment["classification_threshold"] == 0.5
)

check(
    "Research hypotheses unchanged",
    amendment["hypotheses_modified"] is False
)

check(
    "Dataset and partition definitions unchanged",
    amendment["dataset_modified"] is False
    and amendment["partitions_modified"] is False
)


# ============================================================
# 6. RECOVER REGISTERED EVALUATION UTILITIES
# ============================================================

utility_names = [

    "dshc_evaluation_metrics.py",

    "dshc_statistical_inference_v2.py",

    "dshc_selective_policy_v2.py"

]

utility_register = []

for name in utility_names:

    matches = list(
        FREEZE.rglob(name)
    )

    check(
        f"Unique frozen utility: {name}",
        len(matches) == 1
    )

    path = matches[0]

    check(
        f"Registered evaluation utility: {name}",
        path in FROZEN_HASHES
    )

    utility_register.append({

        "utility": name,

        "source": relative(path),

        "sha256": sha256(path),

        "status": "FROZEN_VERIFIED"

    })


# ============================================================
# 7. INHERITED FINAL EVALUATION REQUIREMENTS
# ============================================================

requirements_path = (

    ROBUSTNESS / "outputs/tables" /

    "11_final_evaluation_requirements.csv"

)

check(
    "Inherited requirement register verified",
    relative(requirements_path) in VERIFIED
)

requirements = pd.read_csv(
    requirements_path
)

check(
    "Outstanding planning requirements",
    len(requirements) == 10
)

check(
    "All inherited requirements retained",
    requirements["status"].eq("OPEN").all()
)

requirements["phase9_status"] = (
    "PENDING_RECONCILIATION"
)

requirements["empirical_execution_authorized"] = False


# ============================================================
# 8. REGISTER PHASE 9 IMPLEMENTATION PLAN
# ============================================================

steps = [

    (
        "00",
        "Workspace initialization and frozen protocol audit",
        "COMPLETED"
    ),

    (
        "01",
        "Independent inference architecture",
        "PENDING"
    ),

    (
        "02",
        "Classification and defect prediction integration",
        "PENDING"
    ),

    (
        "03",
        "Error estimator integration",
        "PENDING"
    ),

    (
        "04",
        "Hierarchical action-risk integration",
        "PENDING"
    ),

    (
        "05",
        "Secondary selective policy integration",
        "PENDING"
    ),

    (
        "06",
        "Sensitivity analysis integration",
        "PENDING"
    ),

    (
        "07",
        "Defect-error association inference integration",
        "PENDING"
    ),

    (
        "08",
        "Statistical inference validation",
        "PENDING"
    ),

    (
        "09",
        "End-to-end synthetic validation",
        "PENDING"
    ),

    (
        "10",
        "Final execution readiness and authorization",
        "PENDING"
    )

]

implementation_plan = [

    {

        "script": number,

        "description": description,

        "status": status,

        "reserved_partition_access_authorized": False

    }

    for number, description, status in steps

]


# ============================================================
# 9. REGISTER INITIAL AUTHORIZATION
# ============================================================

authorization = {

    "research_name": "DSHC",

    "phase": 9,

    "initialized_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "phase8_scientific_closure_verified": True,

    "phase9_planning_authorized": True,

    "implementation_plan_status": "PROVISIONAL",

    "primary_classifier": "B02",

    "primary_defect_predictor": "D02",

    "primary_defect": "non_conformance",

    "primary_error_comparison": [
        "E03", "E04"
    ],

    "primary_selective_comparison": [
        "S04", "S05"
    ],

    "classification_threshold": 0.5,

    "primary_coverage": 0.8,

    "primary_parent_backoff_cost": 0.5,

    "bootstrap_replicates": 10000,

    "bootstrap_seed": 2026,

    "robustness_variants": {

        "R-B01": "EXPLORATORY",

        "R-B02": "EXPLORATORY",

        "R-B03": "EXPLORATORY"

    },

    "independent_inference_architecture_approved": False,

    "additional_model_training_authorized": False,

    "independent_prediction_authorized": False,

    "reserved_calibration_access_authorized": False,

    "outer_test_access_authorized": False,

    "formal_hypothesis_testing_authorized": False,

    "frozen_release_manifest_sha256": release_hash,

    "frozen_specification_source": relative(spec_path),

    "frozen_specification_sha256": sha256(spec_path)

}


# ============================================================
# 10. FINAL INTEGRITY VALIDATION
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
# 11. SAVE WORKSPACE ARTIFACTS
# ============================================================

save_json(

    authorization,

    CONFIGS /
    "00_phase9_authorization.json"

)

save_json({

    "python": platform.python_version(),

    "platform": platform.platform(),

    "numpy": np.__version__,

    "pandas": pd.__version__,

    "scikit_learn": sklearn.__version__

}, CONFIGS /
   "00_computational_environment.json")

save_json({

    "frozen_specification_source": relative(spec_path),

    "hierarchical_loss_policy":
        spec["hierarchical_loss_policy"],

    "action_risk_configuration":
        spec["action_risk_configuration"],

    "annotation_policy":
        spec["annotation_policy"],

    "bootstrap_policy":
        spec["bootstrap_policy"],

    "approved_baseline_amendment":
        amendment

}, CONFIGS /
   "00_registered_protocol_extracts.json")

save_csv(

    utility_register,

    TABLES /
    "00_frozen_evaluation_utility_register.csv"

)

save_csv(

    requirements,

    TABLES /
    "00_inherited_evaluation_requirements.csv"

)

save_csv(

    implementation_plan,

    TABLES /
    "00_phase9_implementation_plan.csv"

)

save_csv(

    CHECKS,

    TABLES /
    "00_workspace_validation_checks.csv"

)

save_json({

    "script": "00_workspace_initialization",

    "all_validation_checks_passed": True,

    "phase9_workspace_initialized": True,

    "phase8_closure_verified": True,

    "phase8_manifests_verified": 20,

    "inherited_artifacts_verified": len(VERIFIED),

    "frozen_artifacts_verified": 422,

    "frozen_utilities_verified":
        len(utility_register),

    "inherited_requirements":
        len(requirements),

    "planned_scripts":
        len(implementation_plan),

    "independent_evaluation_performed": False,

    "additional_model_training_performed": False,

    "formal_hypothesis_testing_performed": False,

    "frozen_artifacts_modified": False,

    "validation_checks": len(CHECKS),

    "exported_artifacts": [

        {
            "path": relative(path),
            "sha256": sha256(path)
        }

        for path in SAVED

    ]

}, VALIDATED /
   "00_phase9_workspace_manifest.json")


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("00 | FINAL PHASE 9 WORKSPACE SUMMARY")
print("=" * 72)

print("Phase 8 manifests verified   : 20")

print(
    f"Inherited artifacts verified : {len(VERIFIED)}"
)

print("Frozen artifacts verified    : 422")

print(
    f"Frozen evaluation utilities  : {len(utility_register)}"
)

print(
    f"Inherited requirements       : {len(requirements)}"
)

print(
    f"Proposed implementation steps: {len(implementation_plan)}"
)

print(
    f"Validation checks            : {len(CHECKS)}"
)

print("Failed validation checks     : 0")

print("\nRESEARCH STATUS")

print("Phase 8 scientific closure   : APPROVED")
print("Phase 9 workspace             : INITIALIZED")
print("Frozen protocol               : RECOVERED")
print("Baseline amendment            : VERIFIED")
print("Primary classifier            : B02")
print("Primary defect predictor      : D02")
print("Primary error comparison      : E03 VS E04")
print("Primary selective comparison  : S04 VS S05")
print("Primary coverage target       : 80%")
print("Inference architecture        : PENDING")
print("Additional model training      : BLOCKED")
print("Independent prediction         : BLOCKED")
print("Formal hypothesis testing     : BLOCKED")
print("Reserved calibration access    : BLOCKED")
print("Outer test access             : BLOCKED")
print("Frozen artifacts modified      : NO")

print("\n" + "=" * 72)
print("00 | PHASE 9 WORKSPACE INITIALIZATION COMPLETED")
print("=" * 72)
