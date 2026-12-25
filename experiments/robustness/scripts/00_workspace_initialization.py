from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import shutil
import platform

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
print("00 | WORKSPACE AND ROBUSTNESS PROTOCOL AUDIT")
print("=" * 72)


# ============================================================
# 1. WORKSPACE VALIDATION
# ============================================================

directories = [
    WORK / "scripts",
    WORK / "configs",
    WORK / "models",
    WORK / "logs"
] + [
    OUT / name for name in [
        "reports",
        "tables",
        "figures",
        "validated",
        "predictions",
        "metrics"
    ]
]

for path in directories:
    check(
        f"Workspace directory: {path.name}",
        path.is_dir()
    )

check(
    "No subsequent Phase 8 manifests",
    not any(
        p.name[:2].isdigit()
        and int(p.name[:2]) >= 1
        for p in V.glob("*manifest.json")
    )
)


# ============================================================
# 2. INHERITED ARTIFACT VERIFICATION
# ============================================================

collections = {}

for phase, directory in [
    ("phase4", BASE / "outputs/validated"),
    ("phase5", ASSOC / "outputs/validated"),
    ("phase6", ERROR / "outputs/validated"),
    ("phase7", SELECT / "outputs/validated")
]:

    manifests = {}

    for path in sorted(directory.glob("*manifest.json")):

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
p5 = collections["phase5"]
p6 = collections["phase6"]
p7 = collections["phase7"]

required_p4 = {
    f"{i:02d}" for i in range(14)
} | {
    "08A", "08B", "08C", "08D", "13A"
}

required_p7 = {
    f"{i:02d}" for i in range(10)
} | {"04A"}

check(
    "Phase 4 complete",
    required_p4 <= set(p4)
)

check(
    "Phase 5 complete",
    {f"{i:02d}" for i in range(10)} <= set(p5)
)

check(
    "Phase 6 complete",
    {f"{i:02d}" for i in range(10)} <= set(p6)
)

check(
    "Phase 7 complete",
    required_p7 <= set(p7)
)


# ============================================================
# 3. FROZEN RELEASE INTEGRITY
# ============================================================

release_path = FREEZE / "DSHC_v1_release_manifest.json"

release = read_json(release_path)
release_hash = sha256(release_path)

check(
    "Frozen release preserved",
    release_hash == p7["09"][
        "frozen_release_manifest_sha256"
    ]
)

inventory = {
    item["path"]: item["sha256"]
    for item in release["artifacts"]
}

check(
    "Frozen artifact count",
    len(inventory) == 422
    and len(release["artifacts"]) == 422
)

for relative, expected in inventory.items():

    check(
        f"Frozen artifact integrity: {relative}",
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
# 4. SCIENTIFIC AUTHORIZATION
# ============================================================

closure = p7["09"]

check(
    "Previous scientific closures approved",
    p4["13A"]["phase4_scientific_closure_approved"]
    and p5["09"]["phase5_scientific_closure_approved"]
    and p6["09"]["phase6_scientific_closure_approved"]
    and closure["phase7_scientific_closure_approved"]
)

check(
    "Explicit Phase 7 closure approval",
    closure["researcher_explicit_closure_approval"]
)

check(
    "Phase 8 planning authorized",
    closure["phase8_development_planning_authorized"]
    and closure["phase8_protocol_verification_authorized"]
)

check(
    "Empirical robustness training remains blocked",
    not closure[
        "phase8_empirical_robustness_training_authorized"
    ]
)

check(
    "Joint-model training remains blocked",
    not closure["phase8_joint_model_training_authorized"]
)

check(
    "Primary configurations preserved",
    closure["primary_classifier"] == "B02"
    and closure["primary_defect_predictor"] == "D02"
    and closure["primary_comparison"] == ["S04", "S05"]
    and closure["primary_coverage_target"] == 0.8
)

check(
    "Primary baseline replacement prohibited",
    not closure["primary_baseline_replacement_authorized"]
)

check(
    "Primary hypotheses remain untested",
    all(
        closure[key] == "UNTESTED"
        for key in [
            "H1_status",
            "H2_status",
            "H3_status"
        ]
    )
)

check(
    "Reserved evaluation remains blocked",
    not closure["outer_test_execution_authorized"]
    and not closure["reserved_calibration_access_authorized"]
    and not closure["formal_hypothesis_testing_authorized"]
    and not closure["full_transformer_budget_authorized"]
)


# ============================================================
# 5. FROZEN ROBUSTNESS PROTOCOL RECOVERY
# ============================================================

protocol_names = [
    "07_base_model_configurations.json",
    "07_error_estimator_feature_sets.json",
    "07_error_estimator_configuration.json",
    "07_hierarchical_baseline_policy.json",
    "07_feature_numerical_policy.json",
    "08_hierarchical_loss_policy.json",
    "08_selective_prediction_policy.json",
    "08_selective_comparison_policy.json",
    "08_metric_aggregation_policy.json",
    "08_model_selection_metric_policy.json",
    "11A_integration_protocol_amendments.json",
    "11C_final_experimental_specification.json"
]

protocols = {}
protocol_register = []

for filename in protocol_names:

    path = frozen_file(filename)

    document = read_json(path)

    check(
        f"Valid protocol: {filename}",
        isinstance(document, (dict, list))
        and len(document) > 0
    )

    protocols[filename] = document

    protocol_register.append({
        "filename": filename,
        "frozen_path": str(path.relative_to(FREEZE)),
        "sha256": sha256(path),
        "status": "VERIFIED"
    })

save_json(
    V / "00_frozen_robustness_protocol_snapshot.json",
    protocols
)

save_csv(
    T / "00_frozen_robustness_protocol_register.csv",
    protocol_register
)


# ============================================================
# 6. DEVELOPMENT EVIDENCE RECOVERY
# ============================================================

sources = {
    "baseline_configuration":
        BASE / "configs/10_approved_baseline_amendment.json",

    "feature_configuration":
        BASE / "configs/13A_canonical_feature_contract.json",

    "association_limitations":
        ASSOC / "outputs/tables"
        / "09_research_limitations_register.csv",

    "error_prediction_findings":
        ERROR / "outputs/tables"
        / "09_phase6_scientific_findings.csv",

    "selective_findings":
        SELECT / "outputs/tables"
        / "09_phase7_scientific_findings.csv",

    "coverage_feasibility":
        SELECT / "outputs/tables"
        / "02_fold_coverage_feasibility.csv",

    "action_risk_diagnostics":
        SELECT / "outputs/tables"
        / "06_matched_action_risk_diagnostics.csv",

    "remaining_requirements":
        SELECT / "outputs/tables"
        / "08_remaining_methodological_requirements.csv"
}

source_register = []

for name, path in sources.items():

    verified_file(path)

    source_register.append({
        "source": name,
        "path": str(path.relative_to(ROOT)),
        "sha256": sha256(path),
        "status": "VERIFIED"
    })

save_csv(
    T / "00_development_evidence_register.csv",
    source_register
)

baseline = read_json(
    sources["baseline_configuration"]
)

features = read_json(
    sources["feature_configuration"]
)

E03 = features["feature_columns"]["E03"]
E04 = features["feature_columns"]["E04"]

check(
    "Matched error and action-risk features preserved",
    len(E03) == 155
    and len(E04) == 156
    and E04 == E03 + [
        "predicted_non_conformance_probability"
    ]
)

check(
    "Primary coverage limitation preserved",
    closure["primary_coverage_feasible_development_folds"] == 0
    and closure["primary_coverage_shortfall_slots"] == 1084
)

requirements = pd.read_csv(
    sources["remaining_requirements"],
    keep_default_na=False
)

check(
    "Outstanding requirements preserved",
    len(requirements) == 14
    and requirements["status"].eq("PENDING").all()
)


# ============================================================
# 7. CONSOLIDATED RESEARCH PROBLEM REGISTER
# ============================================================

problems = [
    {
        "id": "RB01",
        "problem": "Weak primary hierarchical classifier",
        "evidence": "Low child-level development F1",
        "investigation":
            "Controlled stronger-classifier robustness",
        "priority": "HIGH"
    },
    {
        "id": "RB02",
        "problem": "Insufficient automated candidates",
        "evidence": (
            f"{closure['maximum_development_automated_coverage']:.4f}"
        ),
        "investigation":
            "Classifier and candidate coverage diagnostics",
        "priority": "HIGH"
    },
    {
        "id": "RB03",
        "problem": "Training-absent gold categories",
        "evidence": "Previously identified structural errors",
        "investigation":
            "Label-support and classifier failure analysis",
        "priority": "HIGH"
    },
    {
        "id": "RB04",
        "problem": "Limited fitted error-score changes",
        "evidence": "High E03/E04 fitted ranking agreement",
        "investigation":
            "Matched operational feature ablation",
        "priority": "HIGH"
    },
    {
        "id": "RB05",
        "problem": "Limited fitted action-risk changes",
        "evidence": "High AR01/AR03 and AR02/AR04 agreement",
        "investigation":
            "Defect-information redundancy diagnostics",
        "priority": "HIGH"
    },
    {
        "id": "RB06",
        "problem": "Inconsistent defect coefficient directions",
        "evidence": "Fold-dependent fitted coefficients",
        "investigation":
            "Controlled coefficient and sensitivity analysis",
        "priority": "MEDIUM"
    },
    {
        "id": "RB07",
        "problem": "Frequent FINE risk clipping",
        "evidence": "Approximately 19 percent of fitted FINE risks",
        "investigation":
            "Independent numerical and calibration assessment",
        "priority": "MEDIUM"
    },
    {
        "id": "RB08",
        "problem": "Incomplete selective policy comparisons",
        "evidence": "S00-S03 and fine-only ablation pending",
        "investigation":
            "Secondary policy implementation",
        "priority": "HIGH"
    },
    {
        "id": "RB09",
        "problem": "Joint learning not yet evaluated",
        "evidence": "RQ4 remains exploratory",
        "investigation":
            "Frozen joint-learning feasibility review",
        "priority": "MEDIUM"
    },
    {
        "id": "RB10",
        "problem": "Adjusted association model separation",
        "evidence": "Primary A02 development fitting infeasible",
        "investigation":
            "Preserve primary analysis and approved sensitivity",
        "priority": "HIGH"
    }
]

for row in problems:
    row["status"] = "PLANNING_ONLY"
    row["empirical_training_authorized"] = False

save_csv(
    T / "00_robustness_research_problem_register.csv",
    problems
)


# ============================================================
# 8. PROVISIONAL EXPERIMENT REGISTER
# ============================================================

experiments = [
    ("R01", "Baseline failure and label support audit",
     "DEVELOPMENT_DIAGNOSTIC"),

    ("R02", "Stronger hierarchical classifier comparison",
     "ROBUSTNESS"),

    ("R03", "Candidate coverage comparison",
     "ROBUSTNESS"),

    ("R04", "Operational feature-group ablation",
     "ROBUSTNESS"),

    ("R05", "Predicted defect information analysis",
     "ROBUSTNESS"),

    ("R06", "Secondary selective policy integration",
     "REGISTERED_SECONDARY"),

    ("R07", "Matched fine-only action-risk ablation",
     "REGISTERED_SECONDARY"),

    ("R08", "Hierarchical loss cost sensitivity",
     "REGISTERED_SENSITIVITY"),

    ("R09", "Alternative population sensitivity",
     "PROVISIONAL_SENSITIVITY"),

    ("R10", "Joint versus independent learning",
     "EXPLORATORY_RQ4")
]

experiment_register = []

for identifier, experiment, scope in experiments:

    experiment_register.append({
        "experiment": identifier,
        "description": experiment,
        "proposed_scope": scope,
        "protocol_status": "PENDING_RECONCILIATION",
        "primary_protocol_changed": False,
        "training_authorized": False,
        "evaluation_authorized": False
    })

save_csv(
    T / "00_provisional_robustness_experiment_register.csv",
    experiment_register
)


# ============================================================
# 9. COMPUTATIONAL ENVIRONMENT AUDIT
# ============================================================

packages = [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "matplotlib",
    "joblib",
    "torch",
    "transformers"
]

environment = []

for package in packages:

    try:
        version = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        version = "NOT_INSTALLED"

    environment.append({
        "package": package,
        "version": version
    })

save_csv(
    T / "00_environment_profile.csv",
    environment
)

disk = shutil.disk_usage(ROOT)

hardware = {
    "platform": platform.platform(),
    "python_version": platform.python_version(),
    "processor": platform.processor(),
    "free_disk_gib": disk.free / (1024 ** 3),
    "cuda_available": False,
    "gpu_name": None,
    "gpu_memory_mib": None,
    "gpu_inspection_status": "NOT_STARTED"
}

try:

    import torch

    hardware["cuda_available"] = bool(
        torch.cuda.is_available()
    )

    if hardware["cuda_available"]:

        properties = torch.cuda.get_device_properties(0)

        hardware["gpu_name"] = properties.name

        hardware["gpu_memory_mib"] = (
            properties.total_memory / (1024 ** 2)
        )

    hardware["gpu_inspection_status"] = "COMPLETED"

except Exception as error:

    hardware["gpu_inspection_status"] = (
        f"UNAVAILABLE: {type(error).__name__}"
    )

save_json(
    V / "00_computational_environment.json",
    hardware
)


# ============================================================
# 10. EXTRACT RELEVANT FROZEN PROTOCOL SECTIONS
# ============================================================

keywords = [
    "joint",
    "ablation",
    "robustness",
    "sensitivity",
    "transformer",
    "class_weight",
    "threshold",
    "generalization"
]

extracts = []


def extract_sections(value, source, path=""):

    if isinstance(value, dict):

        for key, item in value.items():

            current = (
                f"{path}.{key}" if path else key
            )

            if any(
                keyword in key.lower()
                for keyword in keywords
            ):

                extracts.append({
                    "source": source,
                    "path": current,
                    "value": item
                })

            else:
                extract_sections(
                    item, source, current
                )

    elif isinstance(value, list):

        for index, item in enumerate(value):

            extract_sections(
                item,
                source,
                f"{path}[{index}]"
            )

    elif isinstance(value, str):

        if any(
            keyword in value.lower()
            for keyword in keywords
        ):

            extracts.append({
                "source": source,
                "path": path,
                "value": value
            })


for filename, document in protocols.items():

    extract_sections(
        document,
        filename
    )

save_json(
    V / "00_frozen_robustness_protocol_extracts.json",
    extracts
)


# ============================================================
# 11. PHASE 8 AUTHORIZATION CONTRACT
# ============================================================

authorization = {
    "research_name": "DSHC",
    "phase": 8,

    "primary_classifier": "B02",
    "primary_defect_predictor": "D02",

    "primary_error_comparison": ["E03", "E04"],
    "primary_selective_comparison": ["S04", "S05"],

    "primary_coverage_target": 0.8,

    "H1_status": "UNTESTED",
    "H2_status": "UNTESTED",
    "H3_status": "UNTESTED",
    "RQ4_status": "EXPLORATORY_PENDING",

    "development_planning_allowed": True,
    "protocol_verification_allowed": True,

    "development_baseline_failure_audit_allowed": True,

    "frozen_robustness_protocol_reconciliation_pending": True,

    "robustness_experiment_register_provisional": True,
    "stronger_classifier_specification_pending": True,

    "primary_baseline_replacement_allowed": False,
    "primary_threshold_modification_allowed": False,
    "primary_hypothesis_modification_allowed": False,
    "primary_population_modification_allowed": False,

    "empirical_robustness_training_allowed": False,
    "joint_model_training_allowed": False,
    "full_transformer_budget_allowed": False,

    "gold_operational_features_allowed": False,
    "in_sample_performance_claims_allowed": False,
    "in_sample_policy_selection_allowed": False,
    "naive_meta_cross_validation_allowed": False,

    "negative_findings_preserved": True,
    "independent_evaluation_performed": False,

    "formal_hypothesis_testing_allowed": False,
    "reserved_calibration_access_allowed": False,
    "outer_test_access_allowed": False,

    "frozen_artifact_modification_allowed": False
}

save_json(
    C / "00_phase8_authorization.json",
    authorization
)


# ============================================================
# 12. FINAL ARTIFACT PRESERVATION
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
    T / "00_workspace_validation_checks.csv",
    CHECKS
)


# ============================================================
# 13. COMPACT FINAL REPORT
# ============================================================

report = f"""
========================================================================
00 | FINAL PHASE 8 WORKSPACE SUMMARY
========================================================================
Phase 4 scripts verified      : {len(p4)}
Phase 5 scripts verified      : {len(p5)}
Phase 6 scripts verified      : {len(p6)}
Phase 7 scripts verified      : {len(p7)}
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Frozen protocols recovered   : {len(protocols)}
Protocol sections extracted  : {len(extracts)}
Development evidence sources : {len(source_register)}
Research problems registered : {len(problems)}
Provisional experiments      : {len(experiment_register)}
Inherited pending requirements: {len(requirements)}
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

COMPUTATIONAL ENVIRONMENT
Python version               : {hardware["python_version"]}
CUDA available               : {hardware["cuda_available"]}
GPU                          : {hardware["gpu_name"]}
GPU memory MiB               : {hardware["gpu_memory_mib"]}
Free disk GiB                : {hardware["free_disk_gib"]:.2f}

RESEARCH STATUS
Phase 7 scientific closure   : APPROVED
Phase 8 workspace             : INITIALIZED
Primary classifier           : B02 PRESERVED
Primary defect predictor     : D02 PRESERVED
Primary comparisons           : PRESERVED
Primary coverage target      : 80% PRESERVED
Robustness protocol           : PENDING RECONCILIATION
Baseline failure audit       : AUTHORIZED
Stronger classifier training : BLOCKED
Joint model training          : BLOCKED
Full transformer budget      : BLOCKED
Primary hypotheses H1/H2/H3   : UNTESTED
Formal hypothesis testing     : BLOCKED
Reserved calibration access  : BLOCKED
Outer test access             : BLOCKED
Frozen artifacts modified    : NO
"""

report_path = (
    OUT / "reports/00_robustness_workspace_report.txt"
)

report_path.write_text(report)
SAVED.append(report_path)


# ============================================================
# 14. FINAL MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",
    "phase": 8,
    "script": "00",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "phase4_scripts_verified": len(p4),
    "phase5_scripts_verified": len(p5),
    "phase6_scripts_verified": len(p6),
    "phase7_scripts_verified": len(p7),

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,

    "frozen_release_manifest_sha256": release_hash,
    "frozen_inventory_sha256": release["inventory_sha256"],

    "frozen_protocols_recovered": len(protocols),
    "protocol_sections_extracted": len(extracts),

    "development_evidence_sources": len(source_register),
    "research_problems_registered": len(problems),
    "provisional_experiments_registered":
        len(experiment_register),

    "inherited_pending_requirements": len(requirements),

    "phase7_scientific_closure_verified": True,
    "phase8_workspace_initialized": True,

    "development_planning_authorized": True,
    "baseline_failure_audit_authorized": True,

    "robustness_protocol_reconciliation_completed": False,

    "primary_baseline_changed": False,
    "primary_hypotheses_changed": False,

    "empirical_robustness_training_authorized": False,
    "empirical_robustness_training_performed": False,
    "joint_model_training_authorized": False,
    "joint_model_training_performed": False,

    "independent_evaluation_performed": False,
    "empirical_hypotheses_tested": False,

    "formal_hypothesis_testing_authorized": False,
    "outer_test_execution_authorized": False,
    "reserved_calibration_access_authorized": False,

    "frozen_artifacts_modified": False,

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
    V / "00_phase8_workspace_manifest.json",
    manifest
)

print(report)
