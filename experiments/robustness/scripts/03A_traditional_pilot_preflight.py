from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import ast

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

        for block in iter(
            lambda: f.read(1048576), b""
        ):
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
print("03A | TRADITIONAL CLASSIFIER PILOT PREFLIGHT")
print("=" * 72)


# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

check(
    "No subsequent robustness training manifests",
    not any(
        p.name[:2].isdigit()
        and int(p.name[:2]) >= 3
        and not p.name.startswith("03A_")
        for p in V.glob("*manifest.json")
    )
)

for directory in [
    BASE / "outputs/validated",
    ASSOC / "outputs/validated",
    ERROR / "outputs/validated",
    SELECT / "outputs/validated",
    V
]:

    for path in sorted(directory.glob("*manifest.json")):

        if directory == V and path.name.startswith("03A_"):
            continue

        manifest = read_json(path)

        if "exported_artifacts" not in manifest:
            continue

        check(
            f"Previous validation: {path.name}",
            manifest["all_validation_checks_passed"]
        )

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


release_path = FREEZE / "DSHC_v1_release_manifest.json"

release = read_json(release_path)
release_hash = sha256(release_path)

initial = read_json(
    V / "00_phase8_workspace_manifest.json"
)

check(
    "Frozen release unchanged",
    release_hash == initial["frozen_release_manifest_sha256"]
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
        f"Frozen integrity: {relative}",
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
# 2. CONDITIONAL PILOT AUTHORIZATION
# ============================================================

auth_path = verified_file(
    C / "02A_robustness_protocol_authorization.json"
)

auth = read_json(auth_path)

approval = read_json(
    V / "02A_robustness_protocol_manifest.json"
)

budget = read_json(
    verified_file(
        C / "02A_traditional_pilot_budget.json"
    )
)

threshold_policy = read_json(
    verified_file(
        C / "02A_threshold_selection_contract.json"
    )
)

check(
    "Explicit researcher approval",
    auth["researcher_explicit_pilot_approval"]
    and approval["researcher_explicit_pilot_approval"]
)

check(
    "Conditional pilot approved",
    auth["traditional_pilot_training_conditionally_authorized"]
    and auth["pilot_preflight_authorized"]
    and budget["pilot_training_conditionally_approved"]
)

check(
    "Immediate model fitting remains blocked",
    not auth["immediate_training_authorized"]
)

check(
    "Primary experiment preserved",
    auth["primary_classifier"] == "B02"
    and auth["primary_defect_predictor"] == "D02"
    and auth["primary_classification_threshold"] == 0.5
    and auth["primary_coverage_target"] == 0.8
)

check(
    "Reserved evaluation blocked",
    not auth["outer_test_execution_authorized"]
    and not auth["reserved_calibration_access_authorized"]
    and not auth["formal_hypothesis_testing_authorized"]
)

check(
    "Pilot resource limits preserved",
    budget["outer_folds_authorized"] == 1
    and budget["crossfit_splits_authorized"] == 1
    and budget["maximum_binary_logistic_fits"] == 400
    and budget["maximum_cpu_runtime_seconds"] == 600
    and budget["maximum_parallel_training_jobs"] == 1
)

check(
    "GPU and full robustness training prohibited",
    not budget["gpu_training_allowed"]
    and not budget["transformer_training_allowed"]
    and not budget["full_nine_crossfit_execution_allowed"]
    and not budget["automatic_budget_expansion_allowed"]
)

check(
    "Threshold selection protocol preserved",
    len(threshold_policy["threshold_grid"]) == 17
    and threshold_policy["threshold_priority"][0] == 0.5
    and threshold_policy["inner_validation_only"]
    and not threshold_policy["C_reoptimization_allowed"]
    and not threshold_policy["crossfit_holdout_labels_used_for_selection"]
)


# ============================================================
# 3. RECOVER EXACT IMPLEMENTATION SOURCES
# ============================================================

source_register = pd.read_csv(
    verified_file(
        T / "02A_classifier_implementation_sources.csv"
    )
)

source_evidence = []
interfaces = []

for row in source_register.to_dict("records"):

    path = verified_file(ROOT / row["path"])

    check(
        f"Source register checksum: {path.name}",
        sha256(path) == row["sha256"]
    )

    if path.suffix != ".py":
        continue

    source = path.read_text()
    tree = ast.parse(source)

    source_evidence.append({
        "filename": path.name,
        "path": row["path"],
        "sha256": sha256(path),
        "source": source
    })

    for node in tree.body:

        if isinstance(node, ast.FunctionDef):

            interfaces.append({
                "filename": path.name,
                "class": "",
                "function": node.name,
                "signature": ast.unparse(node.args)
            })

        elif isinstance(node, ast.ClassDef):

            for method in node.body:

                if isinstance(method, ast.FunctionDef):

                    interfaces.append({
                        "filename": path.name,
                        "class": node.name,
                        "function": method.name,
                        "signature": ast.unparse(method.args)
                    })


check(
    "Classifier implementation sources recovered",
    len(source_evidence) > 0
)

save_json(
    V / "03A_classifier_source_evidence.json",
    source_evidence
)

save_csv(
    T / "03A_existing_training_interfaces.csv",
    interfaces
)


# ============================================================
# 4. FROZEN PARTITION SCHEMA DISCOVERY
# ============================================================

# Inspect headers only. Do not parse reserved partition rows.

partition_names = [
    "05_outer_partition_assignments.csv",
    "06_crossfit_assignments.csv",
    "06_nested_base_tuning_assignments.csv",
    "06_primary_oof_prediction_slots.csv"
]

partition_profiles = []

for filename in partition_names:

    path = frozen_file(filename)

    header = pd.read_csv(path, nrows=0)

    check(
        f"Nonempty partition schema: {filename}",
        len(header.columns) > 0
    )

    partition_profiles.append({
        "filename": filename,
        "path": str(path.relative_to(FREEZE)),
        "sha256": sha256(path),
        "columns": header.columns.tolist(),
        "data_rows_parsed": 0
    })

save_json(
    V / "03A_frozen_partition_schemas.json",
    partition_profiles
)


# ============================================================
# 5. RECOVER B02 HYPERPARAMETER RECORDS
# ============================================================

# Restrict inspection to verified baseline tuning or
# configuration artifacts. Do not inspect gold outcomes,
# reserved predictions or requirement text.

tuning_sources = []
tuning_candidates = []

keywords = [
    "tuning",
    "hyperparameter",
    "selection",
    "configuration"
]

for relative, digest in sorted(VERIFIED.items()):

    path = ROOT / relative

    if not path.is_relative_to(BASE):
        continue

    if path.suffix not in [".csv", ".json"]:
        continue

    if not any(
        word in path.name.lower()
        for word in keywords
    ):
        continue

    if any(
        word in path.name.lower()
        for word in [
            "prediction",
            "gold",
            "calibration",
            "outer_test"
        ]
    ):
        continue

    if path.suffix == ".csv":

        header = pd.read_csv(path, nrows=0)

        tuning_sources.append({
            "path": relative,
            "format": "CSV",
            "columns": header.columns.tolist(),
            "sha256": digest
        })

        names = {
            name.lower(): name
            for name in header.columns
        }

        model_column = next(
            (
                names[name]
                for name in [
                    "model",
                    "model_id",
                    "classifier",
                    "configuration"
                ]
                if name in names
            ),
            None
        )

        safe_columns = []

        for name in header.columns:

            lower = name.lower()

            if lower in [
                "model", "model_id", "classifier",
                "configuration", "outer_fold",
                "crossfit_fold", "inner_fold",
                "nested_fold", "c", "selected_c",
                "best_c", "candidate_c", "selected",
                "is_selected", "selection_metric",
                "mean_validation_score",
                "mean_child_micro_f1",
                "validation_child_micro_f1",
                "status", "scope", "role"
            ]:

                safe_columns.append(name)

        if model_column and safe_columns:

            frame = pd.read_csv(
                path,
                usecols=safe_columns,
                keep_default_na=False
            )

            subset = frame.loc[
                frame[model_column].astype(str).eq("B02")
            ]

            if not subset.empty:

                tuning_candidates.append({
                    "path": relative,
                    "matched_rows": len(subset),
                    "columns": safe_columns,
                    "records": json.loads(
                        subset.head(30).to_json(
                            orient="records"
                        )
                    )
                })

    else:

        document = read_json(path)

        tuning_sources.append({
            "path": relative,
            "format": "JSON",
            "top_level_keys": (
                list(document)
                if isinstance(document, dict)
                else []
            ),
            "sha256": digest
        })


save_json(
    V / "03A_tuning_source_inventory.json",
    tuning_sources
)

save_json(
    V / "03A_B02_tuning_candidate_evidence.json",
    tuning_candidates
)


# ============================================================
# 6. RECOVER RELEVANT IMPLEMENTATION FUNCTIONS
# ============================================================

relevant_functions = []

terms = [
    "load",
    "crossfit",
    "nested",
    "tuning",
    "select",
    "fit",
    "preprocess",
    "vector",
    "logistic",
    "train"
]

for evidence in source_evidence:

    tree = ast.parse(evidence["source"])

    for node in tree.body:

        if isinstance(node, ast.FunctionDef):

            if any(
                word in node.name.lower()
                for word in terms
            ):

                relevant_functions.append({
                    "filename": evidence["filename"],
                    "function": node.name,
                    "source": ast.unparse(node)
                })

        elif isinstance(node, ast.ClassDef):

            for method in node.body:

                if not isinstance(method, ast.FunctionDef):
                    continue

                if any(
                    word in method.name.lower()
                    for word in terms
                ):

                    relevant_functions.append({
                        "filename": evidence["filename"],
                        "function": (
                            f"{node.name}.{method.name}"
                        ),
                        "source": ast.unparse(method)
                    })


save_json(
    V / "03A_relevant_training_function_evidence.json",
    relevant_functions
)


# ============================================================
# 7. PRELIMINARY COMPUTATIONAL BUDGET
# ============================================================

# Conservative upper bounds:
# 49 outputs, two weighting conditions,
# K nested fits plus one full crossfit refit.
# Threshold evaluation itself requires no extra model fits.

fit_budget_profiles = []

for nested_folds in [2, 3, 4, 5]:

    upper_bound = (
        49 * 2 * (nested_folds + 1)
    )

    fit_budget_profiles.append({
        "nested_folds": nested_folds,
        "outputs": 49,
        "weighting_conditions": 2,
        "maximum_binary_fits": upper_bound,
        "within_400_fit_budget": upper_bound <= 400,
        "actual_fit_count_verified": False
    })

save_csv(
    T / "03A_preliminary_binary_fit_budget.csv",
    fit_budget_profiles
)


# ============================================================
# 8. PREFLIGHT GATES
# ============================================================

gates = [
    (
        "PF01",
        "Researcher conditional pilot approval",
        "PASS"
    ),
    (
        "PF02",
        "Frozen protocol integrity",
        "PASS"
    ),
    (
        "PF03",
        "Inherited artifact integrity",
        "PASS"
    ),
    (
        "PF04",
        "Original implementation source recovery",
        "PASS"
    ),
    (
        "PF05",
        "Frozen partition schema recovery",
        "PASS"
    ),
    (
        "PF06",
        "Exact selected B02 C reconciliation",
        "PENDING"
    ),
    (
        "PF07",
        "Actual nested partition reconciliation",
        "PENDING"
    ),
    (
        "PF08",
        "Leakage-component separation",
        "PENDING"
    ),
    (
        "PF09",
        "Guarded development training interface",
        "PENDING"
    ),
    (
        "PF10",
        "Actual binary-fit count and runtime enforcement",
        "PENDING"
    ),
    (
        "PF11",
        "Original B02 reference reproduction",
        "PENDING"
    )
]

gate_rows = [
    {
        "gate": identifier,
        "description": description,
        "status": status
    }
    for identifier, description, status in gates
]

save_csv(
    T / "03A_pilot_preflight_gates.csv",
    gate_rows
)


# ============================================================
# 9. ARTIFACT PRESERVATION
# ============================================================

for relative, expected in VERIFIED.items():

    check(
        f"Inherited artifact preserved: {relative}",
        sha256(ROOT / relative) == expected
    )

for relative, expected in inventory.items():

    check(
        f"Frozen artifact preserved: {relative}",
        sha256(FREEZE / relative) == expected
    )

check(
    "Frozen release preserved",
    sha256(release_path) == release_hash
)

save_csv(
    T / "03A_preflight_validation_checks.csv",
    CHECKS
)


# ============================================================
# 10. COMPACT REPORT
# ============================================================

report = f"""
========================================================================
03A | FINAL TRADITIONAL PILOT PREFLIGHT SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Implementation sources       : {len(source_evidence)}
Training interfaces recovered: {len(interfaces)}
Relevant functions recovered : {len(relevant_functions)}
Frozen partition schemas     : {len(partition_profiles)}
Tuning sources identified    : {len(tuning_sources)}
B02 tuning candidate sources : {len(tuning_candidates)}
Preflight gates passed       : 5/11
Preflight gates pending      : 6/11
Maximum binary fit budget    : 400
Maximum runtime seconds      : 600
New models trained           : 0
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

RESEARCH STATUS
Researcher pilot approval    : VERIFIED
Frozen protocol              : PRESERVED
Training source evidence     : RECOVERED
Partition schemas            : RECOVERED
Exact selected C             : PENDING REVIEW
Partition separation         : PENDING VALIDATION
Training interface           : PENDING IMPLEMENTATION
Immediate fitting            : BLOCKED
Full robustness training     : BLOCKED
Primary classifier           : B02 PRESERVED
Primary hypotheses H1/H2/H3   : UNTESTED
Formal hypothesis testing    : BLOCKED
Reserved calibration access  : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

report_path = (
    OUT / "reports/03A_traditional_pilot_preflight_report.txt"
)

report_path.write_text(report)
SAVED.append(report_path)


# ============================================================
# 11. FINAL MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",
    "phase": 8,
    "script": "03A",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,
    "frozen_release_manifest_sha256": release_hash,

    "pilot_authorization_sha256": sha256(auth_path),

    "researcher_explicit_pilot_approval_verified": True,

    "implementation_sources_recovered": len(source_evidence),
    "training_interfaces_recovered": len(interfaces),
    "relevant_functions_recovered": len(relevant_functions),

    "frozen_partition_schemas_recovered": 4,
    "partition_data_rows_parsed": 0,

    "tuning_sources_identified": len(tuning_sources),
    "B02_tuning_candidate_sources": len(tuning_candidates),

    "preflight_gates_passed": 5,
    "preflight_gates_pending": 6,

    "source_recovery_completed": True,
    "exact_selected_C_reconciled": False,
    "nested_partition_reconciliation_completed": False,
    "leakage_component_separation_validated": False,
    "training_interface_validated": False,

    "maximum_binary_fit_budget": 400,
    "maximum_runtime_seconds": 600,

    "pilot_preflight_completed": False,
    "immediate_model_fitting_authorized": False,

    "new_models_trained": 0,
    "empirical_robustness_training_performed": False,
    "joint_model_training_performed": False,

    "primary_classifier_changed": False,
    "primary_threshold_changed": False,
    "primary_hypotheses_changed": False,

    "independent_evaluation_performed": False,
    "empirical_hypotheses_tested": False,

    "formal_hypothesis_testing_authorized": False,
    "reserved_calibration_access_authorized": False,
    "outer_test_execution_authorized": False,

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
    V / "03A_traditional_pilot_preflight_manifest.json",
    manifest
)

print(report)

print("FROZEN PARTITION SCHEMAS")

for item in partition_profiles:

    print(
        item["filename"],
        ":",
        ", ".join(item["columns"])
    )

print("\nEXISTING TRAINING INTERFACES")

print(
    pd.DataFrame(interfaces).to_string(index=False)
)

print("\nTUNING SOURCE INVENTORY")

for item in tuning_sources:

    print(item["path"])

    print(
        item.get(
            "columns",
            item.get("top_level_keys", [])
        )
    )

print("\nB02 TUNING CANDIDATE EVIDENCE")

print(
    json.dumps(
        tuning_candidates,
        indent=2
    )
)

print("\nPRELIMINARY FIT BUDGET")

print(
    pd.DataFrame(
        fit_budget_profiles
    ).to_string(index=False)
)
