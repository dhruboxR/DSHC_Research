from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import ast

import pandas as pd
import numpy as np


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

BASE = ROOT / "experiments/baselines"
WORK = ROOT / "experiments/robustness"

OUT = WORK / "outputs"
V = OUT / "validated"
T = OUT / "tables"
C = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

CHECKS, SAVED, VERIFIED = [], [], {}

OUTER = 1
CROSSFIT = 1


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
print("03B | EXACT TRAINING RECONCILIATION")
print("=" * 72)


# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

check(
    "No subsequent training manifests",
    not any(
        p.name[:2].isdigit()
        and int(p.name[:2]) >= 3
        and not p.name.startswith(("03A_", "03B_"))
        for p in V.glob("*manifest.json")
    )
)

directories = [
    ROOT / "experiments/baselines/outputs/validated",
    ROOT / "experiments/defect_error_association/outputs/validated",
    ROOT / "experiments/error_prediction/outputs/validated",
    ROOT / "experiments/selective_classification/outputs/validated",
    V
]

for directory in directories:

    for path in sorted(directory.glob("*manifest.json")):

        if directory == V and path.name.startswith("03B_"):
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

previous = read_json(
    V / "03A_traditional_pilot_preflight_manifest.json"
)

check(
    "Previous source recovery completed",
    previous["source_recovery_completed"]
)

check(
    "Frozen release preserved",
    release_hash == previous["frozen_release_manifest_sha256"]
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
        f"Frozen integrity: {relative}",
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
# 2. PILOT AUTHORIZATION
# ============================================================

auth_path = verified_file(
    C / "02A_robustness_protocol_authorization.json"
)

auth = read_json(auth_path)

budget = read_json(
    verified_file(
        C / "02A_traditional_pilot_budget.json"
    )
)

threshold = read_json(
    verified_file(
        C / "02A_threshold_selection_contract.json"
    )
)

check(
    "Conditional pilot approval",
    auth["researcher_explicit_pilot_approval"]
    and auth["traditional_pilot_training_conditionally_authorized"]
    and budget["pilot_training_conditionally_approved"]
)

check(
    "Authorization provenance",
    sha256(auth_path)
    == previous["pilot_authorization_sha256"]
)

check(
    "Immediate training remains blocked",
    not auth["immediate_training_authorized"]
)

check(
    "Resource budget preserved",
    budget["maximum_binary_logistic_fits"] == 400
    and budget["maximum_cpu_runtime_seconds"] == 600
    and budget["maximum_parallel_training_jobs"] == 1
)

check(
    "Primary protocol preserved",
    auth["primary_classifier"] == "B02"
    and auth["primary_classification_threshold"] == 0.5
    and auth["primary_coverage_target"] == 0.8
)

check(
    "Reserved evaluation prohibited",
    not auth["reserved_calibration_access_authorized"]
    and not auth["outer_test_execution_authorized"]
    and not auth["formal_hypothesis_testing_authorized"]
)


# ============================================================
# 3. EXACT B02 SELECTED C RECOVERY
# ============================================================

selection_path = verified_file(
    BASE / "outputs/tables"
    / "04_B02_configuration_selection.csv"
)

selection = pd.read_csv(
    selection_path,
    keep_default_na=False
)

required = [
    "outer_fold",
    "crossfit_fold",
    "selection_scope",
    "C",
    "mean_child_micro_f1",
    "selected"
]

check(
    "Exact selection table schema",
    selection.columns.tolist() == required
)

selection["crossfit_numeric"] = pd.to_numeric(
    selection["crossfit_fold"],
    errors="coerce"
)

selection["outer_fold"] = pd.to_numeric(
    selection["outer_fold"],
    errors="raise"
)

selection["C"] = pd.to_numeric(
    selection["C"],
    errors="raise"
)

selected_values = (
    selection["selected"]
    .astype(str)
    .str.strip()
    .str.lower()
)

check(
    "Valid selection flags",
    selected_values.isin(
        ["true", "false", "1", "0"]
    ).all()
)

selection["selected_flag"] = selected_values.isin(
    ["true", "1"]
)

crossfit_selection = selection.loc[
    selection["crossfit_numeric"].notna()
].copy()

check(
    "Nine crossfit selection groups",
    crossfit_selection.groupby(
        ["outer_fold", "crossfit_numeric"]
    ).ngroups == 9
)

selected_rows = []

for (outer, crossfit), group in (
    crossfit_selection.groupby(
        ["outer_fold", "crossfit_numeric"]
    )
):

    chosen = group.loc[group["selected_flag"]]

    check(
        f"Fold {outer}/{crossfit}: unique selected C",
        len(chosen) == 1
        and len(group) == 3
        and set(group["C"]) == {0.1, 1.0, 10.0}
    )

    chosen = chosen.iloc[0]

    scores = pd.to_numeric(
        group["mean_child_micro_f1"],
        errors="raise"
    )

    check(
        f"Fold {outer}/{crossfit}: finite selection scores",
        np.isfinite(scores).all()
    )

    check(
        f"Fold {outer}/{crossfit}: selected C maximizes score",
        abs(
            float(chosen["mean_child_micro_f1"])
            - scores.max()
        ) <= 1e-12
    )

    selected_rows.append({
        "outer_fold": int(outer),
        "crossfit_fold": int(crossfit),
        "selection_scope": chosen["selection_scope"],
        "selected_C": float(chosen["C"]),
        "mean_child_micro_f1": float(
            chosen["mean_child_micro_f1"]
        )
    })

selected = pd.DataFrame(selected_rows)

check(
    "Nine selected C values recovered",
    len(selected) == 9
)

pilot_selection = selected.loc[
    selected["outer_fold"].eq(OUTER)
    & selected["crossfit_fold"].eq(CROSSFIT)
]

check(
    "Unique pilot C configuration",
    len(pilot_selection) == 1
)

PILOT_C = float(
    pilot_selection.iloc[0]["selected_C"]
)

save_csv(
    T / "03B_verified_B02_selected_C.csv",
    selected
)


# ============================================================
# 4. ORIGINAL B02 CONFIGURATION
# ============================================================

original = read_json(
    verified_file(
        BASE / "configs/04_B02_logistic_configuration.json"
    )
)

check(
    "Original classifier identity",
    original["model_id"] == "B02"
)

check(
    "Original B02 regularization grid",
    original["C_candidates"] == [0.1, 1.0, 10.0]
)

check(
    "Original B02 numerical settings",
    original["solver"] == "lbfgs"
    and original["max_iter"] == 2000
    and original["random_state"] == 42
    and original["class_weight"] is None
    and original["threshold"] == 0.5
)

check(
    "Original training-only preprocessing",
    original["preprocessing_fitted_per_training_partition"]
    and not original["crossfit_holdout_used_for_tuning"]
    and not original["calibration_access"]
    and not original["outer_test_access"]
)

save_json(
    V / "03B_original_B02_configuration.json",
    original
)


# ============================================================
# 5. VERIFY DEVELOPMENT PARTITION MEMBERSHIP
# ============================================================

# Only development crossfit and nested tuning
# assignment files are parsed.

def read_assignments(filename):

    path = frozen_file(filename)

    return pd.read_csv(
        path,
        dtype={
            "requirementID": str,
            "projectID": str,
            "leakage_group": str
        },
        keep_default_na=False
    )


crossfit_all = read_assignments(
    "06_crossfit_assignments.csv"
)

nested_all = read_assignments(
    "06_nested_base_tuning_assignments.csv"
)

slots = read_assignments(
    "06_primary_oof_prediction_slots.csv"
)

# Restrict assignments to the frozen primary
# development population for the selected outer fold.

primary_outer = slots.loc[
    pd.to_numeric(
        slots["outer_fold"]
    ).eq(OUTER)
].copy()

primary_ids = set(
    primary_outer["requirementID"]
)

check(
    "Primary outer development population",
    len(primary_outer) == 860
    and len(primary_ids) == 860
)

check(
    "Primary OOF slot uniqueness",
    primary_outer["requirementID"].is_unique
)

# Preserve the primary population metadata.

primary_metadata = (
    primary_outer[
        [
            "requirementID",
            "projectID",
            "leakage_group"
        ]
    ]
    .set_index("requirementID")
)

crossfit_all = crossfit_all.loc[
    pd.to_numeric(
        crossfit_all["outer_fold"]
    ).eq(OUTER)
    & crossfit_all["requirementID"].isin(
        primary_ids
    )
].copy()

nested_all = nested_all.loc[
    pd.to_numeric(
        nested_all["outer_fold"]
    ).eq(OUTER)
    & nested_all["requirementID"].isin(
        primary_ids
    )
].copy()

check(
    "Primary crossfit population preserved",
    set(crossfit_all["requirementID"])
    == primary_ids
)

check(
    "Primary nested population preserved",
    set(nested_all["requirementID"])
    == primary_ids
)

# Verify project and leakage-component metadata
# against registered primary OOF slots.

for name, frame in [
    ("Crossfit", crossfit_all),
    ("Nested", nested_all)
]:

    expected_metadata = primary_metadata.loc[
        frame["requirementID"]
    ].reset_index(drop=True)

    actual_metadata = frame[
        ["projectID", "leakage_group"]
    ].reset_index(drop=True)

    check(
        f"{name}: primary metadata reconciliation",
        actual_metadata.equals(expected_metadata)
    )

print("\nPRIMARY POPULATION RECONCILIATION")
print("Primary development requirements:", len(primary_ids))
print("Filtered crossfit rows          :", len(crossfit_all))
print("Filtered nested rows            :", len(nested_all))

crossfit = crossfit_all.loc[
    pd.to_numeric(
        crossfit_all["outer_fold"]
    ).eq(OUTER)
    & pd.to_numeric(
        crossfit_all["crossfit_fold"]
    ).eq(CROSSFIT)
].copy()

nested = nested_all.loc[
    pd.to_numeric(
        nested_all["outer_fold"]
    ).eq(OUTER)
    & pd.to_numeric(
        nested_all["crossfit_fold"]
    ).eq(CROSSFIT)
].copy()

pilot_slots = slots.loc[
    pd.to_numeric(slots["outer_fold"]).eq(OUTER)
    & pd.to_numeric(
        slots["crossfit_fold"]
    ).eq(CROSSFIT)
].copy()

check(
    "Pilot development assignments available",
    not crossfit.empty
    and not nested.empty
    and not pilot_slots.empty
)

for frame in [crossfit, nested, pilot_slots]:

    check(
        "Nonblank leakage groups",
        frame["leakage_group"].str.strip().ne("").all()
    )

    check(
        "Nonblank requirement IDs",
        frame["requirementID"].str.strip().ne("").all()
    )


def identify_roles(frame):

    roles = (
        frame["role"]
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )

    check(
        f"Exactly two partition roles: {roles}",
        len(roles) == 2
    )

    fit_names = {
        "fit",
        "train",
        "training",
        "crossfit_fit",
        "crossfit_train",
        "inner_train",
        "inner_fit",
        "tuning_train",
        "tuning_fit",
        "nested_train",
        "nested_fit",
        "nested_tuning_fit",
        "nested_tuning_train"
    }

    validation_names = {
        "holdout",
        "validation",
        "val",
        "validate",
        "crossfit_holdout",
        "crossfit_validation",
        "inner_validation",
        "inner_holdout",
        "tuning_validation",
        "tuning_holdout",
        "nested_validation",
        "nested_holdout",
        "nested_tuning_validation",
        "nested_tuning_holdout"
    }

    fit_roles = [
        role for role in roles
        if role.lower() in fit_names
    ]

    validation_roles = [
        role for role in roles
        if role.lower() in validation_names
    ]

    check(
        f"Recognized partition roles: {roles}",
        len(fit_roles) == 1
        and len(validation_roles) == 1
    )

    return fit_roles[0], validation_roles[0]


fit_role, holdout_role = identify_roles(crossfit)

fit = crossfit.loc[
    crossfit["role"].eq(fit_role)
].copy()

holdout = crossfit.loc[
    crossfit["role"].eq(holdout_role)
].copy()

fit_ids = set(fit["requirementID"])
holdout_ids = set(holdout["requirementID"])

fit_groups = set(fit["leakage_group"])
holdout_groups = set(holdout["leakage_group"])

check(
    "Crossfit IDs unique within partitions",
    fit["requirementID"].is_unique
    and holdout["requirementID"].is_unique
)

check(
    "Crossfit requirement separation",
    not fit_ids & holdout_ids
)

check(
    "Crossfit leakage-component separation",
    not fit_groups & holdout_groups
)

check(
    "Pilot holdout matches registered OOF slots",
    holdout_ids == set(pilot_slots["requirementID"])
    and pilot_slots["requirementID"].is_unique
)

check(
    "Outer development population preserved",
    len(fit_ids | holdout_ids) == 860
)

check(
    "Nested rows restricted to crossfit fit population",
    set(nested["requirementID"]) <= fit_ids
)

check(
    "Nested rows exclude crossfit holdout components",
    not set(nested["leakage_group"]) & holdout_groups
)


# ============================================================
# 6. EXACT NESTED PARTITION RECONCILIATION
# ============================================================

nested_fit_role, nested_validation_role = identify_roles(
    nested
)

nested["tuning_numeric"] = pd.to_numeric(
    nested["tuning_fold"],
    errors="raise"
)

nested_folds = sorted(
    nested["tuning_numeric"].unique()
)

partition_profiles = []

all_validation_ids = []

for tuning_fold in nested_folds:

    part = nested.loc[
        nested["tuning_numeric"].eq(tuning_fold)
    ]

    training = part.loc[
        part["role"].eq(nested_fit_role)
    ]

    validation = part.loc[
        part["role"].eq(nested_validation_role)
    ]

    tr_ids = set(training["requirementID"])
    va_ids = set(validation["requirementID"])

    tr_groups = set(training["leakage_group"])
    va_groups = set(validation["leakage_group"])

    check(
        f"Nested {tuning_fold}: nonempty partitions",
        bool(tr_ids) and bool(va_ids)
    )

    check(
        f"Nested {tuning_fold}: unique requirements",
        training["requirementID"].is_unique
        and validation["requirementID"].is_unique
    )

    check(
        f"Nested {tuning_fold}: complete fit population",
        tr_ids | va_ids == fit_ids
    )

    check(
        f"Nested {tuning_fold}: requirement separation",
        not tr_ids & va_ids
    )

    check(
        f"Nested {tuning_fold}: component separation",
        not tr_groups & va_groups
    )

    check(
        f"Nested {tuning_fold}: holdout exclusion",
        not (tr_ids | va_ids) & holdout_ids
    )

    all_validation_ids.extend(
        validation["requirementID"].tolist()
    )

    partition_profiles.append({
        "outer_fold": OUTER,
        "crossfit_fold": CROSSFIT,
        "tuning_fold": int(tuning_fold),
        "training_records": len(training),
        "validation_records": len(validation),
        "training_components": len(tr_groups),
        "validation_components": len(va_groups),
        "requirement_overlap": 0,
        "component_overlap": 0
    })

check(
    "Nested validation covers training population once",
    len(all_validation_ids) == len(fit_ids)
    and set(all_validation_ids) == fit_ids
)

save_csv(
    T / "03B_pilot_nested_partition_profiles.csv",
    partition_profiles
)


# ============================================================
# 7. CONSERVATIVE FIT BUDGET
# ============================================================

K = len(nested_folds)

maximum_fits = 49 * 2 * (K + 1)

check(
    "Conservative fit budget satisfied",
    maximum_fits <= budget["maximum_binary_logistic_fits"]
)

# Actual binary fit count will be determined
# from the training-only target profiles
# before any model fitting.

budget_profile = {
    "outer_fold": OUTER,
    "crossfit_fold": CROSSFIT,
    "selected_C": PILOT_C,
    "nested_folds": K,
    "distinct_weighting_conditions": 2,
    "outputs": 49,
    "maximum_planned_binary_fits": maximum_fits,
    "approved_binary_fit_ceiling": 400,
    "approved_runtime_seconds": 600,
    "actual_binary_fit_count_pending": True,
    "runtime_enforcement_pending": True,
    "maximum_parallel_training_jobs": 1,
    "gpu_training_allowed": False
}

save_json(
    V / "03B_pilot_fit_budget.json",
    budget_profile
)


# ============================================================
# 8. RECOVER REQUIRED LOADER AND MODEL SOURCE
# ============================================================

evidence = read_json(
    verified_file(
        V / "03A_classifier_source_evidence.json"
    )
)

required_sources = {
    "dshc_dataset_loader.py",
    "dshc_logistic_baseline.py",
    "dshc_training_preprocessing.py"
}

recovered = {
    item["filename"]: item
    for item in evidence
    if item["filename"] in required_sources
}

check(
    "Required training modules recovered",
    set(recovered) == required_sources
)

for filename, item in recovered.items():

    source_path = verified_file(
        ROOT / item["path"]
    )

    check(
        f"Exact module source: {filename}",
        source_path.read_text() == item["source"]
        and sha256(source_path) == item["sha256"]
    )

# Recover only the source sections needed to implement
# the weighted baseline without changing inherited code.

extracts = {}

for filename, item in recovered.items():

    tree = ast.parse(item["source"])

    sections = {}

    for node in tree.body:

        if isinstance(node, ast.ClassDef):

            if node.name == "DatasetBatch":

                sections[node.name] = ast.unparse(node)

            else:

                for method in node.body:

                    if not isinstance(method, ast.FunctionDef):
                        continue

                    if method.name in [
                        "__init__",
                        "load",
                        "fit",
                        "predict_proba",
                        "_validate_transform_batch"
                    ]:

                        sections[
                            f"{node.name}.{method.name}"
                        ] = ast.unparse(method)

        elif isinstance(node, ast.FunctionDef):

            if node.name in [
                "training_target_profile",
                "restore_full_probabilities",
                "batch_context"
            ]:

                sections[node.name] = ast.unparse(node)

    extracts[filename] = sections

save_json(
    V / "03B_required_training_source_extracts.json",
    extracts
)


# ============================================================
# 9. PILOT RECONCILIATION CONTRACT
# ============================================================

contract = {
    "research_name": "DSHC",
    "phase": 8,
    "script": "03B",

    "outer_fold": OUTER,
    "crossfit_fold": CROSSFIT,

    "selected_C": PILOT_C,

    "selected_C_source": str(
        selection_path.relative_to(ROOT)
    ),

    "selected_C_source_sha256": sha256(selection_path),

    "crossfit_stage_values": sorted(
        crossfit["stage"].unique().tolist()
    ),

    "crossfit_fit_role": fit_role,
    "crossfit_holdout_role": holdout_role,

    "crossfit_fit_records": len(fit),
    "crossfit_holdout_records": len(holdout),

    "crossfit_fit_components": len(fit_groups),
    "crossfit_holdout_components": len(holdout_groups),

    "nested_stage_values": sorted(
        nested["stage"].unique().tolist()
    ),

    "nested_fit_role": nested_fit_role,

    "nested_validation_role": nested_validation_role,

    "nested_tuning_folds": [
        int(i) for i in nested_folds
    ],

    "exact_selected_C_reconciled": True,

    "original_B02_configuration_reconciled": True,

    "nested_partition_reconciliation_completed": True,

    "leakage_component_separation_validated": True,

    "conservative_fit_budget_validated": True,

    "maximum_planned_binary_fits": maximum_fits,

    "actual_binary_fit_count_validated": False,

    "runtime_enforcement_validated": False,

    "guarded_training_interface_validated": False,

    "B02_reference_reproduced": False,

    "pilot_training_conditionally_authorized": True,

    "immediate_model_fitting_authorized": False,

    "primary_classifier": "B02",

    "primary_threshold": 0.5,

    "primary_coverage_target": 0.8,

    "new_models_trained": 0,

    "empirical_robustness_training_performed": False,

    "independent_evaluation_performed": False,

    "empirical_hypotheses_tested": False,

    "formal_hypothesis_testing_authorized": False,

    "reserved_calibration_access_authorized": False,

    "outer_test_execution_authorized": False,

    "frozen_artifacts_modified": False
}

save_json(
    C / "03B_pilot_reconciliation_contract.json",
    contract
)


# ============================================================
# 10. ARTIFACT PRESERVATION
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
    T / "03B_reconciliation_validation_checks.csv",
    CHECKS
)


# ============================================================
# 11. COMPACT FINAL REPORT
# ============================================================

report = f"""
========================================================================
03B | FINAL TRAINING RECONCILIATION SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Selected C values recovered   : {len(selected)}
Pilot outer fold             : {OUTER}
Pilot crossfit fold          : {CROSSFIT}
Pilot selected C             : {PILOT_C}
Crossfit training records    : {len(fit)}
Crossfit holdout records     : {len(holdout)}
Crossfit training components : {len(fit_groups)}
Crossfit holdout components  : {len(holdout_groups)}
Nested tuning folds          : {K}
Maximum planned binary fits  : {maximum_fits}
Approved fit ceiling         : 400
Approved runtime seconds     : 600
Requirement leakage          : NONE
Component leakage            : NONE
New models trained           : 0
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

NESTED PARTITIONS
{pd.DataFrame(partition_profiles).to_string(index=False)}

RESEARCH STATUS
Exact B02 selected C         : RECONCILED
Original B02 configuration   : RECONCILED
Nested partitions            : VALIDATED
Leakage-component separation : VALIDATED
Conservative fit budget      : VALIDATED
Actual fit count             : PENDING
Guarded training interface   : PENDING
Runtime enforcement          : PENDING
B02 reference reproduction   : PENDING
Immediate fitting            : BLOCKED
Full robustness training     : BLOCKED
Primary classifier           : B02 PRESERVED
Primary hypotheses H1/H2/H3   : UNTESTED
Reserved calibration access  : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

report_path = (
    OUT / "reports/03B_training_reconciliation_report.txt"
)

report_path.write_text(report)
SAVED.append(report_path)

manifest = {
    **contract,

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "verified_inherited_artifacts": len(VERIFIED),

    "frozen_artifacts_verified": 422,

    "frozen_release_manifest_sha256": release_hash,

    "selected_C_values_recovered": len(selected),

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
    V / "03B_exact_training_reconciliation_manifest.json",
    manifest
)

print(report)

print("ACTUAL SELECTED C VALUES")
print(selected.to_string(index=False))

print("\nLOADER STAGES AND ROLES")

print(json.dumps({
    "crossfit_stages": contract["crossfit_stage_values"],
    "crossfit_fit_role": fit_role,
    "crossfit_holdout_role": holdout_role,
    "nested_stages": contract["nested_stage_values"],
    "nested_fit_role": nested_fit_role,
    "nested_validation_role": nested_validation_role
}, indent=2))

print("\nREQUIRED TRAINING INTERFACE SOURCE")

for filename, sections in extracts.items():

    print(f"\n{filename}")

    for name, source in sections.items():

        print(f"\n{name}")
        print(source)
