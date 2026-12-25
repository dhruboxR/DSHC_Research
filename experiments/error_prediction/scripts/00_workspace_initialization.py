from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

BASE = ROOT / "experiments/baselines"
ASSOC = ROOT / "experiments/defect_error_association"
WORK = ROOT / "experiments/error_prediction"
OUT = WORK / "outputs"

V = OUT / "validated"
T = OUT / "tables"
C = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

CHECKS = []
SAVED = []
VERIFIED = {}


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


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False)
    )
    SAVED.append(path)


def save_csv(path, data):
    pd.DataFrame(data).to_csv(path, index=False)
    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 6 | DEFECT-INFORMED ERROR PREDICTION")
print("00 | WORKSPACE INITIALIZATION")
print("=" * 72)


# 1. Workspace validation

directories = [
    WORK / "scripts",
    WORK / "configs",
    WORK / "models",
    WORK / "logs"
] + [
    OUT / name for name in [
        "reports", "tables", "figures",
        "validated", "predictions", "metrics"
    ]
]

for path in directories:
    check(f"Workspace: {path.name}", path.is_dir())


# 2. Verify inherited experimental artifacts

collections = {}

for name, directory in [
    ("phase4", BASE / "outputs/validated"),
    ("phase5", ASSOC / "outputs/validated")
]:

    manifests = {}

    for path in sorted(directory.glob("*manifest.json")):

        manifest = read_json(path)

        if "exported_artifacts" not in manifest:
            continue

        script = str(manifest["script"])

        check(
            f"{name}/{script}: validation passed",
            manifest["all_validation_checks_passed"]
        )

        check(
            f"{name}/{script}: unique manifest",
            script not in manifests
        )

        manifests[script] = manifest

        for artifact in manifest["exported_artifacts"]:

            relative = artifact["path"]
            expected = artifact["sha256"]

            if sha256(ROOT / relative) != expected:
                raise RuntimeError(
                    f"Artifact checksum mismatch: {relative}"
                )

            if relative in VERIFIED:
                assert VERIFIED[relative] == expected

            VERIFIED[relative] = expected

    collections[name] = manifests

p4 = collections["phase4"]
p5 = collections["phase5"]

required_p4 = {
    f"{i:02d}" for i in range(14)
} | {"08A", "08B", "08C", "08D", "13A"}

required_p5 = {
    f"{i:02d}" for i in range(10)
}

check(
    "Phase 4 scripts complete",
    required_p4 <= set(p4)
)

check(
    "Phase 5 scripts complete",
    required_p5 <= set(p5)
)


# 3. Scientific authorization

check(
    "Phase 4 closure approved",
    p4["13A"]["phase4_scientific_closure_approved"]
)

closure = p5["09"]

check(
    "Phase 5 closure approved",
    closure["phase5_scientific_closure_approved"]
)

check(
    "Explicit researcher approval",
    closure["researcher_explicit_closure_approval"]
)

check(
    "Phase 6 development implementation authorized",
    closure["phase6_development_implementation_authorized"]
)

check(
    "Primary classifier preserved",
    closure["primary_classifier"] == "B02"
)

check(
    "Primary association model preserved",
    closure["primary_model"] == "A02"
)

check(
    "H1 remains untested",
    closure["primary_hypothesis_status"] == "UNTESTED"
)

check(
    "Reserved evaluation access blocked",
    not closure["outer_test_execution_authorized"]
    and not closure["reserved_calibration_access_authorized"]
)

check(
    "Formal hypothesis testing blocked",
    not closure["formal_hypothesis_testing_authorized"]
)


# 4. Frozen dataset verification

release_path = FREEZE / "DSHC_v1_release_manifest.json"

release = read_json(release_path)
release_hash = sha256(release_path)

check(
    "Original frozen release unchanged",
    release_hash == p4["00"]["frozen_release_manifest_sha256"]
    and release_hash == p5["00"]["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check(
    "Frozen artifact count",
    len(release["artifacts"]) == 422
)


# 5. Validate canonical feature contract

contract = read_json(
    BASE / "configs/13A_canonical_feature_contract.json"
)

feature_sets = contract["feature_columns"]

expected_dimensions = {
    "E00": 1,
    "E01": 116,
    "E02": 126,
    "E03": 155,
    "E04": 156
}

check(
    "All ten estimator specifications available",
    set(feature_sets) == {
        f"E{i:02d}" for i in range(10)
    }
)

for estimator, dimension in expected_dimensions.items():

    columns = feature_sets[estimator]

    check(
        f"{estimator}: feature dimension",
        len(columns) == dimension
        and len(columns) == len(set(columns))
    )

check(
    "Primary E03/E04 comparison preserved",
    contract["primary_comparison"] == ["E03", "E04"]
)

check(
    "E04 contains identical shared features",
    feature_sets["E04"][:-1] == feature_sets["E03"]
)

check(
    "Only predicted non-conformance added",
    feature_sets["E04"][-1]
    == "predicted_non_conformance_probability"
)

check(
    "Primary error target preserved",
    contract["primary_error_target"]
    == "child_exact_set_error"
)

check(
    "Oracle estimator remains separate",
    "E07" in contract["oracle_only_estimators"]
)


# 6. Verify development feature matrices

META = [
    "outer_fold",
    "crossfit_fold",
    "requirementID",
    "projectID",
    "leakage_group"
]

TARGET = "child_exact_set_error"

profiles = []

dtype = {
    "requirementID": str,
    "projectID": str,
    "leakage_group": str
}

for fold, expected in {1: 860, 2: 934, 3: 779}.items():

    targets = pd.read_csv(
        BASE / "outputs/metrics/error_targets" /
        f"fold_{fold}/12_development_error_targets.csv",
        dtype=dtype,
        keep_default_na=False
    ).sort_values(META[:3]).reset_index(drop=True)

    check(
        f"Fold {fold}: valid supervision",
        len(targets) == expected
        and targets["requirementID"].is_unique
        and targets["outer_fold"].eq(fold).all()
        and targets[TARGET].isin([0, 1]).all()
        and targets[TARGET].nunique() == 2
    )

    matrices = {}

    for estimator, dimensions in expected_dimensions.items():

        path = (
            BASE / "outputs/canonical_features" /
            f"fold_{fold}/13A_{estimator}_features.csv"
        )

        frame = pd.read_csv(
            path,
            dtype=dtype,
            keep_default_na=False
        ).sort_values(META[:3]).reset_index(drop=True)

        prefix = f"Fold {fold}/{estimator}"

        check(
            f"{prefix}: exact feature schema",
            frame.columns.tolist()
            == META + feature_sets[estimator]
        )

        check(
            f"{prefix}: metadata aligned",
            frame[META].equals(targets[META])
        )

        values = frame[
            feature_sets[estimator]
        ].to_numpy(dtype=float)

        check(
            f"{prefix}: finite feature matrix",
            np.isfinite(values).all()
            and values.shape == (expected, dimensions)
        )

        variable = int(
            (np.ptp(values, axis=0) > 0).sum()
        )

        profiles.append({
            "outer_fold": fold,
            "estimator": estimator,
            "records": expected,
            "features": dimensions,
            "variable_features": variable,
            "constant_features": dimensions - variable,
            "error_records": int(targets[TARGET].sum()),
            "correct_records": int(
                targets[TARGET].eq(0).sum()
            )
        })

        matrices[estimator] = frame

    check(
        f"Fold {fold}: E03/E04 exact shared values",
        np.array_equal(
            matrices["E03"][
                feature_sets["E03"]
            ].to_numpy(dtype=float),
            matrices["E04"][
                feature_sets["E03"]
            ].to_numpy(dtype=float)
        )
    )

    check(
        f"Fold {fold}: defect probability range",
        matrices["E04"][
            "predicted_non_conformance_probability"
        ].between(0, 1).all()
    )


profile = pd.DataFrame(profiles)

check(
    "Fifteen canonical matrices verified",
    len(profile) == 15
)

primary = profile.loc[
    profile["estimator"].eq("E03")
]

check(
    "Development slot reconciliation",
    primary["records"].sum() == 2573
)

check(
    "Classification error reconciliation",
    primary["error_records"].sum() == 2191
    and primary["correct_records"].sum() == 382
)

save_csv(
    T / "00_error_prediction_input_profiles.csv",
    profile
)


# 7. Register Phase 6 authorization

authorization = {
    "research_name": "DSHC",
    "phase": 6,
    "research_question": "RQ2",
    "primary_classifier": "B02",
    "primary_defect_predictor": "D02",
    "primary_defect": "non_conformance",
    "primary_error_target": TARGET,
    "primary_comparison": ["E03", "E04"],
    "primary_metric": "average_precision",
    "secondary_metrics": ["auroc", "brier_score"],
    "primary_practical_ap_improvement": 0.03,

    "development_implementation_allowed": True,
    "development_error_estimator_fitting_allowed": True,

    "estimator_configuration_source":
        "Phase 4 approved canonical feature contract",

    "gold_defects_allowed_as_operational_inputs": False,
    "oracle_estimator": "E07",
    "oracle_results_operationally_eligible": False,

    "in_sample_performance_claims_allowed": False,
    "naive_meta_cross_validation_allowed": False,
    "repeated_slots_as_independent_records_allowed": False,

    "formal_hypothesis_testing_allowed": False,
    "reserved_calibration_access_allowed": False,
    "outer_test_access_allowed": False,
    "full_transformer_budget_allowed": False,
    "frozen_artifact_modification_allowed": False,

    "final_inference_integration_pending": True
}

save_json(
    C / "00_phase6_authorization.json",
    authorization
)


# 8. Preserve inherited artifacts

for relative, expected in VERIFIED.items():
    assert sha256(ROOT / relative) == expected

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check(
    "Frozen release manifest preserved",
    sha256(release_path) == release_hash
)

check("Inherited artifacts preserved", True)

save_csv(
    T / "00_workspace_validation_checks.csv",
    CHECKS
)


# 9. Compact report

report = f"""
========================================================================
00 | FINAL PHASE 6 WORKSPACE SUMMARY
========================================================================
Phase 4 scripts verified      : 19
Phase 5 scripts verified      : 10
Inherited artifacts verified  : {len(VERIFIED)}
Frozen artifacts verified     : 422
Canonical feature matrices    : {len(profile)}
Development OOF slots         : 2573
Classification error slots    : 2191
Correct classification slots  : 382
Validation checks             : {len(CHECKS)}
Failed validation checks      : 0

RESEARCH STATUS
Phase 5 scientific closure    : APPROVED
Phase 6 workspace             : INITIALIZED
Primary classifier            : B02
Primary defect predictor      : D02
Primary comparison            : E03 VS E04
Error estimator training      : NOT STARTED
Formal hypothesis testing     : BLOCKED
Reserved calibration access   : BLOCKED
Outer test access              : BLOCKED
Frozen artifacts modified     : NO
"""

report_path = OUT / "reports/00_workspace_initialization_report.txt"
report_path.write_text(report)
SAVED.append(report_path)


# 10. Final manifest

manifest = {
    "research_name": "DSHC",
    "phase": 6,
    "script": "00",
    "created_at": datetime.now(timezone.utc).isoformat(),

    "phase4_scripts_verified": 19,
    "phase5_scripts_verified": 10,
    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,
    "frozen_release_manifest_sha256": release_hash,
    "frozen_inventory_sha256": release["inventory_sha256"],

    "canonical_feature_matrices": len(profile),
    "development_oof_slots": 2573,
    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,

    "phase6_workspace_initialized": True,
    "error_estimator_training_performed": False,
    "empirical_hypotheses_tested": False,
    "outer_test_execution_authorized": False,
    "reserved_calibration_access_authorized": False,
    "frozen_artifacts_modified": False,

    "exported_artifacts": [
        {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]
}

save_json(
    V / "00_phase6_workspace_manifest.json",
    manifest
)

print(report)
