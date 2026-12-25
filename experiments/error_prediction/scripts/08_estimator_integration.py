from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd
import joblib

from dshc_error_estimator import ErrorEstimator


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

BASE = ROOT / "experiments/baselines"
ASSOC = ROOT / "experiments/defect_error_association"
WORK = ROOT / "experiments/error_prediction"

OUT = WORK / "outputs"
V = OUT / "validated"
T = OUT / "tables"
C = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

META = [
    "outer_fold", "crossfit_fold", "requirementID",
    "projectID", "leakage_group"
]

TARGET = "child_exact_set_error"
SCORE = "estimated_error_probability"

FOLDS = {1: 860, 2: 934, 3: 779}

ESTIMATORS = {
    "E00": ("03", "01", 1),
    "E01": ("03", "01", 116),
    "E02": ("03", "01", 126),
    "E03": ("04", "01", 155),
    "E04": ("04", "01", 156),
    "E05": ("05", "05", 157),
    "E06": ("05", "05", 158),
    "E07": ("06", "06", 156),
    "E08": ("06", "06", 29),
    "E09": ("06", "06", 1)
}

CHECKS, SAVED, VERIFIED = [], [], {}


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    return pd.read_csv(
        path,
        dtype={
            "requirementID": str,
            "projectID": str,
            "leakage_group": str
        },
        keep_default_na=False
    )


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
        json.dumps(data, indent=2, allow_nan=False)
    )

    SAVED.append(path)


def verify_source(path):
    relative = str(path.relative_to(ROOT))

    check(
        f"Verified source: {relative}",
        relative in VERIFIED
        and sha256(path) == VERIFIED[relative]
    )


def expect_failure(name, exception, function):
    rejected = False

    try:
        function()
    except exception:
        rejected = True

    check(name, rejected)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 6 | DEFECT-INFORMED ERROR PREDICTION")
print("08 | ESTIMATOR INTEGRATION")
print("=" * 72)


# 1. Inherited artifact verification

phase6_manifests = {}

for directory in [
    BASE / "outputs/validated",
    ASSOC / "outputs/validated",
    V
]:

    for path in sorted(directory.glob("*manifest.json")):

        if directory == V and path.name.startswith("08_"):
            continue

        manifest = read_json(path)

        if "exported_artifacts" not in manifest:
            continue

        check(
            path.name,
            manifest["all_validation_checks_passed"]
        )

        if directory == V:

            script = str(manifest["script"])

            check(
                f"Unique Phase 6 manifest: {script}",
                script not in phase6_manifests
            )

            phase6_manifests[script] = manifest

        for artifact in manifest["exported_artifacts"]:

            relative = artifact["path"]
            expected = artifact["sha256"]

            check(
                f"Checksum: {relative}",
                sha256(ROOT / relative) == expected
            )

            if relative in VERIFIED:
                assert VERIFIED[relative] == expected

            VERIFIED[relative] = expected

check(
    "All eight preceding Phase 6 scripts verified",
    {f"{i:02d}" for i in range(8)}
    <= set(phase6_manifests)
)

release_path = FREEZE / "DSHC_v1_release_manifest.json"

release = read_json(release_path)
release_hash = sha256(release_path)

check(
    "Original frozen release unchanged",
    release_hash == phase6_manifests["00"][
        "frozen_release_manifest_sha256"
    ]
)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check("Frozen artifact count", len(release["artifacts"]) == 422)


# 2. Authorization and feature contracts

auth = read_json(C / "00_phase6_authorization.json")

check(
    "Development implementation authorized",
    auth["development_implementation_allowed"]
)

check(
    "Reserved partitions and hypothesis testing blocked",
    not auth["outer_test_access_allowed"]
    and not auth["reserved_calibration_access_allowed"]
    and not auth["formal_hypothesis_testing_allowed"]
)

check(
    "Invalid evaluation practices prohibited",
    not auth["in_sample_performance_claims_allowed"]
    and not auth["naive_meta_cross_validation_allowed"]
    and not auth["gold_defects_allowed_as_operational_inputs"]
)

contract = read_json(
    BASE / "configs/13A_canonical_feature_contract.json"
)

FEATURES = contract["feature_columns"]

check(
    "Primary comparison preserved",
    FEATURES["E04"] == FEATURES["E03"] + [
        "predicted_non_conformance_probability"
    ]
    and contract["primary_comparison"] == ["E03", "E04"]
    and contract["primary_error_target"] == TARGET
)

check(
    "Oracle configuration preserved",
    contract["oracle_only_estimators"] == ["E07"]
    and FEATURES["E07"] == FEATURES["E03"] + [
        "gold_non_conformance"
    ]
)

CONFIG = {
    "C": 1.0,
    "l1_ratio": 0.0,
    "solver": "lbfgs",
    "max_iter": 2000,
    "random_state": 42,
    "class_weight": None
}


# 3. Load historical diagnostic scores

historical_frames = []

for script in ["03", "04", "05", "06"]:

    path = (
        OUT / "predictions"
        / f"{script}_in_sample_fit_diagnostic_scores.csv"
    )

    verify_source(path)

    frame = read_csv(path)

    check(
        f"Script {script}: oracle excluded",
        not frame["estimator"].eq("E07").any()
    )

    historical_frames.append(frame)

oracle_path = (
    OUT / "predictions/oracle_only"
    / "06_E07_diagnostic_scores.csv"
)

verify_source(oracle_path)

oracle_scores = read_csv(oracle_path)

check(
    "Oracle scores isolated",
    oracle_scores["estimator"].eq("E07").all()
    and oracle_scores["oracle_only"].eq(True).all()
)

historical_frames.append(oracle_scores)

historical = pd.concat(
    historical_frames,
    ignore_index=True
)

check(
    "Historical diagnostic scores complete",
    len(historical) == 25730
    and historical["score_role"].eq(
        "IN_SAMPLE_FIT_DIAGNOSTIC"
    ).all()
    and historical["evaluation_eligible"].eq(False).all()
)

check(
    "Historical score identifiers unique",
    not historical.duplicated([
        "outer_fold", "requirementID", "estimator"
    ]).any()
)


# 4. Independently reproduce all saved estimators

registry = []
reproduction = []

for fold, expected in FOLDS.items():

    directory = V / f"fold_{fold}"

    supervision_path = directory / "01_error_supervision.csv"
    verify_source(supervision_path)

    supervision = read_csv(supervision_path)

    check(
        f"Fold {fold}: supervision validity",
        supervision.columns.tolist() == META + [TARGET]
        and len(supervision) == expected
        and supervision["requirementID"].is_unique
        and supervision["outer_fold"].eq(fold).all()
        and supervision[TARGET].isin([0, 1]).all()
        and supervision[TARGET].nunique() == 2
    )

    y = supervision[TARGET].to_numpy(dtype=int)

    for estimator_id, specification in ESTIMATORS.items():

        model_script, feature_script, dimensions = specification

        oracle = estimator_id == "E07"
        columns = FEATURES[estimator_id]
        prefix = f"Fold {fold}/{estimator_id}"

        feature_directory = (
            V / "oracle_only" / f"fold_{fold}"
            if oracle else directory
        )

        model_directory = (
            WORK / "models/oracle_only/E07"
            if oracle
            else WORK / "models" / estimator_id
        )

        feature_path = (
            feature_directory
            / f"{feature_script}_{estimator_id}_training_features.csv"
        )

        model_path = (
            model_directory
            / f"{model_script}_{estimator_id}_outer_{fold:02d}.joblib"
        )

        verify_source(feature_path)
        verify_source(model_path)

        features = read_csv(feature_path)

        check(
            f"{prefix}: exact feature schema",
            features.columns.tolist() == META + columns
            and len(columns) == dimensions
        )

        check(
            f"{prefix}: metadata alignment",
            features[META].equals(supervision[META])
        )

        x = features[columns].copy()

        check(
            f"{prefix}: finite feature matrix",
            x.shape == (expected, dimensions)
            and np.isfinite(
                x.to_numpy(dtype=float)
            ).all()
        )

        check(
            f"{prefix}: gold feature isolation",
            (
                "gold_non_conformance" in columns
                and x["gold_non_conformance"].isin([0, 1]).all()
            )
            if oracle else
            not any(name.startswith("gold_") for name in columns)
        )

        # Load only checksum-verified local models.

        estimator = joblib.load(model_path)

        check(
            f"{prefix}: serialized estimator identity",
            isinstance(estimator, ErrorEstimator)
            and estimator.estimator_id == estimator_id
            and estimator.outer_fold == fold
            and estimator.feature_columns == columns
            and estimator.oracle_only == oracle
            and estimator.fitted
            and estimator.fit_status == "FITTED"
        )

        params = estimator.model.get_params()

        for key, value in CONFIG.items():
            check(
                f"{prefix}: parameter {key}",
                params[key] == value
            )

        check(
            f"{prefix}: binary class ordering",
            np.array_equal(
                estimator.model.classes_, [0, 1]
            )
        )

        check(
            f"{prefix}: training population profile",
            estimator.profile["records"] == expected
            and estimator.profile["error_records"] == int(y.sum())
            and estimator.profile["correct_records"]
            == int((y == 0).sum())
        )

        check(
            f"{prefix}: scaler statistics reproduced",
            np.allclose(
                estimator.scaler.mean_,
                x.mean().to_numpy()
            )
            and np.allclose(
                estimator.scaler.var_,
                x.var(ddof=0).to_numpy()
            )
            and np.all(
                estimator.scaler.n_samples_seen_ == expected
            )
        )

        constant = np.ptp(
            x.to_numpy(dtype=float),
            axis=0
        ) == 0

        check(
            f"{prefix}: constant features preserved",
            estimator.model.coef_.shape == (1, dimensions)
            and np.allclose(
                estimator.model.coef_[0, constant],
                0,
                atol=1e-10
            )
        )

        probability = estimator.predict_proba(
            x,
            role="development_fit_diagnostic",
            outer_fold=fold
        )

        previous = historical.loc[
            historical["outer_fold"].eq(fold)
            & historical["estimator"].eq(estimator_id)
        ].copy()

        check(
            f"{prefix}: historical score population",
            len(previous) == expected
            and previous["requirementID"].is_unique
            and set(previous["requirementID"])
            == set(supervision["requirementID"])
        )

        previous = (
            previous.set_index("requirementID")
            .loc[supervision["requirementID"]]
            .reset_index()
        )

        check(
            f"{prefix}: historical score alignment",
            previous[META].equals(supervision[META])
        )

        historical_probability = previous[SCORE].to_numpy(
            dtype=float
        )

        difference = np.abs(
            probability - historical_probability
        )

        check(
            f"{prefix}: probability reproduction",
            np.allclose(
                probability,
                historical_probability,
                atol=1e-10,
                rtol=0
            )
        )

        # Validate that reserved prediction roles remain blocked.

        for role in ["outer_test", "calibration"]:

            expect_failure(
                f"{prefix}: blocked prediction role {role}",
                PermissionError,
                lambda: estimator.predict_proba(
                    x, role=role, outer_fold=fold
                )
            )

        expect_failure(
            f"{prefix}: cross-fold prediction blocked",
            PermissionError,
            lambda: estimator.predict_proba(
                x,
                role="development_fit_diagnostic",
                outer_fold=fold + 1
            )
        )

        expect_failure(
            f"{prefix}: refitting blocked",
            RuntimeError,
            lambda: estimator.fit(
                x, y,
                role="development_oof",
                outer_fold=fold
            )
        )

        reproduction.append({
            "outer_fold": fold,
            "estimator": estimator_id,
            "records": expected,
            "features": dimensions,
            "maximum_probability_difference":
                float(difference.max()),
            "mean_probability_difference":
                float(difference.mean()),
            "reproduction_passed": True,
            "oracle_only": oracle
        })

        registry.append({
            "outer_fold": fold,
            "estimator": estimator_id,
            "records": expected,
            "features": dimensions,

            "model_path": str(model_path.relative_to(ROOT)),
            "model_sha256": sha256(model_path),

            "feature_path": str(feature_path.relative_to(ROOT)),
            "feature_sha256": sha256(feature_path),

            "supervision_sha256": sha256(supervision_path),

            "oracle_only": oracle,
            "operational_configuration_eligible": not oracle,

            "training_scope": "OUTER_DEVELOPMENT_OOF",
            "current_score_role": "IN_SAMPLE_FIT_DIAGNOSTIC",

            "independent_evaluation_completed": False,
            "diagnostic_scores_policy_selection_eligible": False,

            "reserved_prediction_authorized": False,
            "refitting_authorized": False
        })


# 5. Registry reconciliation

registry = pd.DataFrame(registry)
reproduction = pd.DataFrame(reproduction)

operational = registry.loc[
    ~registry["oracle_only"]
].copy()

oracle = registry.loc[
    registry["oracle_only"]
].copy()

check(
    "Thirty registered models",
    len(registry) == 30
    and not registry.duplicated([
        "outer_fold", "estimator"
    ]).any()
)

check(
    "Twenty-seven operational models",
    len(operational) == 27
    and not operational["estimator"].eq("E07").any()
)

check(
    "Three isolated oracle models",
    len(oracle) == 3
    and oracle["estimator"].eq("E07").all()
    and not oracle["operational_configuration_eligible"].any()
)

check(
    "All 25730 scores independently reproduced",
    reproduction["records"].sum() == 25730
    and reproduction["reproduction_passed"].all()
)

check(
    "All diagnostic scores prohibited for policy selection",
    not registry[
        "diagnostic_scores_policy_selection_eligible"
    ].any()
)

check(
    "All reserved predictions blocked",
    not registry["reserved_prediction_authorized"].any()
)

save_csv(
    T / "08_integrated_estimator_registry.csv",
    registry
)

save_csv(
    T / "08_operational_estimator_registry.csv",
    operational
)

save_csv(
    T / "08_oracle_estimator_registry.csv",
    oracle
)

save_csv(
    T / "08_model_probability_reproduction.csv",
    reproduction
)


# 6. Outstanding methodological requirements

requirements = [
    {
        "id": "IR01",
        "requirement":
            "Authorized final-refit base prediction interface",
        "status": "PENDING",
        "required_before": "Reserved partition prediction"
    },
    {
        "id": "IR02",
        "requirement":
            "Authorized held-out error estimator prediction interface",
        "status": "PENDING",
        "required_before": "Independent error prediction evaluation"
    },
    {
        "id": "IR03",
        "requirement":
            "Reconcile OOF versus final-refit feature distributions",
        "status": "PENDING",
        "required_before": "Final reliability assessment"
    },
    {
        "id": "IR04",
        "requirement":
            "Independent probability calibration assessment",
        "status": "PENDING",
        "required_before": "Calibration conclusions"
    },
    {
        "id": "IR05",
        "requirement":
            "Paired cluster-aware AP, AUROC and Brier comparisons",
        "status": "PENDING",
        "required_before": "RQ2 hypothesis evaluation"
    },
    {
        "id": "IR06",
        "requirement":
            "Frozen inference utility reconciliation",
        "status": "PENDING",
        "required_before": "Formal statistical inference"
    },
    {
        "id": "IR07",
        "requirement":
            "Full adjusted bootstrap benchmark",
        "status": "PENDING",
        "required_before": "Final RQ1 evaluation"
    },
    {
        "id": "IR08",
        "requirement":
            "Independent action-risk model implementation",
        "status": "PENDING",
        "required_before": "RQ3 selective prediction evaluation"
    }
]

save_csv(
    T / "08_remaining_methodological_requirements.csv",
    requirements
)


# 7. Integration contract

save_json(
    C / "08_estimator_integration_contract.json",
    {
        "research_name": "DSHC",
        "primary_comparison": ["E03", "E04"],
        "primary_target": TARGET,
        "primary_metric": "average_precision",
        "practical_ap_improvement": 0.03,

        "registered_models": 30,
        "operational_models": 27,
        "oracle_models": 3,

        "feature_columns": FEATURES,

        "model_configuration": CONFIG,
        "feature_scaling": "StandardScaler",

        "oracle_estimator": "E07",
        "oracle_operationally_eligible": False,

        "all_saved_models_reproduced": True,
        "all_saved_scores_reproduced": True,

        "training_scores_evaluation_eligible": False,
        "training_scores_policy_selection_eligible": False,

        "independent_action_risk_models_required": True,
        "heldout_prediction_interface_pending": True,
        "oof_refit_distribution_assessment_pending": True,
        "final_inference_integration_pending": True,

        "independent_evaluation_performed": False,
        "formal_hypothesis_testing_performed": False,
        "outer_test_access": False,
        "reserved_calibration_access": False
    }
)


# 8. Artifact preservation

for relative, expected in VERIFIED.items():

    assert sha256(ROOT / relative) == expected

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check(
    "Frozen release preserved",
    sha256(release_path) == release_hash
)

check("Inherited artifacts preserved", True)

save_csv(
    T / "08_estimator_integration_validation_checks.csv",
    CHECKS
)


# 9. Compact report and manifest

report = f"""
========================================================================
08 | FINAL ESTIMATOR INTEGRATION SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Registered models            : {len(registry)}
Operational models           : {len(operational)}
Oracle models                : {len(oracle)}
Reproduced models            : {len(reproduction)}
Reproduced diagnostic scores : {reproduction["records"].sum()}
Maximum probability difference: {reproduction["maximum_probability_difference"].max():.3e}
Methodological requirements  : {len(requirements)}
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

RESEARCH STATUS
Estimator integration        : COMPLETED
Model reproduction           : VALIDATED
Oracle isolation             : VALIDATED
Reserved prediction guards   : VALIDATED
Primary E03/E04 comparison   : PRESERVED
Additional model training    : NONE
Independent evaluation       : NOT PERFORMED
Primary hypothesis H2        : UNTESTED
Formal hypothesis testing    : BLOCKED
Reserved calibration access  : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

report_path = OUT / "reports/08_estimator_integration_report.txt"
report_path.write_text(report)
SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 6,
    "script": "08",
    "created_at": datetime.now(timezone.utc).isoformat(),

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,

    "registered_models": len(registry),
    "operational_models": len(operational),
    "oracle_models": len(oracle),

    "reproduced_models": len(reproduction),
    "reproduced_diagnostic_scores": int(
        reproduction["records"].sum()
    ),

    "maximum_probability_difference": float(
        reproduction["maximum_probability_difference"].max()
    ),

    "remaining_methodological_requirements": len(requirements),

    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,

    "estimator_integration_completed": True,
    "model_reproduction_validated": True,
    "oracle_isolation_validated": True,
    "reserved_prediction_guards_validated": True,

    "primary_comparison_changed": False,
    "additional_model_training_performed": False,
    "independent_evaluation_performed": False,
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
    V / "08_estimator_integration_manifest.json",
    manifest
)

print(report)
