from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter
import hashlib
import json

import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dshc_error_estimator import ErrorEstimator


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

BASE = ROOT / "experiments/baselines"
ASSOC = ROOT / "experiments/defect_error_association"
WORK = ROOT / "experiments/error_prediction"

OUT = WORK / "outputs"
V = OUT / "validated"
T = OUT / "tables"
F = OUT / "figures"
C = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

META = [
    "outer_fold",
    "crossfit_fold",
    "requirementID",
    "projectID",
    "leakage_group"
]

TARGET = "child_exact_set_error"

ESTIMATORS = {
    "E00": 1,
    "E01": 116,
    "E02": 126
}

CHECKS = []
SAVED = []
VERIFIED = {}

START = perf_counter()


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


def save_figure(filename):
    path = F / filename

    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 6 | DEFECT-INFORMED ERROR PREDICTION")
print("03 | TRADITIONAL UNCERTAINTY ERROR ESTIMATORS")
print("=" * 72)


# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

for directory in [
    BASE / "outputs/validated",
    ASSOC / "outputs/validated",
    V
]:

    for path in sorted(directory.glob("*manifest.json")):

        if directory == V and path.name.startswith("03_"):
            continue

        manifest = read_json(path)

        if "exported_artifacts" not in manifest:
            continue

        check(
            path.name,
            manifest["all_validation_checks_passed"]
        )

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


release_path = FREEZE / "DSHC_v1_release_manifest.json"
release = read_json(release_path)
release_hash = sha256(release_path)

initial = read_json(
    V / "00_phase6_workspace_manifest.json"
)

check(
    "Frozen release unchanged",
    release_hash == initial["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check("Frozen artifact count", len(release["artifacts"]) == 422)


# ============================================================
# 2. AUTHORIZATION AND MODEL CONFIGURATION
# ============================================================

auth = read_json(C / "00_phase6_authorization.json")

check(
    "Development estimator fitting authorized",
    auth["development_implementation_allowed"]
    and auth["development_error_estimator_fitting_allowed"]
)

check(
    "Reserved evaluation and formal testing blocked",
    not auth["outer_test_access_allowed"]
    and not auth["reserved_calibration_access_allowed"]
    and not auth["formal_hypothesis_testing_allowed"]
)

check(
    "In-sample evaluation prohibited",
    not auth["in_sample_performance_claims_allowed"]
)

check(
    "Gold operational inputs prohibited",
    not auth["gold_defects_allowed_as_operational_inputs"]
)

previous = read_json(
    V / "02_error_estimator_implementation_manifest.json"
)

check(
    "Synthetic estimator validation completed",
    previous["synthetic_validation_completed"]
    and previous["serialization_validated"]
    and previous["reproducibility_validated"]
)

contract = read_json(
    BASE / "configs/13A_canonical_feature_contract.json"
)

FEATURES = contract["feature_columns"]

model_contract = read_json(
    C / "02_error_estimator_model_contract.json"
)

expected_configuration = {
    "regularization": "L2",
    "C": 1.0,
    "solver": "lbfgs",
    "max_iter": 2000,
    "random_state": 42,
    "class_weight": None,
    "feature_scaling": "StandardScaler",
    "hyperparameter_tuning": False
}

for key, expected in expected_configuration.items():

    check(
        f"Estimator configuration: {key}",
        model_contract[key] == expected
    )

check(
    "Primary error target unchanged",
    contract["primary_error_target"] == TARGET
)

for estimator, dimensions in ESTIMATORS.items():

    check(
        f"{estimator}: registered dimensions",
        len(FEATURES[estimator]) == dimensions
    )


# ============================================================
# 3. DEVELOPMENT ESTIMATOR FITTING
# ============================================================

profiles = []
coefficients = []
scaling_profiles = []
scores = []

for fold, expected in {1: 860, 2: 934, 3: 779}.items():

    supervision_path = (
        V / f"fold_{fold}/01_error_supervision.csv"
    )

    check(
        f"Fold {fold}: supervision provenance",
        str(supervision_path.relative_to(ROOT)) in VERIFIED
    )

    supervision = read_csv(supervision_path)

    check(
        f"Fold {fold}: supervision schema",
        supervision.columns.tolist() == META + [TARGET]
    )

    check(
        f"Fold {fold}: valid supervision",
        len(supervision) == expected
        and supervision["requirementID"].is_unique
        and supervision["outer_fold"].eq(fold).all()
        and supervision[TARGET].isin([0, 1]).all()
        and supervision[TARGET].nunique() == 2
    )

    y = supervision[TARGET].to_numpy(dtype=int)

    for estimator_id, dimensions in ESTIMATORS.items():

        prefix = f"Fold {fold}/{estimator_id}"
        columns = FEATURES[estimator_id]

        feature_path = (
            V / f"fold_{fold}" /
            f"01_{estimator_id}_training_features.csv"
        )

        check(
            f"{prefix}: feature provenance",
            str(feature_path.relative_to(ROOT)) in VERIFIED
        )

        frame = read_csv(feature_path)

        check(
            f"{prefix}: exact feature schema",
            frame.columns.tolist() == META + columns
        )

        check(
            f"{prefix}: supervision alignment",
            frame[META].equals(supervision[META])
        )

        x = frame[columns].copy()

        check(
            f"{prefix}: finite feature matrix",
            x.shape == (expected, dimensions)
            and np.isfinite(
                x.to_numpy(dtype=float)
            ).all()
        )

        estimator = ErrorEstimator(
            estimator_id=estimator_id,
            feature_columns=columns,
            outer_fold=fold
        )

        fit_start = perf_counter()

        estimator.fit(
            features=x,
            outcome=y,
            role="development_oof",
            outer_fold=fold
        )

        fit_seconds = perf_counter() - fit_start

        check(
            f"{prefix}: model fitted",
            estimator.fitted
            and estimator.fit_status == "FITTED"
        )

        params = estimator.model.get_params()

        for key in [
            "C", "solver", "max_iter",
            "random_state", "class_weight"
        ]:

            check(
                f"{prefix}: fitted parameter {key}",
                params[key] == expected_configuration[key]
            )

        check(
            f"{prefix}: L2 regularization",
            params["l1_ratio"] == 0.0
        )

        check(
            f"{prefix}: binary class ordering",
            np.array_equal(
                estimator.model.classes_,
                [0, 1]
            )
        )

        check(
            f"{prefix}: training scaling mean",
            np.allclose(
                estimator.scaler.mean_,
                x.mean().to_numpy()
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

        # These probabilities are training diagnostics only.

        check(
            f"{prefix}: probability validity",
            probability.shape == (expected,)
            and np.isfinite(probability).all()
            and ((probability >= 0)
                 & (probability <= 1)).all()
        )

        directory = WORK / "models" / estimator_id
        directory.mkdir(parents=True, exist_ok=True)

        model_path = (
            directory /
            f"03_{estimator_id}_outer_{fold:02d}.joblib"
        )

        joblib.dump(estimator, model_path)
        SAVED.append(model_path)

        restored = joblib.load(model_path)

        reproduced = restored.predict_proba(
            x,
            role="development_fit_diagnostic",
            outer_fold=fold
        )

        check(
            f"{prefix}: serialization reproducibility",
            np.array_equal(probability, reproduced)
        )

        check(
            f"{prefix}: restored model identity",
            restored.estimator_id == estimator_id
            and restored.outer_fold == fold
            and restored.feature_columns == columns
            and not restored.oracle_only
        )

        profiles.append({
            "outer_fold": fold,
            "estimator": estimator_id,
            **estimator.profile,
            "fit_seconds": fit_seconds,
            "fit_status": estimator.fit_status,
            "evaluation_performed": False,
            "model_path": str(model_path.relative_to(ROOT))
        })

        for index, name in enumerate(columns):

            coefficients.append({
                "outer_fold": fold,
                "estimator": estimator_id,
                "feature": name,
                "standardized_coefficient": float(
                    estimator.model.coef_[0, index]
                ),
                "constant_feature": bool(constant[index])
            })

            scaling_profiles.append({
                "outer_fold": fold,
                "estimator": estimator_id,
                "feature": name,
                "training_mean": float(
                    estimator.scaler.mean_[index]
                ),
                "training_scale": float(
                    estimator.scaler.scale_[index]
                ),
                "constant_feature": bool(constant[index])
            })

        diagnostic = frame[META].copy()

        diagnostic["estimator"] = estimator_id
        diagnostic["estimated_error_probability"] = probability
        diagnostic["score_role"] = "IN_SAMPLE_FIT_DIAGNOSTIC"
        diagnostic["evaluation_eligible"] = False

        scores.append(diagnostic)


# ============================================================
# 4. OUTPUT RECONCILIATION
# ============================================================

profiles = pd.DataFrame(profiles)
coefficients = pd.DataFrame(coefficients)
scaling_profiles = pd.DataFrame(scaling_profiles)
scores = pd.concat(scores, ignore_index=True)

check("Nine estimators trained", len(profiles) == 9)

check(
    "All estimators fitted",
    profiles["fit_status"].eq("FITTED").all()
)

check(
    "Expected coefficient count",
    len(coefficients) == 3 * (1 + 116 + 126)
)

check(
    "Expected fitted diagnostic scores",
    len(scores) == 2573 * 3
)

check(
    "Diagnostic score keys unique",
    not scores.duplicated(
        ["outer_fold", "requirementID", "estimator"]
    ).any()
)

check(
    "Training scores not evaluation eligible",
    not scores["evaluation_eligible"].any()
)

check(
    "Gold outcomes absent from diagnostic score export",
    TARGET not in scores.columns
)

save_csv(
    T / "03_traditional_estimator_training_profiles.csv",
    profiles
)

save_csv(
    T / "03_traditional_estimator_coefficients.csv",
    coefficients
)

save_csv(
    T / "03_traditional_estimator_scaling_profiles.csv",
    scaling_profiles
)

save_csv(
    OUT / "predictions/03_in_sample_fit_diagnostic_scores.csv",
    scores
)

score_profiles = (
    scores.groupby(["outer_fold", "estimator"])
    ["estimated_error_probability"]
    .agg(["count", "min", "max", "mean", "std"])
    .reset_index()
)

save_csv(
    T / "03_fitted_score_distribution_profiles.csv",
    score_profiles
)


# ============================================================
# 5. TRAINING DIAGNOSTIC FIGURES
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

# Figure 1: Score distributions.
# No evaluation outcomes are used.

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

for ax, fold in zip(axes, [1, 2, 3]):

    for estimator_id in ESTIMATORS:

        part = scores.loc[
            scores["outer_fold"].eq(fold)
            & scores["estimator"].eq(estimator_id)
        ]

        ax.hist(
            part["estimated_error_probability"],
            bins=np.linspace(0, 1, 21),
            density=True,
            histtype="step",
            linewidth=1.5,
            label=estimator_id
        )

    ax.set_title(f"Fold {fold}")
    ax.set_xlabel("Fitted error probability")
    ax.set_ylabel("Density")
    ax.legend()

fig.suptitle(
    "In-sample Score Distributions (Training Diagnostics Only)"
)

save_figure("03_traditional_fitted_score_distributions.png")

# Figure 2: Training duration.

plt.figure(figsize=(8, 5))

positions = np.arange(3)

for index, estimator_id in enumerate(ESTIMATORS):

    part = profiles.loc[
        profiles["estimator"].eq(estimator_id)
    ].sort_values("outer_fold")

    plt.bar(
        positions + (index - 1) * 0.25,
        part["fit_seconds"],
        width=0.25,
        label=estimator_id
    )

plt.xticks(positions, ["Fold 1", "Fold 2", "Fold 3"])
plt.ylabel("Training time (seconds)")
plt.title("Traditional Error Estimator Training Cost")
plt.legend()

save_figure("03_traditional_estimator_training_cost.png")


# ============================================================
# 6. TRAINING CONTRACT
# ============================================================

save_json(
    C / "03_traditional_estimator_training_contract.json",
    {
        "estimators": list(ESTIMATORS),
        "configuration": expected_configuration,
        "feature_columns": {
            name: FEATURES[name]
            for name in ESTIMATORS
        },
        "target": TARGET,
        "training_scope": "Separate outer development OOF",
        "trained_models": 9,
        "hyperparameter_selection_performed": False,
        "gold_operational_inputs_used": False,
        "saved_scores_role": "IN_SAMPLE_FIT_DIAGNOSTIC",
        "saved_scores_evaluation_eligible": False,
        "saved_scores_policy_selection_eligible": False,
        "independent_performance_evaluation_performed": False,
        "formal_hypothesis_testing_performed": False,
        "outer_test_access": False,
        "reserved_calibration_access": False
    }
)


# ============================================================
# 7. ARTIFACT PRESERVATION
# ============================================================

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

check(
    "Nine serialized models generated",
    sum(p.suffix == ".joblib" for p in SAVED) == 9
)

check(
    "Two figures generated",
    sum(p.suffix == ".png" for p in SAVED) == 2
)

save_csv(
    T / "03_traditional_estimator_validation_checks.csv",
    CHECKS
)


# ============================================================
# 8. COMPACT REPORT AND MANIFEST
# ============================================================

display = profiles[[
    "outer_fold",
    "estimator",
    "records",
    "features",
    "constant_features",
    "iterations",
    "fit_seconds"
]]

report = f"""
========================================================================
03 | FINAL TRADITIONAL ERROR ESTIMATOR SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Estimators trained           : 9
Serialized models            : 9
Development OOF slots        : 2573
Fitted diagnostic scores     : {len(scores)}
Coefficient profiles         : {len(coefficients)}
Figures generated            : 2
Total execution seconds      : {perf_counter() - START:.2f}
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

TRAINING PROFILES
{display.round(4).to_string(index=False)}

RESEARCH STATUS
E00-E02 estimator training   : COMPLETED
Feature scaling              : VALIDATED
Model serialization          : VALIDATED
Training score diagnostics   : GENERATED
Independent evaluation       : NOT PERFORMED
Primary E03/E04 training     : PENDING
Formal hypothesis testing    : BLOCKED
Reserved calibration access  : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

report_path = (
    OUT / "reports/03_traditional_error_estimators_report.txt"
)

report_path.write_text(report)
SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 6,
    "script": "03",
    "created_at": datetime.now(timezone.utc).isoformat(),

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,
    "development_oof_slots": 2573,
    "estimators_trained": 9,
    "serialized_models": 9,
    "diagnostic_scores": len(scores),
    "coefficient_profiles": len(coefficients),
    "figures_generated": 2,

    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,

    "traditional_estimators_trained": True,
    "error_estimator_training_performed": True,
    "serialization_validated": True,
    "independent_evaluation_performed": False,
    "in_sample_performance_metrics_reported": False,
    "primary_estimators_trained": False,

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
    V / "03_traditional_error_estimators_manifest.json",
    manifest
)

print(report)
