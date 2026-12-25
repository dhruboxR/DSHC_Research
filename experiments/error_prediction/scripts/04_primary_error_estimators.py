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
DEFECT = "predicted_non_conformance_probability"

ESTIMATORS = {"E03": 155, "E04": 156}
FOLDS = {1: 860, 2: 934, 3: 779}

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
print("04 | PRIMARY ERROR ESTIMATORS")
print("=" * 72)


# ============================================================
# 1. ARTIFACT INTEGRITY
# ============================================================

for directory in [
    BASE / "outputs/validated",
    ASSOC / "outputs/validated",
    V
]:

    for path in sorted(directory.glob("*manifest.json")):

        if directory == V and path.name.startswith("04_"):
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

initial = read_json(V / "00_phase6_workspace_manifest.json")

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
# 2. AUTHORIZATION AND CONFIGURATION
# ============================================================

auth = read_json(C / "00_phase6_authorization.json")

check(
    "Development fitting authorized",
    auth["development_implementation_allowed"]
    and auth["development_error_estimator_fitting_allowed"]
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

previous = read_json(
    V / "03_traditional_error_estimators_manifest.json"
)

check(
    "Traditional estimators completed",
    previous["traditional_estimators_trained"]
    and previous["estimators_trained"] == 9
)

contract = read_json(
    BASE / "configs/13A_canonical_feature_contract.json"
)

FEATURES = contract["feature_columns"]

check(
    "Primary matched configuration preserved",
    FEATURES["E04"] == FEATURES["E03"] + [DEFECT]
    and contract["primary_comparison"] == ["E03", "E04"]
    and contract["primary_error_target"] == TARGET
)

model_contract = read_json(
    C / "02_error_estimator_model_contract.json"
)

CONFIG = {
    "regularization": "L2",
    "C": 1.0,
    "solver": "lbfgs",
    "max_iter": 2000,
    "random_state": 42,
    "class_weight": None,
    "feature_scaling": "StandardScaler",
    "hyperparameter_tuning": False
}

for key, expected in CONFIG.items():
    check(
        f"Model configuration: {key}",
        model_contract[key] == expected
    )


# ============================================================
# 3. MATCHED PRIMARY ESTIMATOR TRAINING
# ============================================================

profiles = []
coefficients = []
scaling = []
scores = []
matched = []

for fold, expected in FOLDS.items():

    directory = V / f"fold_{fold}"

    supervision_path = directory / "01_error_supervision.csv"

    check(
        f"Fold {fold}: supervision provenance",
        str(supervision_path.relative_to(ROOT)) in VERIFIED
    )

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

    matrices = {}
    fitted_models = {}
    fitted_scores = {}

    for estimator_id, dimensions in ESTIMATORS.items():

        columns = FEATURES[estimator_id]

        path = directory / f"01_{estimator_id}_training_features.csv"

        check(
            f"Fold {fold}/{estimator_id}: provenance",
            str(path.relative_to(ROOT)) in VERIFIED
        )

        frame = read_csv(path)
        prefix = f"Fold {fold}/{estimator_id}"

        check(
            f"{prefix}: exact schema",
            frame.columns.tolist() == META + columns
        )

        check(
            f"{prefix}: supervision alignment",
            frame[META].equals(supervision[META])
        )

        x = frame[columns].copy()

        check(
            f"{prefix}: finite feature values",
            x.shape == (expected, dimensions)
            and np.isfinite(x.to_numpy(dtype=float)).all()
        )

        matrices[estimator_id] = x

    x03 = matrices["E03"]
    x04 = matrices["E04"]

    check(
        f"Fold {fold}: identical shared features",
        np.array_equal(
            x03.to_numpy(),
            x04[FEATURES["E03"]].to_numpy()
        )
    )

    check(
        f"Fold {fold}: valid defect probability",
        x04[DEFECT].between(0, 1).all()
        and x04[DEFECT].nunique() > 1
    )

    operational_path = (
        BASE / "outputs/predictions/integrated"
        / f"fold_{fold}/06_traditional_operational_predictions.csv"
    )

    check(
        f"Fold {fold}: D02 source provenance",
        str(operational_path.relative_to(ROOT)) in VERIFIED
    )

    operational = read_csv(operational_path)

    operational = (
        operational.set_index("requirementID")
        .loc[supervision["requirementID"]]
        .reset_index()
    )

    check(
        f"Fold {fold}: D02 metadata alignment",
        operational[META].equals(supervision[META])
    )

    check(
        f"Fold {fold}: D02 probabilities reproduced",
        np.allclose(
            x04[DEFECT],
            operational["D02__prob__non_conformance"],
            atol=1e-12,
            rtol=0
        )
    )

    for estimator_id, dimensions in ESTIMATORS.items():

        x = matrices[estimator_id]
        columns = FEATURES[estimator_id]
        prefix = f"Fold {fold}/{estimator_id}"

        estimator = ErrorEstimator(
            estimator_id=estimator_id,
            feature_columns=columns,
            outer_fold=fold
        )

        start = perf_counter()

        estimator.fit(
            features=x,
            outcome=y,
            role="development_oof",
            outer_fold=fold
        )

        seconds = perf_counter() - start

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
                f"{prefix}: fitted {key}",
                params[key] == CONFIG[key]
            )

        check(
            f"{prefix}: L2 regularization",
            params["l1_ratio"] == 0.0
        )

        check(
            f"{prefix}: class ordering",
            np.array_equal(
                estimator.model.classes_, [0, 1]
            )
        )

        check(
            f"{prefix}: scaler mean",
            np.allclose(
                estimator.scaler.mean_,
                x.mean().to_numpy()
            )
        )

        check(
            f"{prefix}: scaler variance",
            np.allclose(
                estimator.scaler.var_,
                x.var(ddof=0).to_numpy()
            )
        )

        constant = np.ptp(
            x.to_numpy(dtype=float), axis=0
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

        p = estimator.predict_proba(
            x,
            role="development_fit_diagnostic",
            outer_fold=fold
        )

        check(
            f"{prefix}: valid probabilities",
            p.shape == (expected,)
            and np.isfinite(p).all()
            and ((p >= 0) & (p <= 1)).all()
        )

        model_dir = WORK / "models" / estimator_id
        model_dir.mkdir(parents=True, exist_ok=True)

        model_path = (
            model_dir /
            f"04_{estimator_id}_outer_{fold:02d}.joblib"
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
            f"{prefix}: serialization reproduced",
            np.array_equal(p, reproduced)
        )

        check(
            f"{prefix}: restored identity",
            restored.estimator_id == estimator_id
            and restored.outer_fold == fold
            and restored.feature_columns == columns
            and not restored.oracle_only
        )

        profiles.append({
            "outer_fold": fold,
            "estimator": estimator_id,
            **estimator.profile,
            "fit_seconds": seconds,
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

            scaling.append({
                "outer_fold": fold,
                "estimator": estimator_id,
                "feature": name,
                "training_mean": float(
                    estimator.scaler.mean_[index]
                ),
                "training_scale": float(
                    estimator.scaler.scale_[index]
                )
            })

        diagnostic = supervision[META].copy()
        diagnostic["estimator"] = estimator_id
        diagnostic["estimated_error_probability"] = p
        diagnostic["score_role"] = "IN_SAMPLE_FIT_DIAGNOSTIC"
        diagnostic["evaluation_eligible"] = False

        scores.append(diagnostic)

        fitted_models[estimator_id] = estimator
        fitted_scores[estimator_id] = p

    # Matched feature scaling and score diagnostics.

    m03 = fitted_models["E03"]
    m04 = fitted_models["E04"]

    check(
        f"Fold {fold}: identical shared scaling means",
        np.allclose(
            m03.scaler.mean_,
            m04.scaler.mean_[:-1],
            atol=1e-12,
            rtol=0
        )
    )

    check(
        f"Fold {fold}: identical shared scaling scales",
        np.allclose(
            m03.scaler.scale_,
            m04.scaler.scale_[:-1],
            atol=1e-12,
            rtol=0
        )
    )

    p03 = fitted_scores["E03"]
    p04 = fitted_scores["E04"]
    difference = p04 - p03

    correlation = (
        float(np.corrcoef(p03, p04)[0, 1])
        if np.ptp(p03) > 0 and np.ptp(p04) > 0
        else np.nan
    )

    matched.append({
        "outer_fold": fold,
        "records": expected,
        "E03_features": 155,
        "E04_features": 156,
        "additional_features": 1,
        "defect_standardized_coefficient": float(
            m04.model.coef_[0, -1]
        ),
        "defect_probability_mean": float(
            x04[DEFECT].mean()
        ),
        "defect_probability_std": float(
            x04[DEFECT].std()
        ),
        "mean_absolute_score_difference": float(
            np.abs(difference).mean()
        ),
        "maximum_absolute_score_difference": float(
            np.abs(difference).max()
        ),
        "score_correlation": correlation,
        "evaluation_eligible": False
    })


# ============================================================
# 4. OUTPUT RECONCILIATION
# ============================================================

profiles = pd.DataFrame(profiles)
coefficients = pd.DataFrame(coefficients)
scaling = pd.DataFrame(scaling)
matched = pd.DataFrame(matched)
scores = pd.concat(scores, ignore_index=True)

check("Six primary models fitted", len(profiles) == 6)

check(
    "All primary models fitted successfully",
    profiles["fit_status"].eq("FITTED").all()
)

check(
    "933 coefficient profiles",
    len(coefficients) == 3 * (155 + 156)
)

check(
    "5146 fitted diagnostic scores",
    len(scores) == 2573 * 2
)

check(
    "Unique diagnostic score keys",
    not scores.duplicated(
        ["outer_fold", "requirementID", "estimator"]
    ).any()
)

check(
    "Training scores excluded from evaluation",
    not scores["evaluation_eligible"].any()
    and TARGET not in scores.columns
)

check(
    "Three matched fold comparisons",
    len(matched) == 3
)

save_csv(T / "04_primary_estimator_training_profiles.csv", profiles)
save_csv(T / "04_primary_estimator_coefficients.csv", coefficients)
save_csv(T / "04_primary_estimator_scaling_profiles.csv", scaling)
save_csv(T / "04_matched_primary_training_diagnostics.csv", matched)

save_csv(
    OUT / "predictions/04_in_sample_fit_diagnostic_scores.csv",
    scores
)


# ============================================================
# 5. TRAINING DIAGNOSTIC FIGURES
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

# Figure 1: Additional defect feature coefficient.

plt.figure(figsize=(7, 4))

plt.bar(
    ["Fold 1", "Fold 2", "Fold 3"],
    matched["defect_standardized_coefficient"]
)

plt.axhline(0, color="black", linewidth=0.8)
plt.ylabel("Standardized logistic coefficient")
plt.title("E04: Predicted Non-conformance Coefficient")

save_figure("04_predicted_defect_coefficients.png")


# Figure 2: Matched fitted score distributions.

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

for ax, fold in zip(axes, FOLDS):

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

fig.suptitle("Primary Estimator Training Diagnostics Only")

save_figure("04_primary_fitted_score_distributions.png")


# Figure 3: Matched score changes.

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for ax, fold in zip(axes, FOLDS):

    part = scores.loc[scores["outer_fold"].eq(fold)]

    wide = part.pivot(
        index="requirementID",
        columns="estimator",
        values="estimated_error_probability"
    )

    ax.scatter(
        wide["E03"],
        wide["E04"],
        s=8,
        alpha=0.35
    )

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("E03 fitted score")
    ax.set_ylabel("E04 fitted score")
    ax.set_title(f"Fold {fold}")

fig.suptitle("Matched In-sample Score Comparison")

save_figure("04_matched_fitted_score_comparison.png")


# ============================================================
# 6. TRAINING CONTRACT
# ============================================================

save_json(
    C / "04_primary_estimator_training_contract.json",
    {
        "research_question": "RQ2",
        "primary_comparison": ["E03", "E04"],
        "target": TARGET,
        "additional_feature": DEFECT,
        "configuration": CONFIG,
        "feature_columns": {
            name: FEATURES[name] for name in ESTIMATORS
        },
        "training_scope": "Separate outer development OOF",
        "matched_training_records": True,
        "matched_supervision": True,
        "identical_shared_feature_values": True,
        "identical_shared_scaling": True,
        "gold_operational_inputs_used": False,
        "hyperparameter_selection_performed": False,
        "saved_scores_role": "IN_SAMPLE_FIT_DIAGNOSTIC",
        "saved_scores_evaluation_eligible": False,
        "saved_scores_policy_selection_eligible": False,
        "primary_performance_evaluation_performed": False,
        "coefficient_inference_performed": False,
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
    "Six serialized primary models",
    sum(p.suffix == ".joblib" for p in SAVED) == 6
)

check(
    "Three diagnostic figures generated",
    sum(p.suffix == ".png" for p in SAVED) == 3
)

save_csv(T / "04_primary_estimator_validation_checks.csv", CHECKS)


# ============================================================
# 8. COMPACT REPORT AND MANIFEST
# ============================================================

display = matched[[
    "outer_fold",
    "defect_standardized_coefficient",
    "mean_absolute_score_difference",
    "score_correlation"
]]

report = f"""
========================================================================
04 | FINAL PRIMARY ERROR ESTIMATOR SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Primary estimators trained   : 6
Serialized models            : 6
Development OOF slots        : 2573
Fitted diagnostic scores     : {len(scores)}
Coefficient profiles         : {len(coefficients)}
Figures generated            : 3
Execution seconds            : {perf_counter() - START:.2f}
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

MATCHED TRAINING DIAGNOSTICS
{display.round(5).to_string(index=False)}

RESEARCH STATUS
E03/E04 training             : COMPLETED
Shared feature scaling       : IDENTICAL
D02 defect probabilities     : VALIDATED
Model serialization          : VALIDATED
Independent evaluation       : NOT PERFORMED
Primary hypothesis H2        : UNTESTED
Formal hypothesis testing    : BLOCKED
Reserved calibration access  : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

report_path = OUT / "reports/04_primary_error_estimators_report.txt"
report_path.write_text(report)
SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 6,
    "script": "04",
    "created_at": datetime.now(timezone.utc).isoformat(),

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,
    "development_oof_slots": 2573,
    "primary_estimators_trained": True,
    "estimators_trained": 6,
    "serialized_models": 6,
    "diagnostic_scores": len(scores),
    "coefficient_profiles": len(coefficients),
    "figures_generated": 3,

    "matched_feature_configuration_validated": True,
    "matched_scaling_validated": True,
    "serialization_validated": True,
    "error_estimator_training_performed": True,

    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,

    "independent_evaluation_performed": False,
    "in_sample_performance_metrics_reported": False,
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
    V / "04_primary_error_estimators_manifest.json",
    manifest
)

print(report)
