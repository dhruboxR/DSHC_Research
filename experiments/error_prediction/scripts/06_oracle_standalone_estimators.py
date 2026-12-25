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
    "outer_fold", "crossfit_fold", "requirementID",
    "projectID", "leakage_group"
]

TARGET = "child_exact_set_error"
DEFECT = "predicted_non_conformance_probability"

ESTIMATORS = {"E07": 156, "E08": 29, "E09": 1}
FOLDS = {1: 860, 2: 934, 3: 779}

CHECKS, SAVED, VERIFIED = [], [], {}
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
    path.parent.mkdir(parents=True, exist_ok=True)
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
        f"Source: {relative}",
        relative in VERIFIED
        and sha256(path) == VERIFIED[relative]
    )


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 6 | DEFECT-INFORMED ERROR PREDICTION")
print("06 | ORACLE AND STANDALONE ESTIMATORS")
print("=" * 72)


# 1. Inherited artifact verification

for directory in [
    BASE / "outputs/validated",
    ASSOC / "outputs/validated",
    V
]:
    for path in sorted(directory.glob("*manifest.json")):

        if directory == V and path.name.startswith("06_"):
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

            assert sha256(ROOT / relative) == expected, relative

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


# 2. Authorization and configuration

auth = read_json(C / "00_phase6_authorization.json")

check(
    "Development fitting authorized",
    auth["development_implementation_allowed"]
    and auth["development_error_estimator_fitting_allowed"]
)

check(
    "Reserved evaluation blocked",
    not auth["outer_test_access_allowed"]
    and not auth["reserved_calibration_access_allowed"]
    and not auth["formal_hypothesis_testing_allowed"]
)

check(
    "Oracle restriction preserved",
    auth["oracle_estimator"] == "E07"
    and not auth["oracle_results_operationally_eligible"]
    and not auth["gold_defects_allowed_as_operational_inputs"]
)

previous = read_json(
    V / "05_secondary_error_estimators_manifest.json"
)

check(
    "Secondary estimators completed",
    previous["secondary_estimators_trained"]
)

contract = read_json(
    BASE / "configs/13A_canonical_feature_contract.json"
)

FEATURES = contract["feature_columns"]

check(
    "Primary comparison preserved",
    contract["primary_comparison"] == ["E03", "E04"]
    and contract["primary_error_target"] == TARGET
)

check(
    "Oracle schema preserved",
    FEATURES["E07"] == FEATURES["E03"] + [
        "gold_non_conformance"
    ]
    and "E07" in contract["oracle_only_estimators"]
)

check(
    "Standalone predicted defect schema",
    FEATURES["E09"] == [DEFECT]
)

check(
    "Standalone linguistic schema",
    len(FEATURES["E08"]) == 29
    and set(FEATURES["E08"]) ==
        set(FEATURES["E03"]) - set(FEATURES["E02"])
)

for estimator_id, dimensions in ESTIMATORS.items():
    check(
        f"{estimator_id}: exact dimensions",
        len(FEATURES[estimator_id]) == dimensions
        and len(set(FEATURES[estimator_id])) == dimensions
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

model_contract = read_json(
    C / "02_error_estimator_model_contract.json"
)

for key, expected in CONFIG.items():
    check(
        f"Configuration: {key}",
        model_contract[key] == expected
    )


# 3. Isolated feature construction and estimator fitting

profiles, coefficients, scaling = [], [], []
operational_scores, oracle_scores = [], []

for fold, expected in FOLDS.items():

    directory = V / f"fold_{fold}"

    paths = {
        "supervision":
            directory / "01_error_supervision.csv",

        "E03":
            directory / "01_E03_training_features.csv",

        "E04":
            directory / "01_E04_training_features.csv",

        "gold":
            BASE / "outputs/metrics/integrated"
            / f"fold_{fold}/06_traditional_gold_outcomes.csv"
    }

    for path in paths.values():
        verify_source(path)

    supervision = read_csv(paths["supervision"])
    e03 = read_csv(paths["E03"])
    e04 = read_csv(paths["E04"])

    check(
        f"Fold {fold}: supervision validity",
        len(supervision) == expected
        and supervision.columns.tolist() == META + [TARGET]
        and supervision["requirementID"].is_unique
        and supervision["outer_fold"].eq(fold).all()
        and supervision[TARGET].isin([0, 1]).all()
        and supervision[TARGET].nunique() == 2
    )

    check(
        f"Fold {fold}: inherited schemas",
        e03.columns.tolist() == META + FEATURES["E03"]
        and e04.columns.tolist() == META + FEATURES["E04"]
    )

    check(
        f"Fold {fold}: metadata alignment",
        e03[META].equals(supervision[META])
        and e04[META].equals(supervision[META])
    )

    check(
        f"Fold {fold}: shared feature equality",
        np.array_equal(
            e03[FEATURES["E03"]].to_numpy(),
            e04[FEATURES["E03"]].to_numpy()
        )
    )

    # Gold annotations are loaded exclusively for E07.

    gold = read_csv(paths["gold"])[
        META + ["non_conformance"]
    ].copy()

    check(
        f"Fold {fold}: gold identifier integrity",
        gold["requirementID"].is_unique
        and len(gold) == expected
        and set(gold["requirementID"])
        == set(supervision["requirementID"])
    )

    gold = (
        gold.set_index("requirementID")
        .loc[supervision["requirementID"]]
        .reset_index()
    )

    check(
        f"Fold {fold}: gold annotation alignment",
        gold[META].equals(supervision[META])
        and gold["non_conformance"].isin([0, 1]).all()
    )

    y = supervision[TARGET].to_numpy(dtype=int)

    for estimator_id, dimensions in ESTIMATORS.items():

        prefix = f"Fold {fold}/{estimator_id}"
        columns = FEATURES[estimator_id]
        oracle = estimator_id == "E07"

        if oracle:

            x = pd.concat([
                e03[FEATURES["E03"]].copy(),
                gold["non_conformance"]
                .rename("gold_non_conformance")
            ], axis=1)

        elif estimator_id == "E08":
            x = e03[columns].copy()

        else:
            x = e04[columns].copy()

        check(
            f"{prefix}: exact feature schema",
            x.columns.tolist() == columns
            and x.shape == (expected, dimensions)
            and np.isfinite(x.to_numpy(dtype=float)).all()
        )

        check(
            f"{prefix}: gold isolation",
            (
                oracle
                and x["gold_non_conformance"].isin([0, 1]).all()
            )
            if oracle else
            not any(name.startswith("gold_") for name in columns)
        )

        if estimator_id == "E09":
            check(
                f"{prefix}: predicted probability range",
                x[DEFECT].between(0, 1).all()
            )

        feature_frame = pd.concat([
            supervision[META].copy(), x
        ], axis=1)

        feature_dir = (
            V / "oracle_only" / f"fold_{fold}"
            if oracle else directory
        )

        save_csv(
            feature_dir /
            f"06_{estimator_id}_training_features.csv",
            feature_frame
        )

        estimator = ErrorEstimator(
            estimator_id=estimator_id,
            feature_columns=columns,
            outer_fold=fold,
            oracle_only=oracle
        )

        started = perf_counter()

        estimator.fit(
            features=x,
            outcome=y,
            role="development_oof",
            outer_fold=fold
        )

        seconds = perf_counter() - started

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
            f"{prefix}: binary class ordering",
            np.array_equal(estimator.model.classes_, [0, 1])
        )

        check(
            f"{prefix}: feature scaling",
            np.allclose(
                estimator.scaler.mean_,
                x.mean().to_numpy()
            )
            and np.allclose(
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
            f"{prefix}: valid fitted scores",
            p.shape == (expected,)
            and np.isfinite(p).all()
            and ((p >= 0) & (p <= 1)).all()
        )

        model_dir = (
            WORK / "models/oracle_only/E07"
            if oracle else WORK / "models" / estimator_id
        )

        model_dir.mkdir(parents=True, exist_ok=True)

        model_path = (
            model_dir /
            f"06_{estimator_id}_outer_{fold:02d}.joblib"
        )

        joblib.dump(estimator, model_path)
        SAVED.append(model_path)

        restored = joblib.load(model_path)

        check(
            f"{prefix}: restored identity",
            restored.estimator_id == estimator_id
            and restored.outer_fold == fold
            and restored.feature_columns == columns
            and restored.oracle_only == oracle
        )

        check(
            f"{prefix}: serialization reproduced",
            np.array_equal(
                p,
                restored.predict_proba(
                    x,
                    role="development_fit_diagnostic",
                    outer_fold=fold
                )
            )
        )

        profiles.append({
            "outer_fold": fold,
            "estimator": estimator_id,
            **estimator.profile,
            "fit_seconds": seconds,
            "fit_status": estimator.fit_status,
            "oracle_only": oracle,
            "operationally_eligible": not oracle,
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
                "constant_feature": bool(constant[index]),
                "oracle_only": oracle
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
                ),
                "oracle_only": oracle
            })

        diagnostic = supervision[META].copy()
        diagnostic["estimator"] = estimator_id
        diagnostic["estimated_error_probability"] = p
        diagnostic["score_role"] = "IN_SAMPLE_FIT_DIAGNOSTIC"
        diagnostic["evaluation_eligible"] = False
        diagnostic["oracle_only"] = oracle
        diagnostic["policy_selection_eligible"] = False

        if oracle:
            oracle_scores.append(diagnostic)
        else:
            operational_scores.append(diagnostic)


# 4. Output reconciliation

profiles = pd.DataFrame(profiles)
coefficients = pd.DataFrame(coefficients)
scaling = pd.DataFrame(scaling)

operational = pd.concat(
    operational_scores, ignore_index=True
)

oracle = pd.concat(
    oracle_scores, ignore_index=True
)

check("Nine estimators fitted", len(profiles) == 9)

check(
    "All models fitted successfully",
    profiles["fit_status"].eq("FITTED").all()
)

check(
    "Expected coefficient count",
    len(coefficients) == 3 * (156 + 29 + 1)
)

check(
    "Operational score count",
    len(operational) == 5146
    and set(operational["estimator"]) == {"E08", "E09"}
)

check(
    "Oracle score count",
    len(oracle) == 2573
    and oracle["estimator"].eq("E07").all()
)

check(
    "Oracle scores isolated",
    oracle["oracle_only"].all()
    and not operational["oracle_only"].any()
)

for name, frame in [
    ("Operational", operational),
    ("Oracle", oracle)
]:
    check(
        f"{name}: unique score keys",
        not frame.duplicated([
            "outer_fold", "requirementID", "estimator"
        ]).any()
    )

    check(
        f"{name}: diagnostic scores excluded from evaluation",
        not frame["evaluation_eligible"].any()
        and not frame["policy_selection_eligible"].any()
        and TARGET not in frame.columns
    )

save_csv(
    T / "06_oracle_standalone_training_profiles.csv",
    profiles
)

save_csv(
    T / "06_oracle_standalone_coefficients.csv",
    coefficients
)

save_csv(
    T / "06_oracle_standalone_scaling_profiles.csv",
    scaling
)

save_csv(
    OUT / "predictions/06_in_sample_fit_diagnostic_scores.csv",
    operational
)

save_csv(
    OUT / "predictions/oracle_only/06_E07_diagnostic_scores.csv",
    oracle
)

defect_coefficients = coefficients.loc[
    coefficients["feature"].isin([
        "gold_non_conformance", DEFECT
    ])
].copy()

save_csv(
    T / "06_oracle_predicted_defect_coefficients.csv",
    defect_coefficients
)


# 5. Training diagnostic figures

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for ax, fold in zip(axes, FOLDS):

    for estimator_id in ["E08", "E09"]:

        part = operational.loc[
            operational["outer_fold"].eq(fold)
            & operational["estimator"].eq(estimator_id)
        ]

        ax.hist(
            part["estimated_error_probability"],
            bins=np.linspace(0, 1, 21),
            density=True,
            histtype="step",
            label=estimator_id
        )

    ax.set_title(f"Fold {fold}")
    ax.set_xlabel("Fitted error probability")
    ax.set_ylabel("Density")
    ax.legend()

fig.suptitle("Standalone Estimator Training Diagnostics")
fig.tight_layout()

path = F / "06_standalone_fitted_score_distributions.png"
fig.savefig(path, dpi=300, bbox_inches="tight")
plt.close(fig)
SAVED.append(path)


plt.figure(figsize=(8, 4))

positions = np.arange(3)

for index, estimator_id in enumerate(["E07", "E09"]):

    part = defect_coefficients.loc[
        defect_coefficients["estimator"].eq(estimator_id)
    ].sort_values("outer_fold")

    plt.bar(
        positions + (index - 0.5) * 0.36,
        part["standardized_coefficient"],
        width=0.36,
        label=(
            "E07: Gold NC (Oracle)"
            if estimator_id == "E07"
            else "E09: Predicted NC only"
        )
    )

plt.axhline(0, color="black", linewidth=0.8)
plt.xticks(positions, ["Fold 1", "Fold 2", "Fold 3"])
plt.ylabel("Standardized coefficient")
plt.title("Defect Coefficients in Different Model Specifications")
plt.legend()
plt.tight_layout()

path = F / "06_oracle_standalone_defect_coefficients.png"
plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()
SAVED.append(path)


# 6. Training contract

save_json(
    C / "06_oracle_standalone_training_contract.json",
    {
        "estimators": list(ESTIMATORS),
        "feature_columns": {
            name: FEATURES[name] for name in ESTIMATORS
        },
        "configuration": CONFIG,
        "target": TARGET,
        "primary_comparison": ["E03", "E04"],
        "primary_comparison_changed": False,
        "oracle_estimator": "E07",
        "oracle_gold_inputs_used": True,
        "oracle_operationally_eligible": False,
        "oracle_features_models_scores_isolated": True,
        "operational_gold_inputs_used": False,
        "saved_scores_role": "IN_SAMPLE_FIT_DIAGNOSTIC",
        "saved_scores_evaluation_eligible": False,
        "saved_scores_policy_selection_eligible": False,
        "independent_evaluation_performed": False,
        "outer_test_access": False,
        "reserved_calibration_access": False
    }
)


# 7. Artifact preservation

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
    "Nine serialized models",
    sum(p.suffix == ".joblib" for p in SAVED) == 9
)

check(
    "Two diagnostic figures",
    sum(p.suffix == ".png" for p in SAVED) == 2
)

save_csv(
    T / "06_oracle_standalone_validation_checks.csv",
    CHECKS
)


# 8. Compact final report

display = defect_coefficients[[
    "outer_fold",
    "estimator",
    "standardized_coefficient"
]]

report = f"""
========================================================================
06 | FINAL ORACLE AND STANDALONE SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
New estimators trained       : 9
Oracle estimators            : 3
Standalone estimators        : 6
Total Phase 6 estimators     : 30
Operational estimators       : 27
New feature matrices         : 9
Operational diagnostic scores: {len(operational)}
Oracle diagnostic scores     : {len(oracle)}
Coefficient profiles         : {len(coefficients)}
Figures generated            : 2
Execution seconds            : {perf_counter() - START:.2f}
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

DEFECT COEFFICIENT DIAGNOSTICS
{display.round(5).to_string(index=False)}

RESEARCH STATUS
E00-E09 estimator training   : COMPLETED
Oracle feature isolation     : VALIDATED
Oracle model isolation       : VALIDATED
Oracle score isolation       : VALIDATED
Primary E03/E04 comparison   : PRESERVED
Independent evaluation       : NOT PERFORMED
Formal hypothesis testing    : BLOCKED
Reserved calibration access  : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

report_path = (
    OUT / "reports/06_oracle_standalone_report.txt"
)

report_path.write_text(report)
SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 6,
    "script": "06",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,
    "development_oof_slots": 2573,
    "estimators_trained": 9,
    "serialized_models": 9,
    "oracle_estimators_trained": 3,
    "standalone_estimators_trained": 6,
    "feature_matrices_constructed": 9,
    "diagnostic_scores": len(operational) + len(oracle),
    "operational_diagnostic_scores": len(operational),
    "oracle_diagnostic_scores": len(oracle),
    "coefficient_profiles": len(coefficients),
    "figures_generated": 2,
    "oracle_isolation_validated": True,
    "oracle_standalone_estimators_trained": True,
    "error_estimator_training_performed": True,
    "serialization_validated": True,
    "primary_comparison_changed": False,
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
    V / "06_oracle_standalone_estimators_manifest.json",
    manifest
)

print(report)
