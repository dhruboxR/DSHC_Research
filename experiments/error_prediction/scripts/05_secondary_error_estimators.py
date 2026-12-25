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

ESTIMATORS = ["E05", "E06"]
FOLDS = {1: 860, 2: 934, 3: 779}

DEFECT_SOURCES = {
    "predicted_non_conformance_probability":
        "D02__prob__non_conformance",

    "predicted_non_singularity_probability":
        "D02__prob__non_singularity",

    "predicted_ambiguity_cue_probability":
        "D02__prob__ambiguity_cue_present"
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


def verify_source(path):

    relative = str(path.relative_to(ROOT))

    check(
        f"Verified source: {relative}",
        relative in VERIFIED
        and sha256(path) == VERIFIED[relative]
    )


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 6 | DEFECT-INFORMED ERROR PREDICTION")
print("05 | SECONDARY ERROR ESTIMATORS")
print("=" * 72)


# ============================================================
# 1. INHERITED ARTIFACT INTEGRITY
# ============================================================

for directory in [
    BASE / "outputs/validated",
    ASSOC / "outputs/validated",
    V
]:

    for path in sorted(directory.glob("*manifest.json")):

        if directory == V and path.name.startswith("05_"):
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


# ============================================================
# 2. AUTHORIZATION AND FROZEN CONFIGURATION
# ============================================================

auth = read_json(C / "00_phase6_authorization.json")

check(
    "Development fitting authorized",
    auth["development_implementation_allowed"]
    and auth["development_error_estimator_fitting_allowed"]
)

check(
    "Reserved evaluation prohibited",
    not auth["outer_test_access_allowed"]
    and not auth["reserved_calibration_access_allowed"]
    and not auth["formal_hypothesis_testing_allowed"]
)

check(
    "Gold operational inputs prohibited",
    not auth["gold_defects_allowed_as_operational_inputs"]
)

check(
    "Invalid evaluation practices prohibited",
    not auth["in_sample_performance_claims_allowed"]
    and not auth["naive_meta_cross_validation_allowed"]
)

previous = read_json(
    V / "04_primary_error_estimators_manifest.json"
)

check(
    "Primary estimators trained",
    previous["primary_estimators_trained"]
)

contract = read_json(
    BASE / "configs/13A_canonical_feature_contract.json"
)

FEATURES = contract["feature_columns"]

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

check(
    "Primary comparison preserved",
    FEATURES["E04"] == FEATURES["E03"] + [
        "predicted_non_conformance_probability"
    ]
)

feature_register = []

for estimator in ESTIMATORS:

    columns = FEATURES[estimator]

    additional = [
        name for name in columns
        if name not in FEATURES["E03"]
    ]

    check(
        f"{estimator}: valid frozen schema",
        len(columns) == len(set(columns))
        and set(FEATURES["E03"]) <= set(columns)
        and set(additional) <= set(DEFECT_SOURCES)
        and len(additional) > 0
    )

    feature_register.append({
        "estimator": estimator,
        "features": len(columns),
        "additional_defect_features": ";".join(additional)
    })

save_csv(
    T / "05_secondary_feature_register.csv",
    feature_register
)


# ============================================================
# 3. SECONDARY FEATURE CONSTRUCTION AND MODEL FITTING
# ============================================================

profiles = []
coefficients = []
scaling = []
scores = []
defect_profiles = []

for fold, expected in FOLDS.items():

    directory = V / f"fold_{fold}"

    paths = {
        "supervision":
            directory / "01_error_supervision.csv",

        "E03":
            directory / "01_E03_training_features.csv",

        "E04":
            directory / "01_E04_training_features.csv",

        "operational":
            BASE / "outputs/predictions/integrated" /
            f"fold_{fold}/06_traditional_operational_predictions.csv"
    }

    for path in paths.values():
        verify_source(path)

    supervision = read_csv(paths["supervision"])
    reference = read_csv(paths["E03"])
    primary = read_csv(paths["E04"])

    operational = read_csv(paths["operational"])

    check(
        f"Fold {fold}: unique operational IDs",
        operational["requirementID"].is_unique
        and len(operational) == expected
        and set(operational["requirementID"])
        == set(supervision["requirementID"])
    )

    # Select only required columns before alignment.
    # This avoids unnecessary DataFrame fragmentation.

    operational = (
        operational[
            META + list(DEFECT_SOURCES.values())
        ].copy()
        .set_index("requirementID")
        .loc[supervision["requirementID"]]
        .reset_index()
    )

    check(
        f"Fold {fold}: valid supervision",
        len(supervision) == expected
        and supervision.columns.tolist() == META + [TARGET]
        and supervision["requirementID"].is_unique
        and supervision["outer_fold"].eq(fold).all()
        and supervision[TARGET].isin([0, 1]).all()
        and supervision[TARGET].nunique() == 2
    )

    check(
        f"Fold {fold}: exact inherited schemas",
        reference.columns.tolist() == META + FEATURES["E03"]
        and primary.columns.tolist() == META + FEATURES["E04"]
    )

    check(
        f"Fold {fold}: metadata alignment",
        reference[META].equals(supervision[META])
        and primary[META].equals(supervision[META])
        and operational[META].equals(supervision[META])
    )

    check(
        f"Fold {fold}: primary shared values",
        np.array_equal(
            reference[FEATURES["E03"]].to_numpy(),
            primary[FEATURES["E03"]].to_numpy()
        )
    )

    defect_values = pd.DataFrame({
        name: operational[source].to_numpy(dtype=float)
        for name, source in DEFECT_SOURCES.items()
    })

    check(
        f"Fold {fold}: finite defect probabilities",
        np.isfinite(defect_values.to_numpy()).all()
        and (
            (defect_values >= 0)
            & (defect_values <= 1)
        ).all().all()
    )

    check(
        f"Fold {fold}: primary NC probability reconciled",
        np.allclose(
            defect_values[
                "predicted_non_conformance_probability"
            ],
            primary[
                "predicted_non_conformance_probability"
            ],
            atol=1e-12,
            rtol=0
        )
    )

    available = pd.concat([
        reference[FEATURES["E03"]].copy(),
        defect_values
    ], axis=1)

    y = supervision[TARGET].to_numpy(dtype=int)

    for estimator_id in ESTIMATORS:

        columns = FEATURES[estimator_id]
        prefix = f"Fold {fold}/{estimator_id}"

        x = available[columns].copy()

        check(
            f"{prefix}: exact feature dimensions",
            x.columns.tolist() == columns
            and x.shape == (expected, len(columns))
            and np.isfinite(x.to_numpy()).all()
        )

        check(
            f"{prefix}: E03 shared values preserved",
            np.array_equal(
                x[FEATURES["E03"]].to_numpy(),
                reference[FEATURES["E03"]].to_numpy()
            )
        )

        additional = [
            name for name in columns
            if name not in FEATURES["E03"]
        ]

        check(
            f"{prefix}: operational inputs only",
            not any(name.startswith("gold_") for name in columns)
            and TARGET not in columns
        )

        feature_frame = pd.concat([
            supervision[META].copy(),
            x
        ], axis=1)

        feature_path = (
            directory /
            f"05_{estimator_id}_training_features.csv"
        )

        save_csv(feature_path, feature_frame)

        estimator = ErrorEstimator(
            estimator_id=estimator_id,
            feature_columns=columns,
            outer_fold=fold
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
            f"{prefix}: estimator fitted",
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
            f"{prefix}: scaler validation",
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
            x.to_numpy(), axis=0
        ) == 0

        check(
            f"{prefix}: constant features preserved",
            estimator.model.coef_.shape == (1, len(columns))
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

        model_dir = WORK / "models" / estimator_id
        model_dir.mkdir(parents=True, exist_ok=True)

        model_path = (
            model_dir /
            f"05_{estimator_id}_outer_{fold:02d}.joblib"
        )

        joblib.dump(estimator, model_path)
        SAVED.append(model_path)

        restored = joblib.load(model_path)

        check(
            f"{prefix}: restored identity",
            restored.estimator_id == estimator_id
            and restored.outer_fold == fold
            and restored.feature_columns == columns
            and not restored.oracle_only
        )

        check(
            f"{prefix}: serialization reproducibility",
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
            "evaluation_performed": False,
            "model_path": str(model_path.relative_to(ROOT))
        })

        for index, name in enumerate(columns):

            coefficient = float(
                estimator.model.coef_[0, index]
            )

            coefficients.append({
                "outer_fold": fold,
                "estimator": estimator_id,
                "feature": name,
                "standardized_coefficient": coefficient,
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

            if name in additional:

                defect_profiles.append({
                    "outer_fold": fold,
                    "estimator": estimator_id,
                    "defect_feature": name,
                    "standardized_coefficient": coefficient,
                    "probability_mean": float(x[name].mean()),
                    "probability_std": float(x[name].std())
                })

        diagnostic = supervision[META].copy()

        diagnostic["estimator"] = estimator_id
        diagnostic["estimated_error_probability"] = p
        diagnostic["score_role"] = "IN_SAMPLE_FIT_DIAGNOSTIC"
        diagnostic["evaluation_eligible"] = False

        scores.append(diagnostic)


# ============================================================
# 4. OUTPUT RECONCILIATION
# ============================================================

profiles = pd.DataFrame(profiles)
coefficients = pd.DataFrame(coefficients)
scaling = pd.DataFrame(scaling)
defect_profiles = pd.DataFrame(defect_profiles)
scores = pd.concat(scores, ignore_index=True)

check("Six secondary models fitted", len(profiles) == 6)

check(
    "All secondary estimators fitted",
    profiles["fit_status"].eq("FITTED").all()
)

check(
    "Expected coefficient profiles",
    len(coefficients) == 3 * sum(
        len(FEATURES[e]) for e in ESTIMATORS
    )
)

check(
    "Expected diagnostic scores",
    len(scores) == 5146
)

check(
    "Unique diagnostic score keys",
    not scores.duplicated([
        "outer_fold", "requirementID", "estimator"
    ]).any()
)

check(
    "Training scores excluded from evaluation",
    not scores["evaluation_eligible"].any()
    and TARGET not in scores.columns
)

save_csv(
    T / "05_secondary_estimator_training_profiles.csv",
    profiles
)

save_csv(
    T / "05_secondary_estimator_coefficients.csv",
    coefficients
)

save_csv(
    T / "05_secondary_estimator_scaling_profiles.csv",
    scaling
)

save_csv(
    T / "05_secondary_defect_coefficient_profiles.csv",
    defect_profiles
)

save_csv(
    OUT / "predictions/05_in_sample_fit_diagnostic_scores.csv",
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

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for ax, estimator_id in zip(axes, ESTIMATORS):

    part = defect_profiles.loc[
        defect_profiles["estimator"].eq(estimator_id)
    ]

    names = part["defect_feature"].unique()
    positions = np.arange(len(names))
    width = 0.24

    for index, fold in enumerate(FOLDS):

        values = (
            part.loc[part["outer_fold"].eq(fold)]
            .set_index("defect_feature")
            .loc[names, "standardized_coefficient"]
        )

        ax.bar(
            positions + (index - 1) * width,
            values,
            width=width,
            label=f"Fold {fold}"
        )

    ax.set_xticks(
        positions,
        [
            name.replace("predicted_", "")
            .replace("_probability", "")
            .replace("_", "\n")
            for name in names
        ]
    )

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Standardized coefficient")
    ax.set_title(estimator_id)
    ax.legend()

fig.suptitle("Secondary Defect Feature Coefficients")
fig.tight_layout()

path = F / "05_secondary_defect_coefficients.png"
fig.savefig(path, dpi=300, bbox_inches="tight")
plt.close(fig)
SAVED.append(path)


fig, axes = plt.subplots(1, 3, figsize=(12, 4))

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
            label=estimator_id
        )

    ax.set_title(f"Fold {fold}")
    ax.set_xlabel("Fitted error probability")
    ax.set_ylabel("Density")
    ax.legend()

fig.suptitle("Secondary Estimator Training Diagnostics")
fig.tight_layout()

path = F / "05_secondary_fitted_score_distributions.png"
fig.savefig(path, dpi=300, bbox_inches="tight")
plt.close(fig)
SAVED.append(path)


# ============================================================
# 6. TRAINING CONTRACT
# ============================================================

save_json(
    C / "05_secondary_estimator_training_contract.json",
    {
        "estimators": ESTIMATORS,
        "feature_columns": {
            name: FEATURES[name] for name in ESTIMATORS
        },
        "defect_probability_sources": DEFECT_SOURCES,
        "configuration": CONFIG,
        "target": TARGET,
        "primary_comparison": ["E03", "E04"],
        "primary_comparison_changed": False,
        "training_scope": "Separate outer development OOF",
        "gold_operational_inputs_used": False,
        "hyperparameter_selection_performed": False,
        "saved_scores_role": "IN_SAMPLE_FIT_DIAGNOSTIC",
        "saved_scores_evaluation_eligible": False,
        "saved_scores_policy_selection_eligible": False,
        "independent_evaluation_performed": False,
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
    "Six serialized secondary models",
    sum(p.suffix == ".joblib" for p in SAVED) == 6
)

check(
    "Two diagnostic figures generated",
    sum(p.suffix == ".png" for p in SAVED) == 2
)

save_csv(
    T / "05_secondary_estimator_validation_checks.csv",
    CHECKS
)


# ============================================================
# 8. COMPACT REPORT AND MANIFEST
# ============================================================

display = defect_profiles[[
    "outer_fold",
    "estimator",
    "defect_feature",
    "standardized_coefficient"
]].copy()

display["defect_feature"] = (
    display["defect_feature"]
    .str.replace("predicted_", "", regex=False)
    .str.replace("_probability", "", regex=False)
)

report = f"""
========================================================================
05 | FINAL SECONDARY ERROR ESTIMATOR SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Secondary estimators trained : 6
Serialized models            : 6
New feature matrices         : 6
Fitted diagnostic scores     : {len(scores)}
Coefficient profiles         : {len(coefficients)}
Figures generated            : 2
Execution seconds            : {perf_counter() - START:.2f}
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

FROZEN FEATURE CONFIGURATIONS
{pd.DataFrame(feature_register).to_string(index=False)}

DEFECT COEFFICIENT DIAGNOSTICS
{display.round(5).to_string(index=False)}

RESEARCH STATUS
E05/E06 training             : COMPLETED
Frozen feature schemas       : PRESERVED
D02 defect probabilities     : RECONCILED
Total trained estimators     : 21
Independent evaluation       : NOT PERFORMED
Primary E03/E04 comparison   : PRESERVED
Formal hypothesis testing    : BLOCKED
Reserved calibration access  : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

report_path = OUT / "reports/05_secondary_error_estimators_report.txt"

report_path.write_text(report)
SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 6,
    "script": "05",
    "created_at": datetime.now(timezone.utc).isoformat(),

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,
    "development_oof_slots": 2573,
    "estimators_trained": 6,
    "serialized_models": 6,
    "feature_matrices_constructed": 6,
    "diagnostic_scores": len(scores),
    "coefficient_profiles": len(coefficients),
    "figures_generated": 2,

    "secondary_estimators_trained": True,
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
    V / "05_secondary_error_estimators_manifest.json",
    manifest
)

print(report)
