import hashlib
import json
import time

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.stats import spearmanr, kendalltau
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.cwd()

WORK = ROOT / "experiments/robustness"
OUTPUT = WORK / "outputs"

TABLES = OUTPUT / "tables"
VALIDATED = OUTPUT / "validated"
PREDICTIONS = OUTPUT / "predictions"
FIGURES = OUTPUT / "figures"

SELECTIVE = ROOT / "experiments/selective_classification"

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

MODEL_DIR = WORK / "models/action_risk"

for directory in [
    TABLES,
    VALIDATED,
    PREDICTIONS,
    FIGURES,
    MODEL_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

CONFIGURATIONS = [
    "B02",
    "R-B01",
    "R-B02",
    "R-B03"
]

MODELS = {
    "AR01": ("E03", "FINE"),
    "AR02": ("E03", "PARENT"),
    "AR03": ("E04", "FINE"),
    "AR04": ("E04", "PARENT")
}

EXPECTED_RECORDS = {
    1: 860,
    2: 934,
    3: 779
}

META = [
    "requirementID",
    "projectID",
    "leakage_group",
    "outer_fold",
    "crossfit_fold"
]

KEYS = [
    "outer_fold",
    "crossfit_fold",
    "requirementID"
]

DEFECT_FEATURE = (
    "predicted_non_conformance_probability"
)

ROLE = "IN_SAMPLE_TRAINING_DIAGNOSTIC_ONLY"

CHECKS = []
SAVED = []
VERIFIED = {}
FROZEN_HASHES = {}

START = time.perf_counter()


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


def read_csv(path):

    frame = pd.read_csv(
        path,
        dtype={
            "requirementID": str,
            "projectID": str,
            "leakage_group": str
        }
    )

    for column in [
        "outer_fold",
        "crossfit_fold"
    ]:

        if column in frame.columns:
            frame[column] = frame[column].astype(int)

    return frame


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


def as_boolean(values):

    normalized = (
        values.astype(str)
        .str.strip()
        .str.lower()
    )

    check(
        "Boolean representation valid",
        normalized.isin(
            ["true", "false", "1", "0"]
        ).all()
    )

    return normalized.isin(
        ["true", "1"]
    ).to_numpy()


def verify_manifest(path):

    check(
        f"Manifest exists: {path.name}",
        path.is_file()
    )

    manifest = json.loads(path.read_text())

    check(
        f"Manifest passed: {path.name}",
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
            f"Artifact exists: {item['path']}",
            target.is_file()
        )

        actual = sha256(target)

        check(
            f"Artifact checksum: {item['path']}",
            actual == item["sha256"]
        )

        VERIFIED[relative(target)] = actual

    return manifest


# ============================================================
# 1. VERIFY AUTHORIZATION
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 8 | ABLATION AND ROBUSTNESS EVALUATION")
print("08A | ROBUSTNESS ACTION-RISK TRAINING")
print("=" * 72)

manifest = verify_manifest(
    VALIDATED /
    "08_action_risk_protocol_manifest.json"
)

auth_path = (
    WORK / "configs" /
    "08_action_risk_authorization.json"
)

auth = json.loads(auth_path.read_text())

check(
    "Explicit researcher approval",
    auth["researcher_explicit_approval"] is True
)

check(
    "Development action-risk training authorized",
    auth["development_action_risk_training_authorized"]
    is True
)

check(
    "Manifest training authorization",
    manifest[
        "development_action_risk_training_authorized"
    ] is True
)

check(
    "Approved maximum model count",
    auth["maximum_registered_models"] == 48
)

check(
    "Approved Ridge fits",
    auth["planned_ridge_fits"] == 48
)

check(
    "Primary coverage preserved",
    auth["primary_coverage"] == 0.8
)

check(
    "Primary comparison preserved",
    auth["primary_comparison"] == ["S04", "S05"]
)

check(
    "Robustness-only authorization",
    auth["robustness_only"] is True
)

for prohibited in [
    "empirical_policy_selection_authorized",
    "independent_evaluation_authorized",
    "formal_hypothesis_testing_authorized",
    "reserved_calibration_access_authorized",
    "outer_test_access_authorized",
    "fitted_error_scores_used_as_features",
    "gold_operational_inputs"
]:

    check(
        f"Prohibited operation: {prohibited}",
        auth[prohibited] is False
    )


# ============================================================
# 2. FROZEN RELEASE VERIFICATION
# ============================================================

release_path = (
    FREEZE / "DSHC_v1_release_manifest.json"
)

release_hash = sha256(release_path)

check(
    "Frozen release checksum",
    release_hash ==
    auth["frozen_release_manifest_sha256"]
)

release = json.loads(release_path.read_text())

check(
    "Frozen artifact count",
    len(release["artifacts"]) == 422
)

for item in release["artifacts"]:

    path = FREEZE / item["path"]

    check(
        f"Frozen artifact exists: {item['path']}",
        path.is_file()
    )

    actual = sha256(path)

    check(
        f"Frozen checksum: {item['path']}",
        actual == item["sha256"]
    )

    FROZEN_HASHES[path] = actual


# ============================================================
# 3. VERIFY ORIGINAL PHASE 7 MODELS AND SOURCE
# ============================================================

source_audit = pd.read_csv(
    TABLES / "08_action_risk_source_audit.csv"
)

for row in source_audit.itertuples(index=False):

    path = ROOT / row.source

    check(
        f"Original source preserved: {path.name}",
        sha256(path) == row.sha256
    )

for prefix in ["05_", "06_"]:

    matches = list(
        (
            SELECTIVE / "outputs/validated"
        ).glob(f"{prefix}*manifest.json")
    )

    check(
        f"Original Phase 7 manifest: {prefix}",
        len(matches) == 1
    )

    verify_manifest(matches[0])

original_models = {}

for model_id in MODELS:

    prefix = (
        "05" if model_id in ["AR01", "AR02"]
        else "06"
    )

    for fold in [1, 2, 3]:

        path = (
            SELECTIVE / "models" /
            model_id /
            f"{prefix}_{model_id}_outer_{fold:02d}.joblib"
        )

        check(
            f"Original registered model: {path.name}",
            relative(path) in VERIFIED
        )

        original_models[(model_id, fold)] = path


# ============================================================
# 4. LOAD REGISTERED TRAINING PLAN
# ============================================================

plan = pd.read_csv(
    TABLES / "08_action_risk_training_plan.csv"
)

check(
    "Exactly 48 registered jobs",
    len(plan) == 48
)

check(
    "All jobs authorized",
    as_boolean(plan["training_authorized"]).all()
)

check(
    "All support requirements passed",
    as_boolean(plan["support_pass"]).all()
)

check(
    "All jobs require Ridge fitting",
    plan["planned_fit_status"].eq("RIDGE_FIT").all()
)

check(
    "Training roles restricted",
    plan["role"].eq("development_oof").all()
)

expected_jobs = {
    (configuration, fold, model)
    for configuration in CONFIGURATIONS
    for fold in [1, 2, 3]
    for model in MODELS
}

actual_jobs = set(
    plan[
        [
            "configuration",
            "outer_fold",
            "model_id"
        ]
    ].itertuples(index=False, name=None)
)

check(
    "Exact registered training jobs",
    actual_jobs == expected_jobs
)

supervision_path = (
    OUTPUT / "metrics" /
    "05_robustness_action_loss_supervision.csv"
)

losses = read_csv(supervision_path)

losses = losses.loc[
    np.isclose(losses["backoff_cost"], 0.5)
].copy()

check(
    "Primary loss supervision count",
    len(losses) == 10292
)

check(
    "Primary loss supervision uniqueness",
    not losses.duplicated(
        ["configuration"] + KEYS
    ).any()
)


# ============================================================
# 5. RECOVERED DEVELOPMENT FITTING CONTRACT
# ============================================================

# Mathematical fitting procedure matches Phase 7.
# This interface is restricted to registered Phase 8 jobs.


def fit_action_risk(
    job,
    features,
    losses,
    eligibility,
    leakage_groups,
    role
):

    if role != "development_oof":
        raise PermissionError("Unauthorized fitting role")

    if not auth[
        "development_action_risk_training_authorized"
    ]:
        raise PermissionError("Training not authorized")

    identity = (
        job.configuration,
        int(job.outer_fold),
        job.model_id
    )

    if identity not in expected_jobs:
        raise PermissionError("Unregistered training job")

    x = features.to_numpy(dtype=float)

    y = np.asarray(losses, dtype=float)

    mask = np.asarray(eligibility, dtype=bool)

    groups = np.asarray(leakage_groups)

    if any(
        name.startswith("gold_")
        or name.startswith("realized_")
        for name in features.columns
    ):
        raise ValueError("Prohibited operational feature")

    if not np.isfinite(x).all():
        raise ValueError("Nonfinite features")

    if y.shape != (len(x),):
        raise ValueError("Loss shape mismatch")

    if mask.shape != (len(x),):
        raise ValueError("Eligibility shape mismatch")

    if groups.shape != (len(x),):
        raise ValueError("Component shape mismatch")

    if not np.isfinite(y[mask]).all():
        raise ValueError("Invalid eligible losses")

    if not np.isnan(y[~mask]).all():
        raise ValueError("Invalid ineligible losses")

    if not ((y[mask] >= 0) & (y[mask] <= 1)).all():
        raise ValueError("Loss outside permitted range")

    if pd.isna(groups[mask]).any():
        raise ValueError("Missing leakage components")

    if any(not str(g).strip() for g in groups[mask]):
        raise ValueError("Blank leakage component")

    x_fit = x[mask]
    y_fit = y[mask]

    components = len(np.unique(groups[mask]))

    if len(y_fit) < 50 or components < 10:
        raise RuntimeError("Insufficient training support")

    if np.ptp(y_fit) == 0:
        raise RuntimeError(
            "Unexpected constant supervision"
        )

    scaler = StandardScaler()

    z = scaler.fit_transform(x_fit)

    model = Ridge(
        alpha=1.0,
        fit_intercept=True,
        solver="auto"
    )

    model.fit(z, y_fit)

    if not np.isfinite(model.coef_).all():
        raise RuntimeError("Invalid coefficients")

    if not np.isfinite(model.intercept_):
        raise RuntimeError("Invalid intercept")

    return {
        "configuration": job.configuration,
        "model_id": job.model_id,
        "outer_fold": int(job.outer_fold),
        "action": job.action,
        "feature_columns": features.columns.tolist(),
        "scaler": scaler,
        "model": model,
        "constant_risk": None,
        "fit_status": "FITTED_RIDGE",
        "eligible_records": int(mask.sum()),
        "eligible_components": int(components),
        "score_role": ROLE,
        "independent_prediction_authorized": False
    }


def diagnostic_predict(
    bundle,
    features,
    eligibility,
    role,
    fold
):

    if role != "development_fit_diagnostic":
        raise PermissionError(
            "Independent prediction not authorized"
        )

    if int(fold) != int(bundle["outer_fold"]):
        raise PermissionError("Outer-fold mismatch")

    if (
        features.columns.tolist()
        != bundle["feature_columns"]
    ):
        raise ValueError("Feature schema mismatch")

    x = features.to_numpy(dtype=float)

    mask = np.asarray(eligibility, dtype=bool)

    if mask.shape != (len(x),):
        raise ValueError("Eligibility shape mismatch")

    if not np.isfinite(x).all():
        raise ValueError("Nonfinite feature values")

    raw = np.full(
        len(x),
        np.nan,
        dtype=float
    )

    if mask.any():

        if bundle["constant_risk"] is not None:

            raw[mask] = bundle["constant_risk"]

        else:

            z = bundle["scaler"].transform(x[mask])

            raw[mask] = bundle["model"].predict(z)

    if not np.isfinite(raw[mask]).all():
        raise RuntimeError("Invalid raw action risk")

    clipped = raw.copy()

    clipped[mask] = np.clip(
        raw[mask], 0, 1
    )

    return raw, clipped


# ============================================================
# 6. COMPLETE PREFLIGHT BEFORE FITTING
# ============================================================

prepared = []

for job in plan.itertuples(index=False):

    configuration = job.configuration
    fold = int(job.outer_fold)
    model_id = job.model_id

    prefix = (
        f"{configuration}/{fold}/{model_id}"
    )

    estimator, action = MODELS[model_id]

    check(
        f"{prefix}: registered action and feature set",
        job.action == action
        and job.feature_estimator == estimator
    )

    feature_path = ROOT / job.feature_source

    check(
        f"{prefix}: feature checksum",
        sha256(feature_path) == job.feature_sha256
    )

    check(
        f"{prefix}: supervision checksum",
        ROOT / job.supervision_source == supervision_path
        and sha256(supervision_path)
        == job.supervision_sha256
    )

    check(
        f"{prefix}: primary backoff cost",
        float(job.backoff_cost) == 0.5
    )

    frame = read_csv(feature_path)

    frame = frame.sort_values(
        KEYS
    ).reset_index(drop=True)

    check(
        f"{prefix}: correct population",
        len(frame) == EXPECTED_RECORDS[fold]
        and frame["outer_fold"].eq(fold).all()
    )

    check(
        f"{prefix}: unique population keys",
        not frame.duplicated(KEYS).any()
    )

    cols = [
        name for name in frame.columns
        if name not in META
    ]

    x = frame[cols].copy()

    check(
        f"{prefix}: expected feature dimensions",
        len(cols) == job.feature_dimensions
    )

    check(
        f"{prefix}: correct defect feature availability",
        (DEFECT_FEATURE in cols)
        == (estimator == "E04")
    )

    check(
        f"{prefix}: finite features",
        np.isfinite(x.to_numpy(dtype=float)).all()
    )

    check(
        f"{prefix}: no prohibited features",
        not any(
            name.startswith("gold_")
            or name.startswith("realized_")
            for name in cols
        )
    )

    action_key = action.lower()

    subset = losses.loc[
        losses["configuration"].eq(configuration)
        & losses["outer_fold"].eq(fold)
    ]

    aligned = frame[META].merge(
        subset[
            KEYS + [
                f"{action_key}_eligible",
                f"{action_key}_loss"
            ]
        ],
        on=KEYS,
        how="left",
        validate="one_to_one",
        indicator=True
    )

    check(
        f"{prefix}: supervision alignment",
        aligned["_merge"].eq("both").all()
        and aligned[KEYS].equals(frame[KEYS])
    )

    mask = as_boolean(
        aligned[f"{action_key}_eligible"]
    )

    y = aligned[
        f"{action_key}_loss"
    ].to_numpy(dtype=float)

    groups = frame[
        "leakage_group"
    ].to_numpy()

    check(
        f"{prefix}: eligible target count",
        int(mask.sum()) == job.eligible_records
    )

    check(
        f"{prefix}: matched leakage components",
        len(np.unique(groups[mask]))
        == job.eligible_components
    )

    check(
        f"{prefix}: target validity",
        np.isfinite(y[mask]).all()
        and ((y[mask] >= 0) & (y[mask] <= 1)).all()
        and np.isnan(y[~mask]).all()
    )

    check(
        f"{prefix}: nonconstant supervision",
        np.ptp(y[mask]) > 0
    )

    prepared.append(
        (job, frame, x, y, mask, groups)
    )

check(
    "All registered jobs prepared",
    len(prepared) == 48
)

print("PREFLIGHT PASSED")
print("Approved Ridge model fits: 48")


# ============================================================
# 7. TRAIN AND REPRODUCE MODELS
# ============================================================

profiles = []
coefficients = []
scaling_profiles = []
score_frames = []
registry = []
reproductions = []

results = {}
executed_fits = 0

for job, frame, x, y, mask, groups in prepared:

    configuration = job.configuration
    fold = int(job.outer_fold)
    model_id = job.model_id

    prefix = (
        f"{configuration}/{fold}/{model_id}"
    )

    check(
        "Approved fit ceiling not exceeded",
        executed_fits < 48
    )

    fit_start = time.perf_counter()

    bundle = fit_action_risk(
        job=job,
        features=x,
        losses=y,
        eligibility=mask,
        leakage_groups=groups,
        role="development_oof"
    )

    executed_fits += 1

    fit_seconds = time.perf_counter() - fit_start

    raw, scores = diagnostic_predict(
        bundle,
        x,
        mask,
        role="development_fit_diagnostic",
        fold=fold
    )

    check(
        f"{prefix}: valid diagnostic risk",
        np.isfinite(raw[mask]).all()
        and ((scores[mask] >= 0) & (scores[mask] <= 1)).all()
        and np.isnan(raw[~mask]).all()
        and np.isnan(scores[~mask]).all()
    )

    scaler = bundle["scaler"]
    model = bundle["model"]

    x_fit = x.to_numpy(dtype=float)[mask]

    constant = np.ptp(
        x_fit, axis=0
    ) == 0

    check(
        f"{prefix}: eligible-only scaler means",
        np.allclose(
            scaler.mean_,
            x_fit.mean(axis=0),
            atol=1e-12,
            rtol=1e-12
        )
    )

    check(
        f"{prefix}: constant feature coefficients",
        np.allclose(
            model.coef_[constant],
            0,
            atol=1e-10,
            rtol=0
        )
    )

    # Reproduce original B02 models on identical inputs.

    if configuration == "B02":

        original_path = original_models[
            (model_id, fold)
        ]

        original = joblib.load(original_path)

        old_raw, old_scores = diagnostic_predict(
            original,
            x,
            mask,
            role="development_fit_diagnostic",
            fold=fold
        )

        raw_difference = float(
            np.max(
                np.abs(raw[mask] - old_raw[mask])
            )
        )

        clipped_difference = float(
            np.max(
                np.abs(scores[mask] - old_scores[mask])
            )
        )

        check(
            f"{prefix}: original raw risks reproduced",
            raw_difference <= 1e-8
        )

        check(
            f"{prefix}: original clipped risks reproduced",
            clipped_difference <= 1e-8
        )

        reproductions.append({
            "model_id": model_id,
            "outer_fold": fold,
            "eligible_records": int(mask.sum()),
            "maximum_raw_difference": raw_difference,
            "maximum_clipped_difference":
                clipped_difference,
            "reproduced": True
        })

        print(
            f"{prefix} reproduction: "
            f"{clipped_difference:.3e}"
        )

    # Save and reproduce trained estimator.

    directory = (
        MODEL_DIR / configuration / model_id
    )

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = (
        directory /
        f"08A_{model_id}_outer_{fold:02d}.joblib"
    )

    joblib.dump(bundle, model_path)

    SAVED.append(model_path)

    restored = joblib.load(model_path)

    restored_raw, restored_scores = (
        diagnostic_predict(
            restored,
            x,
            mask,
            role="development_fit_diagnostic",
            fold=fold
        )
    )

    check(
        f"{prefix}: serialization reproduced",
        np.array_equal(
            raw,
            restored_raw,
            equal_nan=True
        )
        and np.array_equal(
            scores,
            restored_scores,
            equal_nan=True
        )
    )

    for prohibited_role in [
        "outer_test",
        "reserved_calibration"
    ]:

        rejected = False

        try:

            diagnostic_predict(
                restored,
                x,
                mask,
                role=prohibited_role,
                fold=fold
            )

        except PermissionError:

            rejected = True

        check(
            f"{prefix}: {prohibited_role} rejected",
            rejected
        )

    rejected = False

    try:

        diagnostic_predict(
            restored,
            x,
            mask,
            role="development_fit_diagnostic",
            fold=fold + 1
        )

    except PermissionError:

        rejected = True

    check(
        f"{prefix}: cross-fold prediction rejected",
        rejected
    )

    eligible_records = int(mask.sum())

    clipped_low = int(
        (raw[mask] < 0).sum()
    )

    clipped_high = int(
        (raw[mask] > 1).sum()
    )

    profiles.append({

        "configuration": configuration,

        "outer_fold": fold,

        "model_id": model_id,

        "action": job.action,

        "features": x.shape[1],

        "population_records": len(x),

        "eligible_records": eligible_records,

        "eligible_components":
            bundle["eligible_components"],

        "mean_training_loss":
            float(y[mask].mean()),

        "mean_fitted_risk":
            float(scores[mask].mean()),

        "clipped_low_records": clipped_low,

        "clipped_high_records": clipped_high,

        "clipping_rate": (
            (clipped_low + clipped_high)
            / eligible_records
        ),

        "fit_seconds": fit_seconds

    })

    for index, name in enumerate(x.columns):

        coefficients.append({
            "configuration": configuration,
            "outer_fold": fold,
            "model_id": model_id,
            "feature": name,
            "standardized_coefficient":
                float(model.coef_[index])
        })

        scaling_profiles.append({
            "configuration": configuration,
            "outer_fold": fold,
            "model_id": model_id,
            "feature": name,
            "training_mean":
                float(scaler.mean_[index]),
            "training_scale":
                float(scaler.scale_[index])
        })

    score_frame = frame[META].copy()

    score_frame["configuration"] = configuration
    score_frame["model_id"] = model_id
    score_frame["action"] = job.action
    score_frame["eligible"] = mask
    score_frame["raw_risk"] = raw
    score_frame["predicted_action_risk"] = scores
    score_frame["score_role"] = ROLE

    score_frame["operational_policy_eligible"] = False

    score_frames.append(score_frame)

    registry.append({
        "configuration": configuration,
        "outer_fold": fold,
        "model_id": model_id,
        "action": job.action,
        "model_path": relative(model_path),
        "sha256": sha256(model_path),
        "fit_status": bundle["fit_status"],
        "independent_prediction_authorized": False
    })

    results[
        (configuration, fold, model_id)
    ] = {
        "keys": frame[KEYS].copy(),
        "mask": mask,
        "losses": y,
        "scores": scores,
        "raw": raw,
        "bundle": bundle
    }


# ============================================================
# 8. MATCHED RISK COMPARISONS
# ============================================================

comparisons = []

for configuration in CONFIGURATIONS:

    for fold in [1, 2, 3]:

        for conventional, informed, action in [

            ("AR01", "AR03", "FINE"),

            ("AR02", "AR04", "PARENT")

        ]:

            base = results[
                (configuration, fold, conventional)
            ]

            defect = results[
                (configuration, fold, informed)
            ]

            prefix = (
                f"{configuration}/{fold}/{action}"
            )

            check(
                f"{prefix}: matched requirement keys",
                base["keys"].equals(defect["keys"])
            )

            check(
                f"{prefix}: matched eligibility",
                np.array_equal(
                    base["mask"], defect["mask"]
                )
            )

            check(
                f"{prefix}: matched loss supervision",
                np.array_equal(
                    base["losses"],
                    defect["losses"],
                    equal_nan=True
                )
            )

            base_bundle = base["bundle"]
            defect_bundle = defect["bundle"]

            n_features = len(
                base_bundle["feature_columns"]
            )

            check(
                f"{prefix}: matched feature order",
                defect_bundle["feature_columns"]
                == base_bundle["feature_columns"]
                + [DEFECT_FEATURE]
            )

            check(
                f"{prefix}: matched feature scaling",
                np.allclose(
                    base_bundle["scaler"].mean_,
                    defect_bundle["scaler"].mean_[:n_features],
                    atol=1e-12,
                    rtol=1e-12
                )
                and np.allclose(
                    base_bundle["scaler"].scale_,
                    defect_bundle["scaler"].scale_[:n_features],
                    atol=1e-12,
                    rtol=1e-12
                )
            )

            mask = base["mask"]

            a = base["scores"][mask]
            b = defect["scores"][mask]

            change = np.abs(a - b)

            coefficient = float(
                defect_bundle["model"].coef_[-1]
            )

            # Ranking correlations undefined for constant risks.

            if np.ptp(a) == 0 or np.ptp(b) == 0:

                spearman = np.nan
                kendall = np.nan

            else:

                spearman = float(
                    spearmanr(a, b).statistic
                )

                kendall = float(
                    kendalltau(a, b).statistic
                )

            ids = (
                base["keys"]
                .loc[mask, "requirementID"]
                .astype(str)
                .to_numpy()
            )

            # Retain 80% of eligible action rows for ranking
            # diagnostics, not 80% of all requirements.

            budget = int(
                np.ceil(0.8 * len(a))
            )

            selected_a = set(
                np.lexsort((ids, a))[:budget]
            )

            selected_b = set(
                np.lexsort((ids, b))[:budget]
            )

            overlap = (
                len(selected_a & selected_b)
                / budget
            )

            comparisons.append({

                "configuration": configuration,

                "outer_fold": fold,

                "action": action,

                "eligible_records": len(a),

                "defect_coefficient": coefficient,

                "mean_absolute_risk_change":
                    float(change.mean()),

                "maximum_absolute_risk_change":
                    float(change.max()),

                "spearman_correlation": spearman,

                "kendall_correlation": kendall,

                "ranking_overlap_80_eligible":
                    overlap

            })


# ============================================================
# 9. AGGREGATE DIAGNOSTICS
# ============================================================

scores = pd.concat(
    score_frames,
    ignore_index=True
)

comparison = pd.DataFrame(comparisons)

profile = pd.DataFrame(profiles)

reproduction = pd.DataFrame(reproductions)

check(
    "All 48 fits executed",
    executed_fits == 48
)

check(
    "All original B02 models reproduced",
    len(reproduction) == 12
    and reproduction["reproduced"].all()
)

check(
    "Diagnostic score population",
    len(scores) == 41168
)

check(
    "Unique diagnostic score keys",
    not scores.duplicated(
        ["configuration", "model_id"] + KEYS
    ).any()
)

check(
    "Eligible diagnostic score count",
    int(scores["eligible"].sum()) == 27310
)

check(
    "Ineligible diagnostic score count",
    int((~scores["eligible"]).sum()) == 13858
)

check(
    "Matched comparison count",
    len(comparison) == 24
)

check(
    "All scores restricted to diagnostics",
    scores["score_role"].eq(ROLE).all()
    and not scores["operational_policy_eligible"].any()
)

summary = comparison.groupby(
    ["configuration", "action"],
    sort=False
).agg(

    mean_defect_coefficient=(
        "defect_coefficient", "mean"
    ),

    mean_absolute_risk_change=(
        "mean_absolute_risk_change", "mean"
    ),

    mean_spearman=(
        "spearman_correlation", "mean"
    ),

    mean_ranking_overlap=(
        "ranking_overlap_80_eligible", "mean"
    )

).reset_index()

summary["positive_coefficients"] = [

    int(
        (
            comparison.loc[
                comparison["configuration"].eq(row.configuration)
                & comparison["action"].eq(row.action),
                "defect_coefficient"
            ] > 0
        ).sum()
    )

    for row in summary.itertuples(index=False)
]


# ============================================================
# 10. SAVE TRAINING ARTIFACTS
# ============================================================

save_csv(
    profiles,
    TABLES / "08A_action_risk_training_profiles.csv"
)

save_csv(
    coefficients,
    TABLES / "08A_action_risk_coefficients.csv"
)

save_csv(
    scaling_profiles,
    TABLES / "08A_action_risk_scaling_profiles.csv"
)

save_csv(
    reproductions,
    TABLES / "08A_B02_action_risk_reproduction.csv"
)

save_csv(
    registry,
    TABLES / "08A_action_risk_model_registry.csv"
)

save_csv(
    comparison,
    TABLES / "08A_matched_action_risk_diagnostics.csv"
)

save_csv(
    summary,
    TABLES / "08A_action_risk_robustness_summary.csv"
)

save_csv(
    scores,
    PREDICTIONS /
    "08A_robustness_action_risk_diagnostic_scores.csv"
)


# ============================================================
# 11. GENERATE FIGURES
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

colors = {
    "FINE": "#2563EB",
    "PARENT": "#D97706"
}

positions = np.arange(
    len(CONFIGURATIONS)
)

width = 0.34

# Figure 1: defect coefficients.

fig, ax = plt.subplots(
    figsize=(9, 5)
)

for index, action in enumerate(
    ["FINE", "PARENT"]
):

    values = (
        summary.loc[
            summary["action"].eq(action)
        ]
        .set_index("configuration")
        .reindex(CONFIGURATIONS)
    )

    ax.bar(
        positions + (index - 0.5) * width,
        values["mean_defect_coefficient"],
        width=width,
        label=action,
        color=colors[action]
    )

ax.axhline(0, color="black", linewidth=0.8)

ax.set_xticks(positions, CONFIGURATIONS)

ax.set_ylabel("Mean standardized coefficient")

ax.set_title(
    "Defect coefficient across classifier configurations"
)

ax.legend()

fig.tight_layout()

path = (
    FIGURES /
    "08A_action_risk_defect_coefficients.png"
)

fig.savefig(path, dpi=300, bbox_inches="tight")

plt.close(fig)

SAVED.append(path)


# Figure 2: risk score changes.

fig, ax = plt.subplots(
    figsize=(9, 5)
)

for index, action in enumerate(
    ["FINE", "PARENT"]
):

    values = (
        summary.loc[
            summary["action"].eq(action)
        ]
        .set_index("configuration")
        .reindex(CONFIGURATIONS)
    )

    ax.bar(
        positions + (index - 0.5) * width,
        values["mean_absolute_risk_change"],
        width=width,
        color=colors[action],
        label=action
    )

ax.set_xticks(positions, CONFIGURATIONS)

ax.set_ylabel("Mean absolute fitted risk change")

ax.set_title(
    "Conventional versus defect-informed action risk"
)

ax.legend()

fig.tight_layout()

path = (
    FIGURES /
    "08A_matched_action_risk_changes.png"
)

fig.savefig(path, dpi=300, bbox_inches="tight")

plt.close(fig)

SAVED.append(path)


# Figure 3: eligible-row ranking agreement.

fig, ax = plt.subplots(
    figsize=(9, 5)
)

for action in ["FINE", "PARENT"]:

    values = (
        summary.loc[
            summary["action"].eq(action)
        ]
        .set_index("configuration")
        .reindex(CONFIGURATIONS)
    )

    ax.plot(
        positions,
        100 * values["mean_ranking_overlap"],
        marker="o",
        linewidth=2,
        color=colors[action],
        label=action
    )

ax.set_xticks(positions, CONFIGURATIONS)

ax.set_ylim(0, 101)

ax.set_ylabel("Ranking overlap (%)")

ax.set_title(
    "Ranking agreement at 80% of eligible action rows"
)

ax.legend()

ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

path = (
    FIGURES /
    "08A_action_risk_ranking_agreement.png"
)

fig.savefig(path, dpi=300, bbox_inches="tight")

plt.close(fig)

SAVED.append(path)


# ============================================================
# 12. FINAL ARTIFACT PRESERVATION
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
    "Frozen release manifest preserved",
    sha256(release_path) == release_hash
)

save_csv(
    CHECKS,
    TABLES / "08A_action_risk_validation_checks.csv"
)

elapsed = time.perf_counter() - START

save_json({

    "script": "08A_robustness_action_risk_training",

    "all_validation_checks_passed": True,

    "training_completed": True,

    "registered_models": 48,

    "trained_models": executed_fits,

    "original_B02_models_reproduced":
        len(reproduction),

    "eligible_diagnostic_scores": 27310,

    "ineligible_diagnostic_slots": 13858,

    "matched_comparisons": 24,

    "score_role": ROLE,

    "independent_evaluation_performed": False,

    "empirical_policy_selection_performed": False,

    "primary_hypotheses_tested": False,

    "frozen_artifacts_verified": 422,

    "frozen_artifacts_modified": False,

    "validation_checks": len(CHECKS),

    "execution_seconds": elapsed,

    "exported_artifacts": [
        {
            "path": relative(path),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]

}, VALIDATED /
   "08A_robustness_action_risk_manifest.json")


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("08A | FINAL ROBUSTNESS ACTION-RISK SUMMARY")
print("=" * 72)

print(
    f"Inherited artifacts verified : {len(VERIFIED)}"
)

print("Frozen artifacts verified    : 422")
print("Classifier configurations    : 4")
print(f"Ridge models trained         : {executed_fits}")
print(f"Serialized models            : {len(registry)}")
print("Original B02 reproductions   : 12/12")

print(
    "Maximum B02 raw difference   : "
    f"{reproduction['maximum_raw_difference'].max():.3e}"
)

print(
    "Maximum B02 risk difference  : "
    f"{reproduction['maximum_clipped_difference'].max():.3e}"
)

print("Eligible diagnostic scores   : 27310")
print("Ineligible diagnostic slots  : 13858")

print(
    f"Coefficient profiles         : {len(coefficients)}"
)

print(
    f"Scaling profiles             : {len(scaling_profiles)}"
)

print("Matched comparisons          : 24")
print("Figures generated            : 3")

print(
    f"Execution seconds            : {elapsed:.2f}"
)

print(
    f"Validation checks            : {len(CHECKS)}"
)

print("Failed validation checks     : 0")

print("\nMATCHED ACTION-RISK DIAGNOSTICS")

print(
    summary.round(6).to_string(index=False)
)

print("\nRESEARCH STATUS")

print("Robustness action-risk training: COMPLETED")
print("Original B02 action-risk models: REPRODUCED")
print("Matched feature scaling        : VALIDATED")
print("Matched action availability    : PRESERVED")
print("Diagnostic score role          : IN-SAMPLE ONLY")
print("Independent improvement        : NOT ESTABLISHED")
print("Empirical policy selection     : BLOCKED")
print("Primary classifier             : B02 PRESERVED")
print("Primary comparison             : S04 VS S05 PRESERVED")
print("Primary coverage target        : 80% PRESERVED")
print("Primary hypotheses H1/H2/H3     : UNTESTED")
print("Formal hypothesis testing      : BLOCKED")
print("Reserved calibration access    : BLOCKED")
print("Outer test access               : BLOCKED")
print("Frozen artifacts modified      : NO")

print("\n" + "=" * 72)
print("08A | ROBUSTNESS ACTION-RISK TRAINING COMPLETED")
print("=" * 72)
