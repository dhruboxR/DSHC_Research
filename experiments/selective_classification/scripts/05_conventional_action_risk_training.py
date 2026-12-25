from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import time

import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

BASE = ROOT / "experiments/baselines"
ASSOC = ROOT / "experiments/defect_error_association"
ERROR = ROOT / "experiments/error_prediction"
WORK = ROOT / "experiments/selective_classification"

OUT = WORK / "outputs"
V = OUT / "validated"
T = OUT / "tables"
F = OUT / "figures"
P = OUT / "predictions"
C = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

META = [
    "outer_fold",
    "crossfit_fold",
    "requirementID",
    "projectID",
    "leakage_group"
]

FOLDS = {
    1: 860,
    2: 934,
    3: 779
}

EXPECTED_SUPPORT = {
    1: {"FINE": (259, 27), "PARENT": (396, 33)},
    2: {"FINE": (192, 32), "PARENT": (370, 38)},
    3: {"FINE": (101, 27), "PARENT": (210, 35)}
}

MODELS = {
    "AR01": "FINE",
    "AR02": "PARENT"
}

CHECKS, SAVED, VERIFIED = [], [], {}

START = time.perf_counter()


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


def boolean_column(series):

    values = series.astype(str).str.strip().str.lower()

    if not values.isin(["true", "false"]).all():

        raise ValueError("Invalid Boolean eligibility")

    return values.eq("true")


def save_figure(filename):

    path = F / filename

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 7 | SELECTIVE HIERARCHICAL CLASSIFICATION")
print("05 | CONVENTIONAL ACTION-RISK TRAINING")
print("=" * 72)


# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

manifest_path = (
    V / "05_conventional_action_risk_manifest.json"
)

check(
    "No completed Script 05 manifest",
    not manifest_path.exists()
)

check(
    "No subsequent Phase 7 manifests",
    not any(
        path.name[:2].isdigit()
        and int(path.name[:2]) >= 6
        for path in V.glob("*manifest.json")
    )
)

for directory in [
    BASE / "outputs/validated",
    ASSOC / "outputs/validated",
    ERROR / "outputs/validated",
    V
]:

    for path in sorted(directory.glob("*manifest.json")):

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

            if sha256(ROOT / relative) != expected:

                raise RuntimeError(
                    f"Checksum mismatch: {relative}"
                )

            if relative in VERIFIED:

                assert VERIFIED[relative] == expected

            VERIFIED[relative] = expected


release_path = FREEZE / "DSHC_v1_release_manifest.json"

release = read_json(release_path)
release_hash = sha256(release_path)

initial = read_json(
    V / "00_phase7_workspace_manifest.json"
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
    len(inventory) == 422
)

for relative, expected in inventory.items():

    assert sha256(FREEZE / relative) == expected


# ============================================================
# 2. DEVELOPMENT TRAINING AUTHORIZATION
# ============================================================

auth_path = verified_file(
    C / "04A_development_action_risk_authorization.json"
)

auth = read_json(auth_path)

approval = read_json(
    V / "04A_frozen_protocol_reconciliation_manifest.json"
)

check(
    "Explicit researcher training approval",
    auth["researcher_explicit_training_approval"]
    and approval["researcher_explicit_training_approval"]
)

check(
    "Development training authorized",
    auth["development_action_risk_training_authorized"]
    and approval["development_action_risk_training_authorized"]
)

check(
    "Frozen protocol reconciled",
    auth["frozen_specification_reconciled"]
    and auth["frozen_candidate_utility_reconciled"]
    and auth["frozen_loss_utility_reconciled"]
)

check(
    "Reserved partitions remain blocked",
    not auth["outer_test_execution_authorized"]
    and not auth["reserved_calibration_access_authorized"]
    and not auth["formal_hypothesis_testing_authorized"]
)

check(
    "Invalid evaluation practices prohibited",
    not auth["in_sample_performance_claims_allowed"]
    and not auth["in_sample_policy_selection_allowed"]
    and not auth["naive_meta_cross_validation_allowed"]
)

check(
    "Prohibited operational inputs excluded",
    not auth["gold_operational_features_allowed"]
    and not auth["phase6_in_sample_scores_as_action_risks_allowed"]
)

check(
    "Primary comparison preserved",
    auth["primary_comparison"] == ["S04", "S05"]
    and auth["primary_coverage_target"] == 0.8
)

check(
    "Approved folds",
    auth["authorized_folds"] == [1, 2, 3]
)

config = auth["frozen_action_risk_configuration"]

check(
    "Approved Ridge configuration",
    config["estimator"] == "Ridge regression"
    and config["regularization_alpha"] == 1.0
    and config["fit_intercept"]
    and config["feature_scaling"] == "StandardScaler"
    and config["prediction_clipping"]
    and config["prediction_range"] == [0.0, 1.0]
    and not config["hyperparameter_tuning"]
    and not config["primary_action_score_recalibration"]
)

check(
    "Approved support configuration",
    config["minimum_eligible_training_records"] == 50
    and config["minimum_eligible_training_components"] == 10
)

canonical = read_json(
    verified_file(
        BASE / "configs/13A_canonical_feature_contract.json"
    )
)

FEATURES = canonical["feature_columns"]["E03"]

check(
    "Exact E03 feature dimensions",
    len(FEATURES) == 155
    and len(set(FEATURES)) == 155
)

check(
    "No prohibited feature names",
    not any(
        name.startswith("gold_")
        or name.startswith("realized_")
        for name in FEATURES
    )
)

for model_id, action in MODELS.items():

    entry = auth["model_register"][model_id]

    check(
        f"Approved model: {model_id}",
        model_id in auth["authorized_models"]
        and entry["feature_set"] == "E03"
        and entry["feature_columns"] == FEATURES
        and entry["action"] == action
        and entry["target"] == f"realized_{action.lower()}_loss"
    )


# ============================================================
# 3. GUARDED DEVELOPMENT FITTING INTERFACE
# ============================================================

def fit_action_risk(
    model_id,
    fold,
    features,
    losses,
    eligibility,
    leakage_groups,
    role
):

    if role != "development_oof":

        raise PermissionError(
            "Only authorized development OOF fitting allowed"
        )

    if not auth["development_action_risk_training_authorized"]:

        raise PermissionError("Training not authorized")

    if fold not in auth["authorized_folds"]:

        raise PermissionError("Unauthorized outer fold")

    if model_id not in MODELS:

        raise PermissionError("Unauthorized model")

    if features.columns.tolist() != FEATURES:

        raise ValueError("Feature schema mismatch")

    x = features.to_numpy(dtype=float)
    y = np.asarray(losses, dtype=float)
    mask = np.asarray(eligibility, dtype=bool)
    groups = np.asarray(leakage_groups)

    if not np.isfinite(x).all():

        raise ValueError("Nonfinite features")

    if not (
        y.shape == mask.shape == groups.shape == (len(x),)
    ):

        raise ValueError("Input shape mismatch")

    if not np.isfinite(y[mask]).all():

        raise ValueError("Missing eligible action loss")

    if not np.isnan(y[~mask]).all():

        raise ValueError("Ineligible action loss must be NaN")

    if not ((y[mask] >= 0) & (y[mask] <= 1)).all():

        raise ValueError("Invalid action loss")

    if pd.isna(groups[mask]).any():

        raise ValueError("Missing leakage component")

    if any(not str(g).strip() for g in groups[mask]):

        raise ValueError("Blank leakage component")

    x_fit = x[mask]
    y_fit = y[mask]

    n = len(y_fit)
    components = len(np.unique(groups[mask]))

    if n < 50 or components < 10:

        raise RuntimeError(
            "Action estimator unavailable: insufficient support"
        )

    action = MODELS[model_id]

    bundle = {
        "model_id": model_id,
        "action": action,
        "outer_fold": fold,
        "feature_set": "E03",
        "feature_columns": FEATURES,
        "training_role": role,
        "training_records": n,
        "training_components": components,
        "scaler": None,
        "model": None,
        "constant_risk": None,
        "fit_status": None,
        "authorization_sha256": sha256(auth_path)
    }

    if np.ptp(y_fit) == 0:

        bundle["constant_risk"] = float(y_fit.mean())
        bundle["fit_status"] = "FITTED_CONSTANT_MEAN"

    else:

        scaler = StandardScaler()

        z = scaler.fit_transform(x_fit)

        model = Ridge(
            alpha=1.0,
            fit_intercept=True,
            solver="auto"
        )

        model.fit(z, y_fit)

        if not np.isfinite(model.coef_).all():

            raise RuntimeError("Nonfinite Ridge coefficients")

        if not np.isfinite(model.intercept_):

            raise RuntimeError("Nonfinite Ridge intercept")

        bundle["scaler"] = scaler
        bundle["model"] = model
        bundle["fit_status"] = "FITTED_RIDGE"

    return bundle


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

    if fold != bundle["outer_fold"]:

        raise PermissionError("Outer-fold mismatch")

    if features.columns.tolist() != bundle["feature_columns"]:

        raise ValueError("Feature schema mismatch")

    x = features.to_numpy(dtype=float)
    mask = np.asarray(eligibility, dtype=bool)

    if mask.shape != (len(x),):

        raise ValueError("Eligibility shape mismatch")

    if not np.isfinite(x).all():

        raise ValueError("Nonfinite features")

    raw = np.full(len(x), np.nan)

    if mask.any():

        if bundle["constant_risk"] is not None:

            raw[mask] = bundle["constant_risk"]

        else:

            z = bundle["scaler"].transform(x[mask])

            raw[mask] = bundle["model"].predict(z)

    if not np.isfinite(raw[mask]).all():

        raise RuntimeError("Invalid raw action risk")

    clipped = raw.copy()
    clipped[mask] = np.clip(raw[mask], 0.0, 1.0)

    return raw, clipped


# ============================================================
# 4. VALIDATE ALL DEVELOPMENT INPUTS BEFORE TRAINING
# ============================================================

training_inputs = {}

for fold, expected in FOLDS.items():

    feature_path = verified_file(
        ERROR / "outputs/validated"
        / f"fold_{fold}"
        / "01_E03_training_features.csv"
    )

    supervision_path = verified_file(
        V / f"fold_{fold}"
        / "03_action_loss_supervision.csv"
    )

    candidate_path = verified_file(
        V / f"fold_{fold}"
        / "04A_reconciled_hierarchical_candidates.csv"
    )

    features = read_csv(feature_path)
    supervision = read_csv(supervision_path)
    candidates = read_csv(candidate_path)

    check(
        f"Fold {fold}: exact feature schema",
        features.columns.tolist() == META + FEATURES
    )

    check(
        f"Fold {fold}: metadata alignment",
        features[META].equals(supervision[META])
        and features[META].equals(candidates[META])
    )

    check(
        f"Fold {fold}: development population",
        len(features) == expected
        and features["requirementID"].is_unique
        and features["outer_fold"].eq(fold).all()
    )

    check(
        f"Fold {fold}: development supervision role",
        supervision["supervision_role"]
        .eq("DEVELOPMENT_OOF_ACTION_LOSS").all()
    )

    check(
        f"Fold {fold}: candidate development role",
        candidates["candidate_role"]
        .eq("DEVELOPMENT_OOF").all()
    )

    check(
        f"Fold {fold}: finite operational features",
        np.isfinite(
            features[FEATURES].to_numpy(dtype=float)
        ).all()
    )

    groups = features["leakage_group"].to_numpy()

    for model_id, action in MODELS.items():

        lower = action.lower()

        mask = boolean_column(
            supervision[f"{lower}_eligible"]
        )

        candidate_mask = boolean_column(
            candidates[f"{lower}_eligible"]
        )

        check(
            f"Fold {fold}/{action}: matched eligibility",
            mask.equals(candidate_mask)
        )

        losses = pd.to_numeric(
            supervision[f"realized_{lower}_loss"]
            .replace("", np.nan),
            errors="raise"
        ).to_numpy(dtype=float)

        expected_records, expected_components = (
            EXPECTED_SUPPORT[fold][action]
        )

        check(
            f"Fold {fold}/{action}: expected training support",
            int(mask.sum()) == expected_records
            and len(np.unique(groups[mask])) == expected_components
        )

        check(
            f"Fold {fold}/{action}: valid loss targets",
            np.isfinite(losses[mask]).all()
            and ((losses[mask] >= 0) & (losses[mask] <= 1)).all()
            and np.isnan(losses[~mask]).all()
        )

        check(
            f"Fold {fold}/{action}: minimum support",
            expected_records >= 50
            and expected_components >= 10
        )

        training_inputs[(fold, model_id)] = {
            "metadata": features[META].copy(),
            "features": features[FEATURES].copy(),
            "losses": losses,
            "eligibility": mask.to_numpy(),
            "groups": groups,
            "feature_path": feature_path,
            "supervision_path": supervision_path,
            "candidate_path": candidate_path
        }

check(
    "Six development training datasets validated",
    len(training_inputs) == 6
)


# ============================================================
# 5. TRAIN CONVENTIONAL ACTION-RISK MODELS
# ============================================================

profiles = []
coefficients = []
scaling_profiles = []
diagnostics = []
registry = []

for (fold, model_id), data in training_inputs.items():

    action = MODELS[model_id]

    x = data["features"]
    y = data["losses"]
    mask = data["eligibility"]
    groups = data["groups"]

    x_fit = x.loc[mask].to_numpy(dtype=float)

    fit_start = time.perf_counter()

    bundle = fit_action_risk(
        model_id=model_id,
        fold=fold,
        features=x,
        losses=y,
        eligibility=mask,
        leakage_groups=groups,
        role="development_oof"
    )

    elapsed = time.perf_counter() - fit_start

    raw, scores = diagnostic_predict(
        bundle,
        x,
        mask,
        role="development_fit_diagnostic",
        fold=fold
    )

    check(
        f"{model_id}/fold {fold}: finite eligible risks",
        np.isfinite(scores[mask]).all()
        and ((scores[mask] >= 0) & (scores[mask] <= 1)).all()
    )

    check(
        f"{model_id}/fold {fold}: ineligible risks remain NaN",
        np.isnan(scores[~mask]).all()
        and np.isnan(raw[~mask]).all()
    )

    constant_mask = np.ptp(x_fit, axis=0) == 0

    if bundle["model"] is not None:

        scaler = bundle["scaler"]
        model = bundle["model"]

        check(
            f"{model_id}/fold {fold}: eligible-only scaling",
            np.allclose(
                scaler.mean_,
                x_fit.mean(axis=0),
                atol=1e-12,
                rtol=1e-12
            )
        )

        check(
            f"{model_id}/fold {fold}: frozen regularization",
            model.alpha == 1.0
            and model.fit_intercept
        )

        check(
            f"{model_id}/fold {fold}: constant coefficient validation",
            np.allclose(
                model.coef_[constant_mask],
                0,
                atol=1e-10,
                rtol=0
            )
        )

        reproduced = np.clip(
            model.predict(scaler.transform(x_fit)),
            0,
            1
        )

        check(
            f"{model_id}/fold {fold}: risk calculation reproduced",
            np.allclose(
                scores[mask],
                reproduced,
                atol=1e-12,
                rtol=0
            )
        )

        for j, feature in enumerate(FEATURES):

            coefficients.append({
                "outer_fold": fold,
                "model": model_id,
                "action": action,
                "feature": feature,
                "standardized_coefficient": float(model.coef_[j]),
                "constant_feature": bool(constant_mask[j])
            })

            scaling_profiles.append({
                "outer_fold": fold,
                "model": model_id,
                "action": action,
                "feature": feature,
                "scaler_mean": float(scaler.mean_[j]),
                "scaler_variance": float(scaler.var_[j]),
                "scaler_scale": float(scaler.scale_[j])
            })

    # Preserve exact training provenance in the bundle.

    bundle.update({
        "feature_source": str(
            data["feature_path"].relative_to(ROOT)
        ),

        "feature_source_sha256":
            sha256(data["feature_path"]),

        "supervision_source": str(
            data["supervision_path"].relative_to(ROOT)
        ),

        "supervision_source_sha256":
            sha256(data["supervision_path"]),

        "candidate_source_sha256":
            sha256(data["candidate_path"]),

        "eligible_requirement_ids":
            data["metadata"].loc[
                mask, "requirementID"
            ].tolist()
    })

    model_dir = WORK / "models" / model_id

    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = (
        model_dir / f"05_{model_id}_outer_{fold:02d}.joblib"
    )

    joblib.dump(bundle, model_path)
    SAVED.append(model_path)

    restored = joblib.load(model_path)

    _, restored_scores = diagnostic_predict(
        restored,
        x,
        mask,
        role="development_fit_diagnostic",
        fold=fold
    )

    check(
        f"{model_id}/fold {fold}: serialization reproduction",
        np.array_equal(
            scores,
            restored_scores,
            equal_nan=True
        )
    )

    # Test reserved prediction rejection without
    # reading any reserved partition data.

    for prohibited_role in [
        "calibration",
        "outer_test",
        "independent_evaluation"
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
            f"{model_id}/fold {fold}: rejected {prohibited_role}",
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
        f"{model_id}/fold {fold}: cross-fold prediction rejected",
        rejected
    )

    profiles.append({
        "outer_fold": fold,
        "model": model_id,
        "action": action,
        "feature_set": "E03",
        "features": len(FEATURES),
        "population_records": len(x),
        "eligible_records": int(mask.sum()),
        "eligible_components": len(np.unique(groups[mask])),
        "constant_features": int(constant_mask.sum()),
        "mean_training_loss": float(y[mask].mean()),
        "mean_fitted_risk": float(scores[mask].mean()),
        "fitted_risk_std": float(scores[mask].std()),
        "minimum_fitted_risk": float(scores[mask].min()),
        "maximum_fitted_risk": float(scores[mask].max()),
        "clipped_low_records": int((raw[mask] < 0).sum()),
        "clipped_high_records": int((raw[mask] > 1).sum()),
        "fit_seconds": elapsed,
        "fit_status": bundle["fit_status"],
        "independent_evaluation_eligible": False
    })

    score_frame = data["metadata"].copy()

    score_frame["model"] = model_id
    score_frame["action"] = action
    score_frame["action_eligible"] = mask

    score_frame["raw_fitted_risk"] = raw
    score_frame["estimated_action_risk"] = scores

    score_frame["score_role"] = "IN_SAMPLE_FIT_DIAGNOSTIC"

    score_frame["evaluation_eligible"] = False
    score_frame["policy_selection_eligible"] = False

    diagnostics.append(score_frame)

    registry.append({
        "outer_fold": fold,
        "model": model_id,
        "action": action,
        "feature_set": "E03",
        "features": len(FEATURES),
        "eligible_training_records": int(mask.sum()),
        "model_path": str(model_path.relative_to(ROOT)),
        "model_sha256": sha256(model_path),
        "feature_path": str(
            data["feature_path"].relative_to(ROOT)
        ),
        "feature_sha256": sha256(data["feature_path"]),
        "supervision_path": str(
            data["supervision_path"].relative_to(ROOT)
        ),
        "supervision_sha256": sha256(data["supervision_path"]),
        "candidate_sha256": sha256(data["candidate_path"]),
        "training_scope": "OUTER_DEVELOPMENT_OOF",
        "independent_evaluation_completed": False,
        "diagnostic_scores_policy_selection_eligible": False,
        "reserved_prediction_authorized": False
    })


# ============================================================
# 6. RECONCILE TRAINING OUTPUTS
# ============================================================

profiles = pd.DataFrame(profiles)
coefficients = pd.DataFrame(coefficients)
scaling_profiles = pd.DataFrame(scaling_profiles)
registry = pd.DataFrame(registry)

diagnostics = pd.concat(
    diagnostics,
    ignore_index=True
)

eligible_diagnostics = diagnostics.loc[
    diagnostics["action_eligible"]
]

check(
    "Six unique conventional models",
    len(registry) == 6
    and not registry.duplicated(
        ["outer_fold", "model"]
    ).any()
)

check(
    "All expected models fitted",
    set(registry["model"]) == {"AR01", "AR02"}
    and registry.groupby("model").size().eq(3).all()
)

check(
    "Full diagnostic population",
    len(diagnostics) == 5146
)

check(
    "Eligible diagnostic count",
    len(eligible_diagnostics) == 1528
)

check(
    "FINE diagnostic count",
    eligible_diagnostics["model"].eq("AR01").sum() == 552
)

check(
    "PARENT diagnostic count",
    eligible_diagnostics["model"].eq("AR02").sum() == 976
)

check(
    "No independent performance or policy selection claims",
    not diagnostics["evaluation_eligible"].any()
    and not diagnostics["policy_selection_eligible"].any()
)

ridge_count = int(
    profiles["fit_status"].eq("FITTED_RIDGE").sum()
)

check(
    "Coefficient profile count",
    len(coefficients) == ridge_count * len(FEATURES)
)

check(
    "Scaling profile count",
    len(scaling_profiles) == ridge_count * len(FEATURES)
)

save_csv(
    T / "05_conventional_action_risk_training_profiles.csv",
    profiles
)

save_csv(
    T / "05_conventional_action_risk_coefficients.csv",
    coefficients
)

save_csv(
    T / "05_conventional_action_risk_scaling_profiles.csv",
    scaling_profiles
)

save_csv(
    T / "05_conventional_action_risk_registry.csv",
    registry
)

save_csv(
    P / "05_in_sample_action_risk_diagnostics.csv",
    diagnostics
)


# ============================================================
# 7. TRAINING DIAGNOSTIC FIGURES
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

# Figure 1: Fitted action-risk distributions.

fig, axes = plt.subplots(
    1, 3, figsize=(12, 4)
)

for ax, fold in zip(axes, FOLDS):

    part = eligible_diagnostics.loc[
        eligible_diagnostics["outer_fold"].eq(fold)
    ]

    for action in ["FINE", "PARENT"]:

        values = part.loc[
            part["action"].eq(action),
            "estimated_action_risk"
        ]

        ax.hist(
            values,
            bins=np.linspace(0, 1, 21),
            density=True,
            alpha=0.5,
            label=action
        )

    ax.set_xlim(0, 1)
    ax.set_xlabel("Fitted action risk")
    ax.set_ylabel("Density")
    ax.set_title(f"Fold {fold}")
    ax.legend()

fig.suptitle(
    "Conventional Action-Risk Training Diagnostics"
)

save_figure(
    "05_conventional_fitted_action_risk_distributions.png"
)


# Figure 2: Clipping frequency.

plot_data = profiles.copy()

plot_data["label"] = (
    plot_data["model"]
    + "/F"
    + plot_data["outer_fold"].astype(str)
)

low_pct = (
    plot_data["clipped_low_records"]
    / plot_data["eligible_records"] * 100
)

high_pct = (
    plot_data["clipped_high_records"]
    / plot_data["eligible_records"] * 100
)

plt.figure(figsize=(9, 5))

plt.bar(
    plot_data["label"],
    low_pct,
    label="Below zero"
)

plt.bar(
    plot_data["label"],
    high_pct,
    bottom=low_pct,
    label="Above one"
)

plt.ylabel("Eligible fitted scores (%)")
plt.title("Conventional Action-Risk Clipping Frequency")
plt.legend()

save_figure(
    "05_conventional_action_risk_clipping.png"
)


# ============================================================
# 8. TRAINING CONTRACT
# ============================================================

save_json(
    C / "05_conventional_action_risk_training_contract.json",
    {
        "research_name": "DSHC",
        "research_question": "RQ3",
        "model_ids": ["AR01", "AR02"],
        "feature_set": "E03",
        "feature_columns": FEATURES,
        "primary_policy": "S04",
        "primary_comparison": ["S04", "S05"],

        "algorithm": "Ridge",
        "alpha": 1.0,
        "solver": "auto",
        "fit_intercept": True,
        "feature_scaling": "StandardScaler",

        "training_scope": "OUTER_DEVELOPMENT_OOF",
        "eligible_rows_only": True,
        "minimum_records": 50,
        "minimum_components": 10,

        "minimum_support_thresholds_empirically_validated":
            False,

        "prediction_clipping": [0.0, 1.0],
        "ineligible_predictions": "NaN",

        "hyperparameter_tuning": False,
        "recalibration": False,

        "constant_target_fallback":
            "Eligible training mean",

        "development_fitting_interface_implemented": True,

        "synthetic_estimator_module_modified": False,

        "authorization_sha256": sha256(auth_path),

        "diagnostic_scores_evaluation_eligible": False,
        "diagnostic_scores_policy_selection_eligible": False,

        "primary_coverage_target": 0.8,
        "primary_coverage_target_changed": False,

        "reserved_prediction_authorized": False,
        "formal_hypothesis_testing_authorized": False,
        "independent_evaluation_performed": False,

        "gold_operational_inputs_used": False,
        "phase6_error_scores_used": False
    }
)


# ============================================================
# 9. ARTIFACT PRESERVATION
# ============================================================

for relative, expected in VERIFIED.items():

    assert sha256(ROOT / relative) == expected

for relative, expected in inventory.items():

    assert sha256(FREEZE / relative) == expected

check(
    "Frozen release preserved",
    sha256(release_path) == release_hash
)

check(
    "Inherited artifacts preserved",
    True
)

check(
    "Two diagnostic figures generated",
    sum(path.suffix == ".png" for path in SAVED) == 2
)

save_csv(
    T / "05_conventional_action_risk_validation_checks.csv",
    CHECKS
)


# ============================================================
# 10. FINAL REPORT AND MANIFEST
# ============================================================

display = profiles[[
    "outer_fold",
    "model",
    "eligible_records",
    "mean_training_loss",
    "mean_fitted_risk",
    "clipped_low_records",
    "clipped_high_records"
]]

elapsed = time.perf_counter() - START

report = f"""
========================================================================
05 | FINAL CONVENTIONAL ACTION-RISK TRAINING SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Conventional models trained  : {len(registry)}
Ridge models                 : {ridge_count}
Constant fallback models     : {len(registry) - ridge_count}
AR01 training targets        : 552
AR02 training targets        : 976
Eligible diagnostic scores   : {len(eligible_diagnostics)}
Ineligible diagnostic slots  : {len(diagnostics) - len(eligible_diagnostics)}
Coefficient profiles         : {len(coefficients)}
Scaling profiles             : {len(scaling_profiles)}
Figures generated            : 2
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0
Execution seconds            : {elapsed:.2f}

MODEL TRAINING PROFILES
{display.round(5).to_string(index=False)}

RESEARCH STATUS
Development fitting interface: IMPLEMENTED
Conventional AR01/AR02       : TRAINED
Eligible-only scaling        : VALIDATED
Model reproduction           : VALIDATED
Reserved prediction guards   : VALIDATED
Diagnostic score role         : IN-SAMPLE ONLY
Defect-informed AR03/AR04    : PENDING
Policy selection              : NOT PERFORMED
Primary coverage target       : 80% PRESERVED
Primary hypothesis H3         : UNTESTED
Independent evaluation        : NOT PERFORMED
Formal hypothesis testing     : BLOCKED
Reserved calibration access   : BLOCKED
Outer test access             : BLOCKED
Frozen artifacts modified     : NO
"""

report_path = (
    OUT / "reports/05_conventional_action_risk_training_report.txt"
)

report_path.write_text(report)
SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 7,
    "script": "05",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,

    "conventional_models_trained": len(registry),
    "ridge_models_trained": ridge_count,

    "constant_fallback_models":
        len(registry) - ridge_count,

    "fine_training_targets": 552,
    "parent_training_targets": 976,

    "eligible_diagnostic_scores": len(eligible_diagnostics),

    "ineligible_diagnostic_slots":
        len(diagnostics) - len(eligible_diagnostics),

    "coefficient_profiles": len(coefficients),
    "scaling_profiles": len(scaling_profiles),
    "figures_generated": 2,

    "development_fitting_interface_implemented": True,
    "conventional_action_risk_training_completed": True,

    "action_risk_training_authorized": True,
    "action_risk_training_performed": True,

    "eligible_only_scaling_validated": True,
    "model_reproduction_validated": True,
    "reserved_prediction_guards_validated": True,

    "primary_comparison": ["S04", "S05"],
    "primary_coverage_target": 0.8,
    "primary_coverage_target_changed": False,

    "diagnostic_scores_policy_selection_eligible": False,
    "diagnostic_scores_evaluation_eligible": False,

    "policy_selection_performed": False,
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

save_json(manifest_path, manifest)

print(report)
