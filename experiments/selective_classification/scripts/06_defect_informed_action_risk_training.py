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
    "outer_fold", "crossfit_fold",
    "requirementID", "projectID", "leakage_group"
]

FOLDS = {1: 860, 2: 934, 3: 779}

MODELS = {
    "AR03": ("FINE", "AR01"),
    "AR04": ("PARENT", "AR02")
}

DEFECT = "predicted_non_conformance_probability"

EXPECTED = {
    1: {"FINE": (259, 27), "PARENT": (396, 33)},
    2: {"FINE": (192, 32), "PARENT": (370, 38)},
    3: {"FINE": (101, 27), "PARENT": (210, 35)}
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
            data, indent=2,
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
    values = series.astype(str).str.lower()

    if not values.isin(["true", "false"]).all():
        raise ValueError("Invalid Boolean field")

    return values.eq("true")


def save_figure(filename):
    path = F / filename

    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 7 | SELECTIVE HIERARCHICAL CLASSIFICATION")
print("06 | DEFECT-INFORMED ACTION-RISK TRAINING")
print("=" * 72)


# ============================================================
# 1. ARTIFACT INTEGRITY
# ============================================================

manifest_path = (
    V / "06_defect_informed_action_risk_manifest.json"
)

check(
    "No completed Script 06 manifest",
    not manifest_path.exists()
)

check(
    "No subsequent Phase 7 manifests",
    not any(
        p.name[:2].isdigit()
        and int(p.name[:2]) >= 7
        for p in V.glob("*manifest.json")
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

check("Frozen artifact count", len(inventory) == 422)

for relative, expected in inventory.items():
    assert sha256(FREEZE / relative) == expected


# ============================================================
# 2. AUTHORIZATION AND MODEL CONFIGURATION
# ============================================================

auth_path = verified_file(
    C / "04A_development_action_risk_authorization.json"
)

auth = read_json(auth_path)

approval = read_json(
    V / "04A_frozen_protocol_reconciliation_manifest.json"
)

previous = read_json(
    V / "05_conventional_action_risk_manifest.json"
)

check(
    "Explicit development authorization",
    auth["researcher_explicit_training_approval"]
    and auth["development_action_risk_training_authorized"]
    and approval["researcher_explicit_training_approval"]
    and approval["development_action_risk_training_authorized"]
)

check(
    "Conventional training completed",
    previous["conventional_action_risk_training_completed"]
    and previous["conventional_models_trained"] == 6
    and previous["model_reproduction_validated"]
)

check(
    "Frozen protocols reconciled",
    auth["frozen_specification_reconciled"]
    and auth["frozen_candidate_utility_reconciled"]
    and auth["frozen_loss_utility_reconciled"]
)

check(
    "Reserved evaluation prohibited",
    not auth["reserved_calibration_access_authorized"]
    and not auth["outer_test_execution_authorized"]
    and not auth["formal_hypothesis_testing_authorized"]
)

check(
    "Invalid evaluation practices prohibited",
    not auth["in_sample_performance_claims_allowed"]
    and not auth["in_sample_policy_selection_allowed"]
    and not auth["naive_meta_cross_validation_allowed"]
)

check(
    "Prohibited features excluded",
    not auth["gold_operational_features_allowed"]
    and not auth["phase6_in_sample_scores_as_action_risks_allowed"]
)

check(
    "Primary comparison preserved",
    auth["primary_comparison"] == ["S04", "S05"]
    and auth["primary_coverage_target"] == 0.8
    and auth["authorized_folds"] == [1, 2, 3]
)

config = auth["frozen_action_risk_configuration"]

check(
    "Frozen Ridge settings",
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
    "Frozen support requirements",
    config["minimum_eligible_training_records"] == 50
    and config["minimum_eligible_training_components"] == 10
)

canonical = read_json(
    verified_file(
        BASE / "configs/13A_canonical_feature_contract.json"
    )
)

E03 = canonical["feature_columns"]["E03"]
E04 = canonical["feature_columns"]["E04"]

check(
    "Matched feature configuration",
    len(E03) == 155
    and len(E04) == 156
    and E04 == E03 + [DEFECT]
    and len(set(E04)) == 156
)

check(
    "No prohibited operational features",
    not any(
        name.startswith("gold_")
        or name.startswith("realized_")
        for name in E04
    )
)

for model_id, (action, reference) in MODELS.items():

    entry = auth["model_register"][model_id]

    check(
        f"Authorized configuration: {model_id}",
        model_id in auth["authorized_models"]
        and entry["feature_set"] == "E04"
        and entry["feature_columns"] == E04
        and entry["action"] == action
        and entry["target"] == f"realized_{action.lower()}_loss"
    )


# ============================================================
# 3. LOAD CONVENTIONAL REFERENCE EVIDENCE
# ============================================================

reference_registry = read_csv(
    verified_file(
        T / "05_conventional_action_risk_registry.csv"
    )
)

reference_scores = read_csv(
    verified_file(
        P / "05_in_sample_action_risk_diagnostics.csv"
    )
)

check(
    "Six conventional reference models",
    len(reference_registry) == 6
    and not reference_registry.duplicated(
        ["outer_fold", "model"]
    ).any()
    and set(reference_registry["model"]) == {"AR01", "AR02"}
)

check(
    "Conventional diagnostic population",
    len(reference_scores) == 5146
    and reference_scores["score_role"]
        .eq("IN_SAMPLE_FIT_DIAGNOSTIC").all()
)

check(
    "Conventional scores excluded from policy selection",
    not boolean_column(
        reference_scores["evaluation_eligible"]
    ).any()
    and not boolean_column(
        reference_scores["policy_selection_eligible"]
    ).any()
)


# ============================================================
# 4. GUARDED FITTING AND DIAGNOSTIC INTERFACE
# ============================================================

def fit_action_risk(model_id, fold, x, y, mask, groups, role):

    if role != "development_oof":
        raise PermissionError("Unauthorized fitting role")

    if not auth["development_action_risk_training_authorized"]:
        raise PermissionError("Training not authorized")

    if model_id not in MODELS or fold not in FOLDS:
        raise PermissionError("Unauthorized configuration")

    if x.columns.tolist() != E04:
        raise ValueError("Feature schema mismatch")

    values = x.to_numpy(dtype=float)

    if mask.dtype != bool:
        raise ValueError("Invalid eligibility mask")

    if not (
        y.shape == mask.shape == groups.shape == (len(x),)
    ):
        raise ValueError("Input shape mismatch")

    if not np.isfinite(values).all():
        raise ValueError("Nonfinite operational features")

    if not np.isfinite(y[mask]).all():
        raise ValueError("Missing eligible action loss")

    if not np.isnan(y[~mask]).all():
        raise ValueError("Ineligible losses must be NaN")

    if not ((y[mask] >= 0) & (y[mask] <= 1)).all():
        raise ValueError("Action loss outside [0, 1]")

    if pd.isna(groups[mask]).any():
        raise ValueError("Missing leakage component")

    if any(not str(g).strip() for g in groups[mask]):
        raise ValueError("Blank leakage component")

    x_fit = values[mask]
    y_fit = y[mask]

    n = len(y_fit)
    components = len(np.unique(groups[mask]))

    if n < 50 or components < 10:
        raise RuntimeError(
            "Action estimator unavailable: insufficient support"
        )

    action, reference = MODELS[model_id]

    bundle = {
        "model_id": model_id,
        "action": action,
        "outer_fold": fold,
        "feature_set": "E04",
        "feature_columns": E04,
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


def diagnostic_predict(bundle, x, mask, role, fold):

    if role != "development_fit_diagnostic":
        raise PermissionError("Unauthorized prediction role")

    if fold != bundle["outer_fold"]:
        raise PermissionError("Outer-fold mismatch")

    if x.columns.tolist() != bundle["feature_columns"]:
        raise ValueError("Feature schema mismatch")

    values = x.to_numpy(dtype=float)

    if mask.dtype != bool or mask.shape != (len(x),):
        raise ValueError("Invalid eligibility mask")

    if not np.isfinite(values).all():
        raise ValueError("Nonfinite operational features")

    raw = np.full(len(x), np.nan)

    if mask.any():

        if bundle["constant_risk"] is not None:
            raw[mask] = bundle["constant_risk"]

        else:
            z = bundle["scaler"].transform(values[mask])
            raw[mask] = bundle["model"].predict(z)

    if not np.isfinite(raw[mask]).all():
        raise RuntimeError("Nonfinite fitted action risk")

    clipped = raw.copy()
    clipped[mask] = np.clip(raw[mask], 0, 1)

    return raw, clipped


# ============================================================
# 5. VALIDATE MATCHED DEVELOPMENT INPUTS
# ============================================================

training_inputs = {}

for fold, expected in FOLDS.items():

    feature_path = verified_file(
        ERROR / "outputs/validated"
        / f"fold_{fold}"
        / "01_E04_training_features.csv"
    )

    reference_path = verified_file(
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

    x04 = read_csv(feature_path)
    x03 = read_csv(reference_path)
    supervision = read_csv(supervision_path)
    candidates = read_csv(candidate_path)

    check(
        f"Fold {fold}: exact schemas",
        x04.columns.tolist() == META + E04
        and x03.columns.tolist() == META + E03
    )

    check(
        f"Fold {fold}: aligned populations",
        len(x04) == expected
        and x04["requirementID"].is_unique
        and x04["outer_fold"].eq(fold).all()
        and x04[META].equals(x03[META])
        and x04[META].equals(supervision[META])
        and x04[META].equals(candidates[META])
    )

    check(
        f"Fold {fold}: approved development roles",
        supervision["supervision_role"]
        .eq("DEVELOPMENT_OOF_ACTION_LOSS").all()
        and candidates["candidate_role"]
        .eq("DEVELOPMENT_OOF").all()
    )

    check(
        f"Fold {fold}: identical shared feature values",
        np.array_equal(
            x03[E03].to_numpy(),
            x04[E03].to_numpy()
        )
    )

    check(
        f"Fold {fold}: finite features",
        np.isfinite(
            x04[E04].to_numpy(dtype=float)
        ).all()
    )

    check(
        f"Fold {fold}: valid defect probabilities",
        x04[DEFECT].between(0, 1).all()
    )

    groups = x04["leakage_group"].to_numpy()

    for model_id, (action, reference) in MODELS.items():

        lower = action.lower()

        mask_series = boolean_column(
            supervision[f"{lower}_eligible"]
        )

        mask = mask_series.to_numpy()

        check(
            f"{model_id}/fold {fold}: matched eligibility",
            mask_series.equals(
                boolean_column(
                    candidates[f"{lower}_eligible"]
                )
            )
        )

        losses = pd.to_numeric(
            supervision[f"realized_{lower}_loss"]
            .replace("", np.nan),
            errors="raise"
        ).to_numpy(dtype=float)

        n, components = EXPECTED[fold][action]

        check(
            f"{model_id}/fold {fold}: exact support",
            mask.sum() == n
            and len(np.unique(groups[mask])) == components
        )

        check(
            f"{model_id}/fold {fold}: valid supervision",
            np.isfinite(losses[mask]).all()
            and ((losses[mask] >= 0) & (losses[mask] <= 1)).all()
            and np.isnan(losses[~mask]).all()
        )

        ref = reference_registry.loc[
            reference_registry["outer_fold"].eq(fold)
            & reference_registry["model"].eq(reference)
        ]

        check(
            f"{model_id}/fold {fold}: unique reference",
            len(ref) == 1
        )

        ref = ref.iloc[0]

        model_path = verified_file(ROOT / ref["model_path"])

        check(
            f"{model_id}/fold {fold}: reference provenance",
            sha256(model_path) == ref["model_sha256"]
            and ref["feature_sha256"] == sha256(reference_path)
            and ref["supervision_sha256"] == sha256(supervision_path)
            and ref["candidate_sha256"] == sha256(candidate_path)
        )

        reference_bundle = joblib.load(model_path)

        check(
            f"{model_id}/fold {fold}: reference configuration",
            reference_bundle["model_id"] == reference
            and reference_bundle["outer_fold"] == fold
            and reference_bundle["action"] == action
            and reference_bundle["feature_columns"] == E03
            and reference_bundle["training_records"] == n
            and reference_bundle["training_components"] == components
            and reference_bundle["authorization_sha256"] == sha256(auth_path)
            and reference_bundle["training_role"] == "development_oof"
        )

        check(
            f"{model_id}/fold {fold}: identical eligible IDs",
            reference_bundle["eligible_requirement_ids"]
            == x04.loc[mask, "requirementID"].tolist()
        )

        check(
            f"{model_id}/fold {fold}: reference Ridge settings",
            reference_bundle["model"] is not None
            and reference_bundle["model"].alpha == 1.0
            and reference_bundle["model"].fit_intercept
            and reference_bundle["model"].solver == "auto"
        )

        ref_scores = reference_scores.loc[
            reference_scores["outer_fold"].eq(fold)
            & reference_scores["model"].eq(reference)
        ].reset_index(drop=True)

        check(
            f"{model_id}/fold {fold}: reference score alignment",
            ref_scores[META].equals(
                x04[META].reset_index(drop=True)
            )
            and np.array_equal(
                boolean_column(
                    ref_scores["action_eligible"]
                ).to_numpy(),
                mask
            )
        )

        reference_risk = pd.to_numeric(
            ref_scores["estimated_action_risk"]
            .replace("", np.nan),
            errors="raise"
        ).to_numpy(dtype=float)

        reproduced_reference = np.clip(
            reference_bundle["model"].predict(
                reference_bundle["scaler"].transform(
                    x03.loc[mask, E03].to_numpy(dtype=float)
                )
            ),
            0, 1
        )

        check(
            f"{model_id}/fold {fold}: conventional risk reproduction",
            np.allclose(
                reference_risk[mask],
                reproduced_reference,
                atol=1e-10,
                rtol=0
            )
            and np.isnan(reference_risk[~mask]).all()
        )

        training_inputs[(fold, model_id)] = {
            "metadata": x04[META].copy(),
            "features": x04[E04].copy(),
            "losses": losses,
            "mask": mask,
            "groups": groups,
            "reference_bundle": reference_bundle,
            "reference_model_path": model_path,
            "reference_risk": reference_risk,
            "feature_path": feature_path,
            "supervision_path": supervision_path,
            "candidate_path": candidate_path
        }

check(
    "Six matched training datasets",
    len(training_inputs) == 6
)


# ============================================================
# 6. TRAIN DEFECT-INFORMED MODELS
# ============================================================

profiles = []
coefficients = []
scaling_profiles = []
matched_profiles = []
diagnostics = []
registry = []

for (fold, model_id), data in training_inputs.items():

    action, reference = MODELS[model_id]

    x = data["features"]
    y = data["losses"]
    mask = data["mask"]
    groups = data["groups"]

    reference_bundle = data["reference_bundle"]

    x_fit = x.loc[mask].to_numpy(dtype=float)

    fit_start = time.perf_counter()

    bundle = fit_action_risk(
        model_id, fold, x, y, mask, groups,
        role="development_oof"
    )

    elapsed = time.perf_counter() - fit_start

    check(
        f"{model_id}/fold {fold}: Ridge fitted",
        bundle["fit_status"] == "FITTED_RIDGE"
    )

    scaler = bundle["scaler"]
    model = bundle["model"]

    raw, scores = diagnostic_predict(
        bundle, x, mask,
        role="development_fit_diagnostic",
        fold=fold
    )

    check(
        f"{model_id}/fold {fold}: risk validity",
        np.isfinite(scores[mask]).all()
        and ((scores[mask] >= 0) & (scores[mask] <= 1)).all()
        and np.isnan(scores[~mask]).all()
        and np.isnan(raw[~mask]).all()
    )

    check(
        f"{model_id}/fold {fold}: eligible-only scaling",
        np.allclose(
            scaler.mean_,
            x_fit.mean(axis=0),
            atol=1e-12,
            rtol=1e-12
        )
    )

    reference_scaler = reference_bundle["scaler"]

    for attribute in ["mean_", "var_", "scale_"]:

        check(
            f"{model_id}/fold {fold}: matched scaler {attribute}",
            np.allclose(
                getattr(scaler, attribute)[:-1],
                getattr(reference_scaler, attribute),
                atol=1e-12,
                rtol=1e-12
            )
        )

    constant_mask = np.ptp(x_fit, axis=0) == 0

    check(
        f"{model_id}/fold {fold}: constant feature coefficients",
        np.allclose(
            model.coef_[constant_mask],
            0,
            atol=1e-10,
            rtol=0
        )
    )

    check(
        f"{model_id}/fold {fold}: matched regularization",
        model.alpha == reference_bundle["model"].alpha
        and model.fit_intercept
        == reference_bundle["model"].fit_intercept
        and model.solver == reference_bundle["model"].solver
    )

    for j, feature in enumerate(E04):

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

    bundle.update({
        "feature_source": str(
            data["feature_path"].relative_to(ROOT)
        ),
        "feature_source_sha256": sha256(data["feature_path"]),

        "supervision_source": str(
            data["supervision_path"].relative_to(ROOT)
        ),
        "supervision_source_sha256":
            sha256(data["supervision_path"]),

        "candidate_source_sha256":
            sha256(data["candidate_path"]),

        "eligible_requirement_ids":
            data["metadata"].loc[mask, "requirementID"].tolist(),

        "matched_reference_model": reference,

        "matched_reference_model_sha256":
            sha256(data["reference_model_path"])
    })

    model_dir = WORK / "models" / model_id
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = (
        model_dir / f"06_{model_id}_outer_{fold:02d}.joblib"
    )

    joblib.dump(bundle, model_path)
    SAVED.append(model_path)

    restored = joblib.load(model_path)

    _, reproduced = diagnostic_predict(
        restored, x, mask,
        role="development_fit_diagnostic",
        fold=fold
    )

    check(
        f"{model_id}/fold {fold}: serialization reproduction",
        np.array_equal(
            scores, reproduced, equal_nan=True
        )
    )

    for role in [
        "calibration", "outer_test", "independent_evaluation"
    ]:

        rejected = False

        try:
            diagnostic_predict(
                restored, x, mask,
                role=role, fold=fold
            )
        except PermissionError:
            rejected = True

        check(
            f"{model_id}/fold {fold}: rejected {role}",
            rejected
        )

    rejected = False

    try:
        diagnostic_predict(
            restored, x, mask,
            role="development_fit_diagnostic",
            fold=fold + 1
        )
    except PermissionError:
        rejected = True

    check(
        f"{model_id}/fold {fold}: cross-fold rejection",
        rejected
    )

    profiles.append({
        "outer_fold": fold,
        "model": model_id,
        "action": action,
        "feature_set": "E04",
        "features": len(E04),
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
        "defect_standardized_coefficient": float(model.coef_[-1]),
        "fit_seconds": elapsed,
        "fit_status": bundle["fit_status"],
        "independent_evaluation_eligible": False
    })

    old_scores = data["reference_risk"][mask]
    new_scores = scores[mask]

    difference = new_scores - old_scores

    pearson = None
    spearman = None

    if np.ptp(old_scores) > 0 and np.ptp(new_scores) > 0:

        pearson = float(
            np.corrcoef(old_scores, new_scores)[0, 1]
        )

        spearman = float(
            pd.Series(old_scores).corr(
                pd.Series(new_scores),
                method="spearman"
            )
        )

    matched_profiles.append({
        "outer_fold": fold,
        "action": action,
        "reference_model": reference,
        "defect_informed_model": model_id,
        "eligible_records": int(mask.sum()),
        "defect_standardized_coefficient": float(model.coef_[-1]),
        "reference_mean_fitted_risk": float(old_scores.mean()),
        "defect_informed_mean_fitted_risk": float(new_scores.mean()),
        "mean_signed_risk_difference": float(difference.mean()),
        "mean_absolute_risk_difference": float(
            np.abs(difference).mean()
        ),
        "maximum_absolute_risk_difference": float(
            np.abs(difference).max()
        ),
        "fraction_absolute_difference_above_001": float(
            (np.abs(difference) > 0.01).mean()
        ),
        "pearson_correlation": pearson,
        "spearman_correlation": spearman,
        "diagnostic_only": True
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
        "feature_set": "E04",
        "features": len(E04),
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
# 7. OUTPUT RECONCILIATION
# ============================================================

profiles = pd.DataFrame(profiles)
coefficients = pd.DataFrame(coefficients)
scaling_profiles = pd.DataFrame(scaling_profiles)
matched = pd.DataFrame(matched_profiles)
registry = pd.DataFrame(registry)

diagnostics = pd.concat(
    diagnostics, ignore_index=True
)

eligible = diagnostics.loc[
    diagnostics["action_eligible"]
]

combined_registry = pd.concat(
    [reference_registry, registry],
    ignore_index=True
)

check(
    "Six defect-informed models trained",
    len(registry) == 6
    and registry.groupby("model").size().eq(3).all()
    and set(registry["model"]) == {"AR03", "AR04"}
)

check(
    "Twelve total action-risk models",
    len(combined_registry) == 12
    and not combined_registry.duplicated(
        ["outer_fold", "model"]
    ).any()
)

check(
    "Matched action availability",
    len(matched) == 6
    and matched["eligible_records"].sum() == 1528
)

check(
    "Diagnostic population",
    len(diagnostics) == 5146
    and len(eligible) == 1528
)

check(
    "Action target counts",
    eligible["model"].eq("AR03").sum() == 552
    and eligible["model"].eq("AR04").sum() == 976
)

check(
    "Coefficient and scaling profiles",
    len(coefficients) == 936
    and len(scaling_profiles) == 936
)

check(
    "Diagnostics excluded from independent evaluation",
    not diagnostics["evaluation_eligible"].any()
    and not diagnostics["policy_selection_eligible"].any()
)

save_csv(
    T / "06_defect_informed_action_risk_training_profiles.csv",
    profiles
)

save_csv(
    T / "06_defect_informed_action_risk_coefficients.csv",
    coefficients
)

save_csv(
    T / "06_defect_informed_action_risk_scaling_profiles.csv",
    scaling_profiles
)

save_csv(
    T / "06_matched_action_risk_diagnostics.csv",
    matched
)

save_csv(
    T / "06_defect_informed_action_risk_registry.csv",
    registry
)

save_csv(
    T / "06_combined_action_risk_registry.csv",
    combined_registry
)

save_csv(
    P / "06_in_sample_action_risk_diagnostics.csv",
    diagnostics
)


# ============================================================
# 8. DIAGNOSTIC FIGURES
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

labels = ["Fold 1", "Fold 2", "Fold 3"]
positions = np.arange(3)

# Figure 1: Defect coefficient directions.

plt.figure(figsize=(9, 5))

for index, action in enumerate(["FINE", "PARENT"]):

    part = matched.loc[
        matched["action"].eq(action)
    ].sort_values("outer_fold")

    plt.bar(
        positions + (index - 0.5) * 0.35,
        part["defect_standardized_coefficient"],
        width=0.35,
        label=action
    )

plt.axhline(0, color="black", linewidth=0.8)
plt.xticks(positions, labels)
plt.ylabel("Standardized Ridge coefficient")
plt.title("Predicted Non-conformance Coefficients")
plt.legend()

save_figure(
    "06_action_risk_defect_coefficients.png"
)


# Figure 2: Matched fitted-score differences.

plt.figure(figsize=(9, 5))

for index, action in enumerate(["FINE", "PARENT"]):

    part = matched.loc[
        matched["action"].eq(action)
    ].sort_values("outer_fold")

    plt.bar(
        positions + (index - 0.5) * 0.35,
        part["mean_absolute_risk_difference"],
        width=0.35,
        label=action
    )

plt.xticks(positions, labels)
plt.ylabel("Mean absolute fitted risk difference")
plt.title("Conventional vs Defect-Informed Fitted Risks")
plt.legend()

save_figure(
    "06_matched_action_risk_differences.png"
)


# Figure 3: Matched fitted risk scatterplots.

fig, axes = plt.subplots(
    2, 3, figsize=(12, 8)
)

for column, fold in enumerate(FOLDS):

    for row, model_id in enumerate(["AR03", "AR04"]):

        data = training_inputs[(fold, model_id)]
        mask = data["mask"]

        current = diagnostics.loc[
            diagnostics["outer_fold"].eq(fold)
            & diagnostics["model"].eq(model_id)
        ]

        new = current.loc[
            current["action_eligible"],
            "estimated_action_risk"
        ].to_numpy()

        old = data["reference_risk"][mask]

        ax = axes[row, column]

        ax.scatter(old, new, s=12, alpha=0.45)
        ax.plot([0, 1], [0, 1], "--", color="gray")

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Conventional fitted risk")
        ax.set_ylabel("Defect-informed fitted risk")
        ax.set_title(f"Fold {fold} | {MODELS[model_id][0]}")

fig.suptitle("Matched Training Risk Diagnostics")

save_figure(
    "06_matched_action_risk_scatterplots.png"
)


# ============================================================
# 9. TRAINING CONTRACT
# ============================================================

save_json(
    C / "06_defect_informed_action_risk_training_contract.json",
    {
        "research_name": "DSHC",
        "research_question": "RQ3",

        "model_ids": ["AR03", "AR04"],
        "matched_reference_models": ["AR01", "AR02"],
        "feature_set": "E04",
        "feature_columns": E04,
        "additional_feature": DEFECT,

        "primary_policy": "S05",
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

        "prediction_clipping": [0.0, 1.0],
        "ineligible_predictions": "NaN",

        "matched_training_populations": True,
        "matched_loss_supervision": True,
        "matched_shared_feature_scaling": True,
        "matched_action_availability": True,

        "hyperparameter_tuning": False,
        "recalibration": False,

        "authorization_sha256": sha256(auth_path),

        "diagnostic_scores_evaluation_eligible": False,
        "diagnostic_scores_policy_selection_eligible": False,

        "primary_coverage_target": 0.8,
        "primary_coverage_target_changed": False,

        "gold_operational_inputs_used": False,
        "phase6_error_scores_used": False,

        "reserved_prediction_authorized": False,
        "formal_hypothesis_testing_authorized": False,
        "independent_evaluation_performed": False
    }
)


# ============================================================
# 10. ARTIFACT PRESERVATION
# ============================================================

for relative, expected in VERIFIED.items():
    assert sha256(ROOT / relative) == expected

for relative, expected in inventory.items():
    assert sha256(FREEZE / relative) == expected

check(
    "Frozen release preserved",
    sha256(release_path) == release_hash
)

check("Inherited artifacts preserved", True)

check(
    "Three diagnostic figures generated",
    sum(path.suffix == ".png" for path in SAVED) == 3
)

save_csv(
    T / "06_defect_informed_action_risk_validation_checks.csv",
    CHECKS
)


# ============================================================
# 11. FINAL REPORT AND MANIFEST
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

matched_display = matched[[
    "outer_fold",
    "action",
    "defect_standardized_coefficient",
    "mean_absolute_risk_difference",
    "spearman_correlation"
]].rename(columns={
    "defect_standardized_coefficient": "defect_coef",
    "mean_absolute_risk_difference": "mean_abs_change",
    "spearman_correlation": "spearman"
})

elapsed = time.perf_counter() - START

report = f"""
========================================================================
06 | FINAL DEFECT-INFORMED ACTION-RISK TRAINING SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Defect-informed models       : {len(registry)}
Total action-risk models     : {len(combined_registry)}
AR03 training targets        : 552
AR04 training targets        : 976
Eligible diagnostic scores   : {len(eligible)}
Ineligible diagnostic slots  : {len(diagnostics) - len(eligible)}
Coefficient profiles         : {len(coefficients)}
Scaling profiles             : {len(scaling_profiles)}
Matched model comparisons    : {len(matched)}
Figures generated            : 3
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0
Execution seconds            : {elapsed:.2f}

MODEL TRAINING PROFILES
{display.round(5).to_string(index=False)}

MATCHED FITTED RISK DIAGNOSTICS
{matched_display.round(6).to_string(index=False)}

RESEARCH STATUS
Conventional AR01/AR02       : PRESERVED
Defect-informed AR03/AR04    : TRAINED
Matched training populations : VALIDATED
Matched loss supervision     : VALIDATED
Matched feature scaling      : VALIDATED
Matched action availability  : VALIDATED
Model reproduction           : VALIDATED
Reserved prediction guards   : VALIDATED
Diagnostic score role         : IN-SAMPLE ONLY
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
    OUT / "reports/06_defect_informed_action_risk_training_report.txt"
)

report_path.write_text(report)
SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 7,
    "script": "06",
    "created_at": datetime.now(timezone.utc).isoformat(),

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,

    "defect_informed_models_trained": len(registry),
    "total_action_risk_models": len(combined_registry),

    "fine_training_targets": 552,
    "parent_training_targets": 976,

    "eligible_diagnostic_scores": len(eligible),
    "ineligible_diagnostic_slots":
        len(diagnostics) - len(eligible),

    "coefficient_profiles": len(coefficients),
    "scaling_profiles": len(scaling_profiles),
    "matched_model_comparisons": len(matched),
    "figures_generated": 3,

    "defect_informed_action_risk_training_completed": True,
    "all_action_risk_models_trained": True,

    "matched_training_populations_validated": True,
    "matched_loss_supervision_validated": True,
    "matched_feature_scaling_validated": True,
    "matched_action_availability_validated": True,

    "model_reproduction_validated": True,
    "reserved_prediction_guards_validated": True,

    "action_risk_training_authorized": True,
    "action_risk_training_performed": True,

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
