from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd
import joblib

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

MODELS = {
    "AR01": ("E03", "FINE"),
    "AR02": ("E03", "PARENT"),
    "AR03": ("E04", "FINE"),
    "AR04": ("E04", "PARENT")
}

FOLDS = {1: 860, 2: 934, 3: 779}

DEFECT = "predicted_non_conformance_probability"

CHECKS, SAVED, VERIFIED = [], [], {}

TOL = 1e-10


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
        raise ValueError("Invalid Boolean column")

    return values.eq("true")


def numeric_column(series):

    return pd.to_numeric(
        series.replace("", np.nan),
        errors="raise"
    ).to_numpy(dtype=float)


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
print("08 | ACTION-RISK INTEGRATION")
print("=" * 72)


# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

manifest_path = V / "08_action_risk_integration_manifest.json"

check(
    "No subsequent closure manifest",
    not any(V.glob("09_*manifest.json"))
)

phase7_manifests = {}

for directory in [
    BASE / "outputs/validated",
    ASSOC / "outputs/validated",
    ERROR / "outputs/validated",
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
                f"Unique Phase 7 manifest: {script}",
                script not in phase7_manifests
            )

            phase7_manifests[script] = manifest

        for artifact in manifest["exported_artifacts"]:

            relative = artifact["path"]
            expected = artifact["sha256"]

            check(
                f"Artifact integrity: {relative}",
                sha256(ROOT / relative) == expected
            )

            if relative in VERIFIED:

                check(
                    f"Consistent digest: {relative}",
                    VERIFIED[relative] == expected
                )

            VERIFIED[relative] = expected


required_scripts = {
    f"{i:02d}" for i in range(8)
} | {"04A"}

check(
    "All preceding Phase 7 scripts completed",
    required_scripts <= set(phase7_manifests)
)

release_path = FREEZE / "DSHC_v1_release_manifest.json"

release = read_json(release_path)
release_hash = sha256(release_path)

initial = phase7_manifests["00"]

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

    check(
        f"Frozen artifact: {relative}",
        sha256(FREEZE / relative) == expected
    )


# ============================================================
# 2. AUTHORIZATION AND POLICY READINESS
# ============================================================

auth_path = verified_file(
    C / "04A_development_action_risk_authorization.json"
)

auth = read_json(auth_path)

policy = read_json(
    verified_file(
        C / "07_selective_policy_contract.json"
    )
)

previous = phase7_manifests["07"]
training = phase7_manifests["06"]

check(
    "Development training explicitly approved",
    auth["researcher_explicit_training_approval"]
    and auth["development_action_risk_training_authorized"]
)

check(
    "All action-risk models trained",
    training["all_action_risk_models_trained"]
    and training["total_action_risk_models"] == 12
)

check(
    "Synthetic selective policy validated",
    previous["synthetic_policy_validation_completed"]
    and previous["minimum_risk_action_selection_validated"]
    and previous["infeasible_coverage_handling_validated"]
)

check(
    "Frozen utilities reconciled",
    auth["frozen_candidate_utility_reconciled"]
    and auth["frozen_loss_utility_reconciled"]
    and auth["frozen_specification_reconciled"]
)

check(
    "Primary comparison preserved",
    policy["primary_comparison"] == ["S04", "S05"]
    and policy["primary_coverage_target"] == 0.8
    and auth["primary_coverage_target"] == 0.8
)

check(
    "Primary policy model mapping",
    policy["policy_models"] == {
        "S04": {
            "FINE": "AR01",
            "PARENT": "AR02"
        },
        "S05": {
            "FINE": "AR03",
            "PARENT": "AR04"
        }
    }
)

check(
    "In-sample policy evaluation prohibited",
    not auth["in_sample_policy_selection_allowed"]
    and not auth["in_sample_performance_claims_allowed"]
)

check(
    "Reserved evaluation prohibited",
    not auth["outer_test_execution_authorized"]
    and not auth["reserved_calibration_access_authorized"]
    and not auth["formal_hypothesis_testing_authorized"]
)

check(
    "No empirical hypotheses tested",
    all(
        not m["empirical_hypotheses_tested"]
        for m in phase7_manifests.values()
    )
)

canonical = read_json(
    verified_file(
        BASE / "configs/13A_canonical_feature_contract.json"
    )
)

FEATURES = canonical["feature_columns"]

check(
    "Matched feature specifications",
    len(FEATURES["E03"]) == 155
    and len(FEATURES["E04"]) == 156
    and FEATURES["E04"] == FEATURES["E03"] + [DEFECT]
)


# ============================================================
# 3. LOAD REGISTERED MODELS AND DIAGNOSTICS
# ============================================================

registry = read_csv(
    verified_file(
        T / "06_combined_action_risk_registry.csv"
    )
)

score_frames = []

for filename in [
    "05_in_sample_action_risk_diagnostics.csv",
    "06_in_sample_action_risk_diagnostics.csv"
]:

    frame = read_csv(
        verified_file(P / filename)
    )

    score_frames.append(frame)

diagnostics = pd.concat(
    score_frames,
    ignore_index=True
)

check(
    "Twelve unique registered models",
    len(registry) == 12
    and not registry.duplicated(
        ["outer_fold", "model"]
    ).any()
    and set(registry["model"]) == set(MODELS)
    and registry.groupby("model").size().eq(3).all()
)

check(
    "Complete diagnostic population",
    len(diagnostics) == 10292
    and not diagnostics.duplicated(
        ["outer_fold", "model", "requirementID"]
    ).any()
)

check(
    "Diagnostic score role preserved",
    diagnostics["score_role"]
    .eq("IN_SAMPLE_FIT_DIAGNOSTIC").all()
)

check(
    "Diagnostic scores excluded from policy evaluation",
    not boolean_column(
        diagnostics["evaluation_eligible"]
    ).any()
    and not boolean_column(
        diagnostics["policy_selection_eligible"]
    ).any()
)

check(
    "Registry restricted to development",
    registry["training_scope"]
    .eq("OUTER_DEVELOPMENT_OOF").all()
    and not boolean_column(
        registry["reserved_prediction_authorized"]
    ).any()
    and not boolean_column(
        registry["independent_evaluation_completed"]
    ).any()
)


# ============================================================
# 4. GUARDED DIAGNOSTIC REPRODUCTION
# ============================================================

def reproduce(bundle, frame, mask, role, fold):

    if role != "development_fit_diagnostic":

        raise PermissionError(
            "Only fitted diagnostic reproduction allowed"
        )

    if bundle["outer_fold"] != fold:
        raise PermissionError("Outer-fold mismatch")

    if bundle["training_role"] != "development_oof":
        raise PermissionError("Invalid training provenance")

    if frame.columns.tolist() != bundle["feature_columns"]:
        raise ValueError("Feature schema mismatch")

    x = frame.to_numpy(dtype=float)

    if mask.dtype != bool or mask.shape != (len(x),):
        raise ValueError("Invalid eligibility mask")

    if not np.isfinite(x).all():
        raise ValueError("Nonfinite operational features")

    raw = np.full(len(x), np.nan)

    if mask.any():

        if bundle["constant_risk"] is not None:

            raw[mask] = bundle["constant_risk"]

        else:

            raw[mask] = bundle["model"].predict(
                bundle["scaler"].transform(x[mask])
            )

    if not np.isfinite(raw[mask]).all():
        raise RuntimeError("Invalid raw risk")

    clipped = raw.copy()

    clipped[mask] = np.clip(raw[mask], 0, 1)

    return raw, clipped


reproduction_profiles = []
concentration_profiles = []
integrated_registry = []
coefficient_rows = []

reproduced_scores = {}

for entry in registry.to_dict("records"):

    fold = int(entry["outer_fold"])
    model_id = entry["model"]

    feature_set, action = MODELS[model_id]

    feature_columns = FEATURES[feature_set]

    model_path = verified_file(
        ROOT / entry["model_path"]
    )

    feature_path = verified_file(
        ROOT / entry["feature_path"]
    )

    supervision_path = verified_file(
        ROOT / entry["supervision_path"]
    )

    candidate_path = verified_file(
        V / f"fold_{fold}"
        / "04A_reconciled_hierarchical_candidates.csv"
    )

    check(
        f"{model_id}/F{fold}: registry hashes",
        sha256(model_path) == entry["model_sha256"]
        and sha256(feature_path) == entry["feature_sha256"]
        and sha256(supervision_path)
            == entry["supervision_sha256"]
        and sha256(candidate_path)
            == entry["candidate_sha256"]
    )

    # Load only checksum-verified local model bundles.

    bundle = joblib.load(model_path)

    frame = read_csv(feature_path)
    supervision = read_csv(supervision_path)
    candidates = read_csv(candidate_path)

    check(
        f"{model_id}/F{fold}: exact schema",
        frame.columns.tolist() == META + feature_columns
    )

    check(
        f"{model_id}/F{fold}: aligned development inputs",
        len(frame) == FOLDS[fold]
        and frame["requirementID"].is_unique
        and frame["outer_fold"].eq(fold).all()
        and frame[META].equals(supervision[META])
        and frame[META].equals(candidates[META])
    )

    check(
        f"{model_id}/F{fold}: development roles",
        candidates["candidate_role"]
        .eq("DEVELOPMENT_OOF").all()
        and supervision["supervision_role"]
        .eq("DEVELOPMENT_OOF_ACTION_LOSS").all()
    )

    mask = boolean_column(
        supervision[f"{action.lower()}_eligible"]
    ).to_numpy()

    candidate_mask = boolean_column(
        candidates[f"{action.lower()}_eligible"]
    ).to_numpy()

    check(
        f"{model_id}/F{fold}: eligibility reconciliation",
        np.array_equal(mask, candidate_mask)
    )

    losses = numeric_column(
        supervision[f"realized_{action.lower()}_loss"]
    )

    check(
        f"{model_id}/F{fold}: target validity",
        np.isfinite(losses[mask]).all()
        and np.isnan(losses[~mask]).all()
        and ((losses[mask] >= 0)
             & (losses[mask] <= 1)).all()
    )

    expected_records = int(mask.sum())

    components = frame.loc[
        mask, "leakage_group"
    ].nunique()

    check(
        f"{model_id}/F{fold}: training provenance",
        bundle["model_id"] == model_id
        and bundle["outer_fold"] == fold
        and bundle["feature_set"] == feature_set
        and bundle["action"] == action
        and bundle["feature_columns"] == feature_columns
        and bundle["training_records"] == expected_records
        and bundle["training_components"] == components
        and bundle["authorization_sha256"] == sha256(auth_path)
        and bundle["feature_source_sha256"]
            == sha256(feature_path)
        and bundle["supervision_source_sha256"]
            == sha256(supervision_path)
        and bundle["candidate_source_sha256"]
            == sha256(candidate_path)
        and bundle["eligible_requirement_ids"]
            == frame.loc[mask, "requirementID"].tolist()
    )

    check(
        f"{model_id}/F{fold}: frozen support",
        expected_records >= 50
        and components >= 10
        and expected_records == entry["eligible_training_records"]
    )

    model = bundle["model"]
    scaler = bundle["scaler"]

    check(
        f"{model_id}/F{fold}: fitted Ridge configuration",
        bundle["fit_status"] == "FITTED_RIDGE"
        and model.alpha == 1.0
        and model.fit_intercept
        and model.solver == "auto"
        and scaler.with_mean
        and scaler.with_std
    )

    x = frame[feature_columns]

    eligible_x = x.loc[mask].to_numpy(dtype=float)

    check(
        f"{model_id}/F{fold}: scaler reconciliation",
        np.allclose(
            scaler.mean_,
            eligible_x.mean(axis=0),
            atol=1e-12,
            rtol=1e-12
        )
        and np.allclose(
            scaler.var_,
            eligible_x.var(axis=0),
            atol=1e-12,
            rtol=1e-12
        )
    )

    check(
        f"{model_id}/F{fold}: finite fitted parameters",
        np.isfinite(model.coef_).all()
        and np.isfinite(model.intercept_)
        and len(model.coef_) == len(feature_columns)
    )

    constant_features = np.ptp(
        eligible_x, axis=0
    ) == 0

    check(
        f"{model_id}/F{fold}: constant feature coefficients",
        np.allclose(
            model.coef_[constant_features],
            0,
            atol=TOL,
            rtol=0
        )
    )

    raw, clipped = reproduce(
        bundle,
        x,
        mask,
        role="development_fit_diagnostic",
        fold=fold
    )

    saved = diagnostics.loc[
        diagnostics["outer_fold"].eq(fold)
        & diagnostics["model"].eq(model_id)
    ].reset_index(drop=True)

    check(
        f"{model_id}/F{fold}: diagnostic alignment",
        saved[META].equals(frame[META])
        and np.array_equal(
            boolean_column(
                saved["action_eligible"]
            ).to_numpy(),
            mask
        )
    )

    old_raw = numeric_column(saved["raw_fitted_risk"])

    old_clipped = numeric_column(
        saved["estimated_action_risk"]
    )

    check(
        f"{model_id}/F{fold}: missing risks preserved",
        np.isnan(raw[~mask]).all()
        and np.isnan(clipped[~mask]).all()
        and np.isnan(old_raw[~mask]).all()
        and np.isnan(old_clipped[~mask]).all()
    )

    raw_difference = float(
        np.abs(raw[mask] - old_raw[mask]).max()
    )

    clipped_difference = float(
        np.abs(clipped[mask] - old_clipped[mask]).max()
    )

    check(
        f"{model_id}/F{fold}: exact fitted risk reproduction",
        raw_difference <= TOL
        and clipped_difference <= TOL
    )

    for role in [
        "calibration",
        "outer_test",
        "independent_evaluation"
    ]:

        rejected = False

        try:

            reproduce(bundle, x, mask, role, fold)

        except PermissionError:

            rejected = True

        check(
            f"{model_id}/F{fold}: rejected {role}",
            rejected
        )

    rejected = False

    try:

        reproduce(
            bundle, x, mask,
            "development_fit_diagnostic",
            fold + 1
        )

    except PermissionError:

        rejected = True

    check(
        f"{model_id}/F{fold}: cross-fold rejection",
        rejected
    )

    values = clipped[mask]

    reproduction_profiles.append({
        "outer_fold": fold,
        "model": model_id,
        "action": action,
        "eligible_records": expected_records,
        "maximum_raw_difference": raw_difference,
        "maximum_clipped_difference": clipped_difference,
        "reproduction_passed": True
    })

    concentration_profiles.append({
        "outer_fold": fold,
        "model": model_id,
        "action": action,
        "eligible_records": expected_records,
        "mean_fitted_risk": float(values.mean()),
        "risk_std": float(values.std()),
        "risk_q05": float(np.quantile(values, 0.05)),
        "risk_q50": float(np.quantile(values, 0.50)),
        "risk_q95": float(np.quantile(values, 0.95)),
        "zero_risk_records": int((values == 0).sum()),
        "one_risk_records": int((values == 1).sum()),
        "clipped_low_records": int((raw[mask] < 0).sum()),
        "clipped_high_records": int((raw[mask] > 1).sum()),
        "clipping_fraction": float(
            ((raw[mask] < 0) | (raw[mask] > 1)).mean()
        ),
        "unique_risk_values": int(len(np.unique(values))),
        "diagnostic_only": True
    })

    for j, feature in enumerate(feature_columns):

        coefficient_rows.append({
            "outer_fold": fold,
            "model": model_id,
            "action": action,
            "feature": feature,
            "standardized_coefficient": float(
                model.coef_[j]
            ),
            "constant_feature": bool(
                constant_features[j]
            )
        })

    reproduced_scores[(fold, model_id)] = {
        "ids": frame.loc[
            mask, "requirementID"
        ].to_numpy(dtype=str),
        "scores": values,
        "mask": mask
    }

    integrated_registry.append({
        **entry,
        "registered": True,
        "model_reproduction_validated": True,
        "operational_configuration_eligible": True,
        "current_score_role": "IN_SAMPLE_FIT_DIAGNOSTIC",
        "policy_selection_eligible": False,
        "refitting_authorized": False,
        "independent_prediction_authorized": False
    })


# ============================================================
# 5. MATCHED RANKING DIAGNOSTICS
# ============================================================

def lowest_ranked_ids(ids, scores, fraction):

    # Fraction refers to the eligible action population,
    # not coverage of all requirements.

    n = max(1, int(np.ceil(fraction * len(ids))))

    order = np.lexsort((ids, scores))

    return set(ids[order[:n]])


ranking_rows = []

for fold in FOLDS:

    for reference, comparison in [
        ("AR01", "AR03"),
        ("AR02", "AR04")
    ]:

        old = reproduced_scores[(fold, reference)]
        new = reproduced_scores[(fold, comparison)]

        check(
            f"F{fold}/{reference}/{comparison}: matched eligible IDs",
            np.array_equal(old["ids"], new["ids"])
            and np.array_equal(old["mask"], new["mask"])
        )

        ids = old["ids"]
        a = old["scores"]
        b = new["scores"]

        spearman = pd.Series(a).corr(
            pd.Series(b),
            method="spearman"
        )

        kendall = pd.Series(a).corr(
            pd.Series(b),
            method="kendall"
        )

        difference = b - a

        for fraction in [0.25, 0.5, 0.8]:

            first = lowest_ranked_ids(
                ids, a, fraction
            )

            second = lowest_ranked_ids(
                ids, b, fraction
            )

            overlap = len(
                first & second
            ) / len(first)

            ranking_rows.append({
                "outer_fold": fold,
                "action": MODELS[reference][1],
                "reference_model": reference,
                "comparison_model": comparison,
                "eligible_records": len(ids),
                "eligible_population_fraction": fraction,
                "subset_records": len(first),
                "ranking_overlap": overlap,
                "mean_absolute_risk_change": float(
                    np.abs(difference).mean()
                ),
                "fraction_change_above_001": float(
                    (np.abs(difference) > 0.01).mean()
                ),
                "spearman_correlation": spearman,
                "kendall_correlation": kendall,
                "diagnostic_only": True,
                "coverage_evaluation_performed": False
            })


# ============================================================
# 6. COEFFICIENT STABILITY
# ============================================================

coefficients = pd.DataFrame(coefficient_rows)

stability_rows = []

for (model_id, feature), part in coefficients.groupby(
    ["model", "feature"]
):

    check(
        f"{model_id}/{feature}: three coefficient folds",
        len(part) == 3
        and set(part["outer_fold"]) == {1, 2, 3}
    )

    values = part[
        "standardized_coefficient"
    ].to_numpy()

    positive = int((values > TOL).sum())
    negative = int((values < -TOL).sum())

    stability_rows.append({
        "model": model_id,
        "action": MODELS[model_id][1],
        "feature": feature,
        "mean_coefficient": float(values.mean()),
        "coefficient_std": float(values.std()),
        "minimum_coefficient": float(values.min()),
        "maximum_coefficient": float(values.max()),
        "positive_folds": positive,
        "negative_folds": negative,
        "near_zero_folds": 3 - positive - negative,
        "sign_reversal": positive > 0 and negative > 0,
        "constant_feature_folds": int(
            part["constant_feature"].sum()
        ),
        "diagnostic_only": True
    })

stability = pd.DataFrame(stability_rows)

defect_profiles = coefficients.loc[
    coefficients["feature"].eq(DEFECT)
].copy()

check(
    "Six predicted defect coefficients",
    len(defect_profiles) == 6
)

defect_stability = stability.loc[
    stability["feature"].eq(DEFECT)
].copy()


# ============================================================
# 7. FINAL NUMERICAL RECONCILIATION
# ============================================================

reproduction = pd.DataFrame(reproduction_profiles)

concentration = pd.DataFrame(concentration_profiles)

ranking = pd.DataFrame(ranking_rows)

integrated = pd.DataFrame(integrated_registry)

check(
    "All twelve models reproduced",
    len(reproduction) == 12
    and reproduction["reproduction_passed"].all()
)

check(
    "All eligible action-risk scores reproduced",
    reproduction["eligible_records"].sum() == 3056
)

check(
    "All coefficient profiles recovered",
    len(coefficients) == 1866
)

check(
    "All coefficient stability profiles constructed",
    len(stability) == 622
)

check(
    "Matched ranking profiles constructed",
    len(ranking) == 18
)

check(
    "All registered models retained",
    len(integrated) == 12
)

maximum_raw_difference = float(
    reproduction["maximum_raw_difference"].max()
)

maximum_clipped_difference = float(
    reproduction["maximum_clipped_difference"].max()
)

save_csv(
    T / "08_integrated_action_risk_registry.csv",
    integrated
)

save_csv(
    T / "08_action_risk_reproduction.csv",
    reproduction
)

save_csv(
    T / "08_action_risk_score_concentration.csv",
    concentration
)

save_csv(
    T / "08_matched_action_risk_rankings.csv",
    ranking
)

save_csv(
    T / "08_action_risk_coefficient_stability.csv",
    stability
)

save_csv(
    T / "08_predicted_defect_coefficient_stability.csv",
    defect_stability
)


# ============================================================
# 8. METHODOLOGICAL REQUIREMENTS
# ============================================================

requirements = [
    (
        "IR01",
        "Authorized final-refit base prediction interface"
    ),
    (
        "IR02",
        "Authorized independent error and action-risk prediction"
    ),
    (
        "IR03",
        "OOF versus final-refit feature distribution assessment"
    ),
    (
        "IR04",
        "Secondary selective policies S00-S03 integration"
    ),
    (
        "IR05",
        "Matched fine-only action-risk ablation"
    ),
    (
        "IR06",
        "Common-range AURC implementation and validation"
    ),
    (
        "IR07",
        "Independent calibration and risk threshold assessment"
    ),
    (
        "IR08",
        "Specificity and correct child recall evaluation"
    ),
    (
        "IR09",
        "Bootstrap occurrence-aware coverage selection"
    ),
    (
        "IR10",
        "Frozen statistical inference utility reconciliation"
    ),
    (
        "IR11",
        "Full adjusted bootstrap feasibility benchmark"
    ),
    (
        "IR12",
        "Controlled stronger-classifier robustness experiments"
    ),
    (
        "IR13",
        "Independent 80 percent coverage feasibility assessment"
    ),
    (
        "IR14",
        "Independent paired statistical evaluation"
    )
]

requirement_rows = [
    {
        "id": identifier,
        "requirement": description,
        "status": "PENDING"
    }
    for identifier, description in requirements
]

save_csv(
    T / "08_remaining_methodological_requirements.csv",
    requirement_rows
)


# ============================================================
# 9. DIAGNOSTIC FIGURES
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

# Figure 1: Clipping across all registered models.

fig, ax = plt.subplots(figsize=(11, 5))

plot_data = concentration.sort_values(
    ["model", "outer_fold"]
).copy()

labels = (
    plot_data["model"]
    + "/F"
    + plot_data["outer_fold"].astype(str)
)

low = (
    plot_data["clipped_low_records"]
    / plot_data["eligible_records"] * 100
)

high = (
    plot_data["clipped_high_records"]
    / plot_data["eligible_records"] * 100
)

ax.bar(
    labels, low,
    label="Below zero"
)

ax.bar(
    labels, high,
    bottom=low,
    label="Above one"
)

ax.tick_params(axis="x", rotation=45)
ax.set_ylabel("Eligible fitted risks (%)")
ax.set_title("Action-Risk Clipping Diagnostics")
ax.legend()

save_figure(
    "08_integrated_action_risk_clipping.png"
)


# Figure 2: Matched eligible-population ranking agreement.

fig, axes = plt.subplots(
    1, 2, figsize=(11, 4)
)

for ax, action in zip(
    axes, ["FINE", "PARENT"]
):

    for fold in FOLDS:

        part = ranking.loc[
            ranking["outer_fold"].eq(fold)
            & ranking["action"].eq(action)
        ].sort_values(
            "eligible_population_fraction"
        )

        ax.plot(
            part["eligible_population_fraction"] * 100,
            part["ranking_overlap"] * 100,
            marker="o",
            label=f"Fold {fold}"
        )

    ax.set_ylim(0, 101)
    ax.set_xticks([25, 50, 80])
    ax.set_xlabel("Eligible action subset (%)")
    ax.set_ylabel("Ranking overlap (%)")
    ax.set_title(action)
    ax.legend()

fig.suptitle(
    "Matched Fitted Action-Risk Rankings"
)

save_figure(
    "08_matched_action_risk_ranking_overlap.png"
)


# Figure 3: Predicted defect coefficient stability.

plt.figure(figsize=(9, 5))

positions = np.arange(3)

for index, model_id in enumerate(
    ["AR03", "AR04"]
):

    part = defect_profiles.loc[
        defect_profiles["model"].eq(model_id)
    ].sort_values("outer_fold")

    plt.bar(
        positions + (index - 0.5) * 0.35,
        part["standardized_coefficient"],
        width=0.35,
        label=f"{model_id} ({MODELS[model_id][1]})"
    )

plt.axhline(0, color="black", linewidth=0.8)

plt.xticks(
    positions,
    ["Fold 1", "Fold 2", "Fold 3"]
)

plt.ylabel("Standardized Ridge coefficient")
plt.title("Defect Coefficient Stability Across Folds")
plt.legend()

save_figure(
    "08_defect_coefficient_stability.png"
)


# ============================================================
# 10. INTEGRATION CONTRACT
# ============================================================

save_json(
    C / "08_action_risk_integration_contract.json",
    {
        "research_name": "DSHC",
        "research_question": "RQ3",

        "registered_models": 12,

        "primary_classifier": "B02",
        "primary_defect_predictor": "D02",

        "primary_comparison": ["S04", "S05"],
        "primary_coverage_target": 0.8,
        "primary_coverage_target_changed": False,

        "action_risk_models_reproduced": True,
        "reproduction_tolerance": TOL,

        "model_registry_integrated": True,

        "eligible_diagnostic_scores": 3056,
        "diagnostic_score_role": "IN_SAMPLE_FIT_DIAGNOSTIC",

        "ranking_diagnostics_denominator":
            "Eligible records for the corresponding action",

        "ranking_diagnostics_are_coverage_evaluation":
            False,

        "diagnostic_scores_policy_selection_eligible":
            False,

        "diagnostic_scores_independent_evaluation_eligible":
            False,

        "development_common_automated_coverage_ceiling":
            phase7_manifests["02"][
                "common_automated_coverage_ceiling"
            ],

        "primary_hypothesis_status": "UNTESTED",

        "additional_model_training_performed": False,
        "empirical_policy_selection_performed": False,

        "remaining_methodological_requirements":
            len(requirements),

        "secondary_policy_integration_pending": True,
        "frozen_inference_reconciliation_pending": True,
        "independent_prediction_interface_pending": True,

        "formal_hypothesis_testing_authorized": False,
        "reserved_calibration_access_authorized": False,
        "outer_test_execution_authorized": False,
        "full_transformer_budget_authorized": False
    }
)


# ============================================================
# 11. ARTIFACT PRESERVATION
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

check(
    "Inherited artifacts preserved",
    True
)

check(
    "Three diagnostic figures generated",
    sum(path.suffix == ".png" for path in SAVED) == 3
)

save_csv(
    T / "08_action_risk_integration_validation_checks.csv",
    CHECKS
)


# ============================================================
# 12. COMPACT REPORT AND MANIFEST
# ============================================================

display = ranking.loc[
    ranking["eligible_population_fraction"].eq(0.8),
    [
        "outer_fold",
        "action",
        "spearman_correlation",
        "kendall_correlation",
        "ranking_overlap"
    ]
].copy()

clipping_display = concentration.groupby(
    "model", as_index=False
).agg({
    "eligible_records": "sum",
    "clipped_low_records": "sum",
    "clipped_high_records": "sum"
})

clipping_display["clipping_pct"] = (
    (
        clipping_display["clipped_low_records"]
        + clipping_display["clipped_high_records"]
    )
    / clipping_display["eligible_records"]
    * 100
)

report = f"""
========================================================================
08 | FINAL ACTION-RISK INTEGRATION SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Registered models            : {len(integrated)}
Reproduced models            : {len(reproduction)}
Eligible scores reproduced   : 3056
Ineligible diagnostic slots  : 7236
Maximum raw difference       : {maximum_raw_difference:.3e}
Maximum clipped difference   : {maximum_clipped_difference:.3e}
Coefficient profiles         : {len(coefficients)}
Stability profiles           : {len(stability)}
Matched ranking profiles     : {len(ranking)}
Methodological requirements  : {len(requirements)}
Figures generated            : 3
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

MATCHED RANKING DIAGNOSTICS (80% OF ELIGIBLE ACTION ROWS)
{display.round(6).to_string(index=False)}

MODEL CLIPPING PROFILES
{clipping_display.round(4).to_string(index=False)}

RESEARCH STATUS
Action-risk integration      : COMPLETED
Model reproduction           : VALIDATED
Coefficient stability        : ASSESSED
Ranking agreement            : ASSESSED
Matched action availability  : PRESERVED
Diagnostic score role        : IN-SAMPLE ONLY
Primary comparison           : S04 VS S05 PRESERVED
Primary coverage target      : 80% PRESERVED
Primary hypothesis H3        : UNTESTED
Additional training          : NONE
Empirical policy selection   : NOT PERFORMED
Independent evaluation       : NOT PERFORMED
Frozen inference integration : PENDING
Formal hypothesis testing    : BLOCKED
Reserved calibration access  : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

report_path = (
    OUT / "reports/08_action_risk_integration_report.txt"
)

report_path.write_text(report)

SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 7,
    "script": "08",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,

    "registered_models": 12,
    "reproduced_models": 12,
    "eligible_scores_reproduced": 3056,
    "ineligible_diagnostic_slots": 7236,

    "maximum_raw_difference": maximum_raw_difference,
    "maximum_clipped_difference":
        maximum_clipped_difference,

    "coefficient_profiles": len(coefficients),
    "coefficient_stability_profiles": len(stability),
    "matched_ranking_profiles": len(ranking),

    "remaining_methodological_requirements":
        len(requirements),

    "figures_generated": 3,

    "action_risk_integration_completed": True,
    "model_reproduction_validated": True,
    "coefficient_stability_assessed": True,
    "matched_ranking_agreement_assessed": True,
    "reserved_prediction_guards_validated": True,

    "primary_comparison": ["S04", "S05"],
    "primary_coverage_target": 0.8,
    "primary_coverage_target_changed": False,

    "diagnostic_scores_policy_selection_eligible": False,
    "diagnostic_scores_evaluation_eligible": False,

    "additional_model_training_performed": False,
    "policy_selection_performed": False,
    "independent_evaluation_performed": False,

    "full_frozen_inference_reconciliation_completed": False,
    "secondary_policy_integration_completed": False,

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
