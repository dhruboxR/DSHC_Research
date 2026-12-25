from pathlib import Path
from datetime import datetime, timezone
from tempfile import TemporaryDirectory
import hashlib
import json
import ast

import numpy as np
import pandas as pd
import joblib


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

BASE = ROOT / "experiments/baselines"
ASSOC = ROOT / "experiments/defect_error_association"
ERROR = ROOT / "experiments/error_prediction"
WORK = ROOT / "experiments/selective_classification"

OUT = WORK / "outputs"
V = OUT / "validated"
T = OUT / "tables"
C = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

CHECKS, SAVED, VERIFIED = [], [], {}


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1048576), b""
        ):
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
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )
    )

    SAVED.append(path)


def save_csv(path, data):
    pd.DataFrame(data).to_csv(path, index=False)
    SAVED.append(path)


def expect_failure(name, exception, function):

    rejected = False

    try:
        function()
    except exception:
        rejected = True

    check(name, rejected)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 7 | SELECTIVE HIERARCHICAL CLASSIFICATION")
print("04 | ACTION-RISK ESTIMATOR IMPLEMENTATION")
print("=" * 72)


# ============================================================
# 1. INHERITED ARTIFACT INTEGRITY
# ============================================================

for directory in [
    BASE / "outputs/validated",
    ASSOC / "outputs/validated",
    ERROR / "outputs/validated",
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

            if sha256(ROOT / relative) != expected:
                raise RuntimeError(
                    f"Checksum mismatch: {relative}"
                )

            if relative in VERIFIED:
                check(
                    f"Consistent digest: {relative}",
                    VERIFIED[relative] == expected
                )

            VERIFIED[relative] = expected


release_path = FREEZE / "DSHC_v1_release_manifest.json"

release = read_json(release_path)
release_hash = sha256(release_path)

initial = read_json(
    V / "00_phase7_workspace_manifest.json"
)

check(
    "Frozen release unchanged",
    release_hash == initial[
        "frozen_release_manifest_sha256"
    ]
)

inventory = {
    item["path"]: item["sha256"]
    for item in release["artifacts"]
}

check("Frozen artifact count", len(inventory) == 422)

for relative, expected in inventory.items():

    if sha256(FREEZE / relative) != expected:
        raise RuntimeError(
            f"Frozen checksum mismatch: {relative}"
        )


def frozen_file(filename):

    matches = [
        relative
        for relative in inventory
        if Path(relative).name == filename
    ]

    check(
        f"Unique frozen file: {filename}",
        len(matches) == 1
    )

    return FREEZE / matches[0]


def verified_file(path):

    relative = str(path.relative_to(ROOT))

    check(
        f"Verified input: {relative}",
        relative in VERIFIED
        and sha256(path) == VERIFIED[relative]
    )

    return path


# ============================================================
# 2. AUTHORIZATION AND SUPERVISION READINESS
# ============================================================

auth = read_json(
    verified_file(
        C / "00_phase7_authorization.json"
    )
)

check(
    "Synthetic implementation authorized",
    auth["development_implementation_allowed"]
    and auth["synthetic_policy_validation_allowed"]
)

check(
    "Actual action-risk training remains blocked",
    not auth["action_risk_model_fitting_allowed"]
)

check(
    "Reserved evaluation blocked",
    not auth["outer_test_access_allowed"]
    and not auth["reserved_calibration_access_allowed"]
    and not auth["formal_hypothesis_testing_allowed"]
)

previous = read_json(
    V / "03_action_supervision_manifest.json"
)

check(
    "Loss supervision constructed",
    previous["action_loss_supervision_constructed"]
    and previous[
        "frozen_loss_utility_reconciliation_completed"
    ]
)

check(
    "Eligible supervision counts reconciled",
    previous["fine_loss_targets"] == 552
    and previous["parent_loss_targets"] == 976
    and previous[
        "total_eligible_action_loss_targets"
    ] == 1528
)

contract = read_json(
    verified_file(
        BASE / "configs/13A_canonical_feature_contract.json"
    )
)

FEATURES = contract["feature_columns"]

check(
    "Matched operational feature sets",
    len(FEATURES["E03"]) == 155
    and len(FEATURES["E04"]) == 156
    and FEATURES["E04"] == FEATURES["E03"] + [
        "predicted_non_conformance_probability"
    ]
)

check(
    "Gold features excluded",
    not any(
        name.startswith("gold_")
        for name in FEATURES["E04"]
    )
)


# ============================================================
# 3. RECOVER EXACT FROZEN ACTION-RISK SPECIFICATIONS
# ============================================================

protocol_names = [
    "11C_final_experimental_specification.json",
    "08_selective_prediction_policy.json",
    "08_selective_comparison_policy.json"
]

protocol_evidence = {}
protocol_extracts = []


def relevant_sections(value, path=""):

    results = []

    keywords = [
        "action_risk",
        "action-risk",
        "ridge",
        "ar01",
        "ar02",
        "ar03",
        "ar04",
        "minimum_eligible",
        "minimum_training",
        "support_minimum"
    ]

    if isinstance(value, dict):

        for key, item in value.items():

            current = (
                f"{path}.{key}" if path else key
            )

            normalized = key.lower()

            if any(k in normalized for k in keywords):

                results.append({
                    "path": current,
                    "value": item
                })

            else:
                results.extend(
                    relevant_sections(item, current)
                )

    elif isinstance(value, list):

        for index, item in enumerate(value):

            results.extend(
                relevant_sections(
                    item, f"{path}[{index}]"
                )
            )

    elif isinstance(value, str):

        if any(
            k in value.lower()
            for k in keywords
        ):

            results.append({
                "path": path,
                "value": value
            })

    return results


for filename in protocol_names:

    path = frozen_file(filename)
    document = read_json(path)

    protocol_evidence[filename] = {
        "path": str(path.relative_to(FREEZE)),
        "sha256": sha256(path),
        "document": document
    }

    for item in relevant_sections(document):

        protocol_extracts.append({
            "source": filename,
            **item
        })


save_json(
    V / "04_frozen_action_risk_protocol_evidence.json",
    protocol_evidence
)

save_json(
    V / "04_action_risk_protocol_extracts.json",
    protocol_extracts
)


# Recover the exact frozen candidate function body.

candidate_path = frozen_file(
    "dshc_selective_policy_v2.py"
)

tree = ast.parse(candidate_path.read_text())

functions = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "construct_action_candidates"
]

check(
    "Frozen candidate function recovered",
    len(functions) == 1
)

candidate_source = ast.get_source_segment(
    candidate_path.read_text(),
    functions[0]
)

save_json(
    V / "04_frozen_candidate_utility_evidence.json",
    {
        "path": str(
            candidate_path.relative_to(FREEZE)
        ),
        "sha256": sha256(candidate_path),
        "function_source": candidate_source
    }
)


# ============================================================
# 4. REUSABLE ACTION-RISK ESTIMATOR MODULE
# ============================================================

module_path = (
    WORK / "scripts/dshc_action_risk_estimator.py"
)

module_code = '''
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


MODEL_REGISTER = {
    "AR01": ("E03", "FINE"),
    "AR02": ("E03", "PARENT"),
    "AR03": ("E04", "FINE"),
    "AR04": ("E04", "PARENT")
}


class ActionRiskEstimator:

    def __init__(
        self,
        model_id,
        feature_columns,
        outer_fold,
        alpha=1.0,
        minimum_records=50,
        minimum_components=10
    ):

        if model_id not in MODEL_REGISTER:
            raise ValueError("Unknown action-risk model")

        self.model_id = model_id

        self.feature_set, self.action = (
            MODEL_REGISTER[model_id]
        )

        self.feature_columns = list(feature_columns)
        self.outer_fold = int(outer_fold)

        if not self.feature_columns:
            raise ValueError("Empty feature specification")

        if len(set(self.feature_columns)) != len(
            self.feature_columns
        ):
            raise ValueError("Duplicate features")

        if any(
            name.startswith("gold_")
            or name.startswith("realized_")
            for name in self.feature_columns
        ):
            raise ValueError("Prohibited operational feature")

        if alpha != 1.0:
            raise ValueError("Unapproved Ridge alpha")

        self.alpha = float(alpha)

        self.minimum_records = int(minimum_records)

        self.minimum_components = int(
            minimum_components
        )

        if (
            self.minimum_records < 1
            or self.minimum_components < 1
        ):
            raise ValueError("Invalid support requirements")

        self.scaler = None
        self.model = None
        self.constant_risk = None

        self.fitted = False
        self.fit_attempted = False
        self.fit_status = "NOT_FITTED"

        self.profile = None

    def _features(self, frame):

        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Expected pandas DataFrame")

        if frame.columns.tolist() != self.feature_columns:
            raise ValueError("Feature schema mismatch")

        x = frame.to_numpy(dtype=float)

        if len(x) == 0:
            raise ValueError("Empty feature matrix")

        if not np.isfinite(x).all():
            raise ValueError("Nonfinite feature values")

        return x

    def _eligibility(self, eligibility, n):

        mask = np.asarray(eligibility)

        if mask.ndim != 1 or len(mask) != n:
            raise ValueError("Eligibility shape mismatch")

        if not np.isin(mask, [True, False]).all():
            raise ValueError("Nonbinary eligibility")

        return mask.astype(bool)

    def fit(
        self,
        features,
        losses,
        eligibility,
        leakage_groups,
        role,
        outer_fold
    ):

        # Actual development fitting remains disabled.
        # Later integration requires a separately approved
        # authorization interface.

        if role != "synthetic":
            raise PermissionError(
                "Only synthetic fitting is authorized"
            )

        if int(outer_fold) != self.outer_fold:
            raise PermissionError("Outer-fold mismatch")

        if self.fit_attempted:
            raise RuntimeError("Repeated fitting prohibited")

        x = self._features(features)
        mask = self._eligibility(eligibility, len(x))

        y = np.asarray(losses, dtype=float)
        groups = np.asarray(leakage_groups)

        if y.shape != (len(x),):
            raise ValueError("Loss shape mismatch")

        if groups.shape != (len(x),):
            raise ValueError("Group shape mismatch")

        if not np.isfinite(y[mask]).all():
            raise ValueError("Eligible losses must be finite")

        if not (
            (y[mask] >= 0) & (y[mask] <= 1)
        ).all():
            raise ValueError("Loss outside [0, 1]")

        if not np.isnan(y[~mask]).all():
            raise ValueError(
                "Ineligible losses must be NaN"
            )

        if pd.isna(groups[mask]).any():
            raise ValueError("Missing leakage component")

        if any(
            not str(g).strip() for g in groups[mask]
        ):
            raise ValueError("Blank leakage component")

        fit_x = x[mask]
        fit_y = y[mask]

        components = int(
            len(np.unique(groups[mask]))
        )

        self.fit_attempted = True

        self.profile = {
            "population_records": len(x),
            "eligible_records": len(fit_y),
            "eligible_components": components,
            "features": x.shape[1]
        }

        if (
            len(fit_y) < self.minimum_records
            or components < self.minimum_components
        ):

            self.fit_status = "INFEASIBLE_INSUFFICIENT_SUPPORT"
            return self

        self.profile["mean_training_loss"] = float(
            fit_y.mean()
        )

        self.profile["constant_features"] = int(
            (np.ptp(fit_x, axis=0) == 0).sum()
        )

        # Constant supervision uses the observed mean.

        if np.ptp(fit_y) == 0:

            self.constant_risk = float(fit_y.mean())

            self.fitted = True
            self.fit_status = "FITTED_CONSTANT_MEAN"

            return self

        self.scaler = StandardScaler()

        z = self.scaler.fit_transform(fit_x)

        self.model = Ridge(
            alpha=self.alpha,
            fit_intercept=True,
            solver="auto"
        )

        self.model.fit(z, fit_y)

        if not np.isfinite(self.model.coef_).all():
            raise RuntimeError("Nonfinite coefficients")

        if not np.isfinite(self.model.intercept_):
            raise RuntimeError("Nonfinite intercept")

        self.fitted = True
        self.fit_status = "FITTED_RIDGE"

        return self

    def predict(
        self,
        features,
        eligibility,
        role,
        outer_fold
    ):

        if role != "synthetic":
            raise PermissionError(
                "Only synthetic prediction authorized"
            )

        if int(outer_fold) != self.outer_fold:
            raise PermissionError("Outer-fold mismatch")

        if not self.fitted:
            raise RuntimeError("Estimator is not fitted")

        x = self._features(features)
        mask = self._eligibility(eligibility, len(x))

        risk = np.full(len(x), np.nan, dtype=float)

        if not mask.any():
            return risk

        if self.constant_risk is not None:

            risk[mask] = self.constant_risk

        else:

            z = self.scaler.transform(x[mask])

            raw = self.model.predict(z)

            if not np.isfinite(raw).all():
                raise RuntimeError("Nonfinite action risks")

            risk[mask] = np.clip(raw, 0.0, 1.0)

        return risk
'''

module_path.write_text(
    module_code.strip() + "\n"
)

SAVED.append(module_path)

from dshc_action_risk_estimator import (
    ActionRiskEstimator,
    MODEL_REGISTER
)


# ============================================================
# 5. SYNTHETIC VALIDATION
# ============================================================

rng = np.random.default_rng(42)

N = 240

eligible = np.arange(N) < 180

groups = np.array([
    f"component_{i % 20:02d}"
    for i in range(N)
])

columns = FEATURES["E03"]

x = pd.DataFrame(
    rng.normal(size=(N, len(columns))),
    columns=columns
)

# Preserve a constant operational feature.

x[columns[-1]] = 1.0

# Extreme ineligible values test eligible-only scaling.

x.loc[~eligible, columns[0]] = 10000.0

x04 = x.copy()

x04["predicted_non_conformance_probability"] = (
    rng.uniform(0, 1, N)
)

fine_loss = np.clip(
    0.35
    + 0.15 * x[columns[0]].to_numpy()
    + rng.normal(0, 0.12, N),
    0,
    1
)

parent_loss = np.clip(
    0.55
    + 0.10 * x[columns[1]].to_numpy()
    + rng.normal(0, 0.10, N),
    0,
    1
)

fine_loss[~eligible] = np.nan
parent_loss[~eligible] = np.nan

synthetic_profiles = []


def make_model(model_id):

    feature_set, action = MODEL_REGISTER[model_id]

    return ActionRiskEstimator(
        model_id=model_id,
        feature_columns=FEATURES[feature_set],
        outer_fold=1
    )


for model_id in MODEL_REGISTER:

    feature_set, action = MODEL_REGISTER[model_id]

    frame = x if feature_set == "E03" else x04

    losses = (
        fine_loss if action == "FINE"
        else parent_loss
    )

    model = make_model(model_id)

    model.fit(
        frame,
        losses,
        eligible,
        groups,
        role="synthetic",
        outer_fold=1
    )

    check(
        f"{model_id}: Ridge fitting",
        model.fitted
        and model.fit_status == "FITTED_RIDGE"
    )

    check(
        f"{model_id}: eligible-only training",
        model.profile["eligible_records"] == 180
        and model.profile["eligible_components"] == 20
    )

    check(
        f"{model_id}: eligible-only scaling",
        np.allclose(
            model.scaler.mean_,
            frame.loc[eligible].mean().to_numpy()
        )
    )

    check(
        f"{model_id}: constant feature retained",
        model.profile["constant_features"] == 1
    )

    check(
        f"{model_id}: constant coefficient zero",
        np.isclose(
            model.model.coef_[len(columns) - 1],
            0,
            atol=1e-10
        )
    )

    scores = model.predict(
        frame,
        eligible,
        role="synthetic",
        outer_fold=1
    )

    check(
        f"{model_id}: valid eligible risks",
        np.isfinite(scores[eligible]).all()
        and (
            (scores[eligible] >= 0)
            & (scores[eligible] <= 1)
        ).all()
    )

    check(
        f"{model_id}: ineligible risks remain NaN",
        np.isnan(scores[~eligible]).all()
    )

    check(
        f"{model_id}: no eligible candidates",
        np.isnan(
            model.predict(
                frame,
                np.zeros(N, dtype=bool),
                role="synthetic",
                outer_fold=1
            )
        ).all()
    )

    raw = model.model.predict(
        model.scaler.transform(
            frame.loc[eligible].to_numpy()
        )
    )

    check(
        f"{model_id}: clipping reproduced",
        np.allclose(
            scores[eligible],
            np.clip(raw, 0, 1)
        )
    )

    extreme = frame.copy()

    extreme.loc[:, columns[0]] = np.linspace(
        -100000, 100000, N
    )

    extreme_raw = model.model.predict(
        model.scaler.transform(
            extreme.loc[eligible].to_numpy()
        )
    )

    extreme_scores = model.predict(
        extreme,
        eligible,
        role="synthetic",
        outer_fold=1
    )

    check(
        f"{model_id}: extreme-score clipping",
        np.allclose(
            extreme_scores[eligible],
            np.clip(extreme_raw, 0, 1)
        )
    )

    with TemporaryDirectory() as directory:

        path = Path(directory) / "synthetic.joblib"

        joblib.dump(model, path)
        restored = joblib.load(path)

        reproduced = restored.predict(
            frame,
            eligible,
            role="synthetic",
            outer_fold=1
        )

        check(
            f"{model_id}: serialization reproduction",
            np.array_equal(
                scores,
                reproduced,
                equal_nan=True
            )
        )

    second = make_model(model_id)

    second.fit(
        frame,
        losses,
        eligible,
        groups,
        role="synthetic",
        outer_fold=1
    )

    check(
        f"{model_id}: deterministic fitting",
        np.allclose(
            scores,
            second.predict(
                frame,
                eligible,
                role="synthetic",
                outer_fold=1
            ),
            equal_nan=True,
            atol=1e-12,
            rtol=0
        )
    )

    synthetic_profiles.append({
        "model": model_id,
        "feature_set": feature_set,
        "action": action,
        **model.profile,
        "minimum_risk": float(
            np.nanmin(scores)
        ),
        "maximum_risk": float(
            np.nanmax(scores)
        ),
        "fit_status": model.fit_status,
        "synthetic_only": True
    })


# ============================================================
# 6. CONSTANT SUPERVISION AND SUPPORT VALIDATION
# ============================================================

constant = make_model("AR01")

constant_loss = np.where(
    eligible,
    0.4,
    np.nan
)

constant.fit(
    x,
    constant_loss,
    eligible,
    groups,
    role="synthetic",
    outer_fold=1
)

check(
    "Constant supervision fallback",
    constant.fitted
    and constant.fit_status == "FITTED_CONSTANT_MEAN"
    and np.isclose(constant.constant_risk, 0.4)
)

constant_scores = constant.predict(
    x,
    eligible,
    role="synthetic",
    outer_fold=1
)

check(
    "Constant supervision prediction",
    np.allclose(constant_scores[eligible], 0.4)
    and np.isnan(constant_scores[~eligible]).all()
)

small_mask = np.arange(N) < 49

small_loss = np.where(
    small_mask,
    0.5,
    np.nan
)

insufficient = make_model("AR01")

insufficient.fit(
    x,
    small_loss,
    small_mask,
    groups,
    role="synthetic",
    outer_fold=1
)

check(
    "Insufficient record support rejected",
    not insufficient.fitted
    and insufficient.fit_status
    == "INFEASIBLE_INSUFFICIENT_SUPPORT"
)

insufficient_groups = make_model("AR01")

insufficient_groups.fit(
    x,
    fine_loss,
    eligible,
    np.repeat("single_component", N),
    role="synthetic",
    outer_fold=1
)

check(
    "Insufficient component support rejected",
    not insufficient_groups.fitted
    and insufficient_groups.fit_status
    == "INFEASIBLE_INSUFFICIENT_SUPPORT"
)

expect_failure(
    "Unsupported estimator cannot predict",
    RuntimeError,
    lambda: insufficient.predict(
        x,
        eligible,
        role="synthetic",
        outer_fold=1
    )
)


# ============================================================
# 7. FAILURE-MODE VALIDATION
# ============================================================

invalid_loss = fine_loss.copy()
invalid_loss[0] = np.nan

expect_failure(
    "Missing eligible loss rejected",
    ValueError,
    lambda: make_model("AR01").fit(
        x, invalid_loss, eligible, groups,
        role="synthetic",
        outer_fold=1
    )
)

invalid_loss = fine_loss.copy()
invalid_loss[0] = 1.1

expect_failure(
    "Out-of-range loss rejected",
    ValueError,
    lambda: make_model("AR01").fit(
        x, invalid_loss, eligible, groups,
        role="synthetic",
        outer_fold=1
    )
)

invalid_loss = fine_loss.copy()
invalid_loss[-1] = 0.0

expect_failure(
    "Finite ineligible loss rejected",
    ValueError,
    lambda: make_model("AR01").fit(
        x, invalid_loss, eligible, groups,
        role="synthetic",
        outer_fold=1
    )
)

invalid_x = x.copy()
invalid_x.iloc[0, 0] = np.inf

expect_failure(
    "Nonfinite operational feature rejected",
    ValueError,
    lambda: make_model("AR01").fit(
        invalid_x, fine_loss, eligible, groups,
        role="synthetic",
        outer_fold=1
    )
)

expect_failure(
    "Reordered feature schema rejected",
    ValueError,
    lambda: constant.predict(
        x[columns[::-1]],
        eligible,
        role="synthetic",
        outer_fold=1
    )
)

expect_failure(
    "Gold operational feature rejected",
    ValueError,
    lambda: ActionRiskEstimator(
        "AR01",
        ["gold_non_conformance"],
        outer_fold=1
    )
)

expect_failure(
    "Realized loss operational feature rejected",
    ValueError,
    lambda: ActionRiskEstimator(
        "AR01",
        ["realized_fine_loss"],
        outer_fold=1
    )
)

for role in [
    "development_oof",
    "calibration",
    "outer_test"
]:

    expect_failure(
        f"Unauthorized fitting role: {role}",
        PermissionError,
        lambda: make_model("AR01").fit(
            x, fine_loss, eligible, groups,
            role=role,
            outer_fold=1
        )
    )

    expect_failure(
        f"Unauthorized prediction role: {role}",
        PermissionError,
        lambda: constant.predict(
            x,
            eligible,
            role=role,
            outer_fold=1
        )
    )

expect_failure(
    "Cross-fold prediction rejected",
    PermissionError,
    lambda: constant.predict(
        x,
        eligible,
        role="synthetic",
        outer_fold=2
    )
)

expect_failure(
    "Repeated fitting rejected",
    RuntimeError,
    lambda: constant.fit(
        x,
        constant_loss,
        eligible,
        groups,
        role="synthetic",
        outer_fold=1
    )
)


# ============================================================
# 8. PROVISIONAL MODEL CONTRACT
# ============================================================

save_csv(
    T / "04_synthetic_action_risk_profiles.csv",
    synthetic_profiles
)

save_json(
    C / "04_action_risk_estimator_contract.json",
    {
        "research_name": "DSHC",
        "research_question": "RQ3",

        "model_register": {
            model_id: {
                "feature_set": feature_set,
                "action": action,
                "feature_columns": FEATURES[feature_set]
            }
            for model_id, (feature_set, action)
            in MODEL_REGISTER.items()
        },

        "algorithm": "Ridge",
        "alpha": 1.0,
        "fit_intercept": True,
        "solver": "auto",
        "feature_scaling": "StandardScaler",
        "fit_eligible_rows_only": True,
        "prediction_clipping": [0.0, 1.0],

        "constant_supervision_policy":
            "Observed eligible training mean",

        "minimum_training_records": 50,
        "minimum_training_components": 10,

        "insufficient_support_policy":
            "Mark infeasible",

        "support_requirements_provisional": True,

        "ineligible_target": "NaN",
        "ineligible_prediction": "NaN",

        "hyperparameter_tuning": False,
        "synthetic_validation_only": True,

        "exact_frozen_specification_reconciled": False,
        "frozen_candidate_utility_reconciled": False,

        "actual_development_fitting_authorized": False,
        "actual_development_fitting_performed": False,

        "gold_operational_features_allowed": False,
        "phase6_fitted_scores_used_as_action_risks": False,

        "independent_evaluation_performed": False,
        "formal_hypothesis_testing_performed": False,
        "outer_test_access": False,
        "reserved_calibration_access": False
    }
)


# ============================================================
# 9. ARTIFACT PRESERVATION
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

check("Inherited artifacts preserved", True)

save_csv(
    T / "04_action_risk_validation_checks.csv",
    CHECKS
)


# ============================================================
# 10. COMPACT REPORT AND MANIFEST
# ============================================================

report = f"""
========================================================================
04 | FINAL ACTION-RISK IMPLEMENTATION SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Model configurations          : 4
Synthetic records             : 240
Synthetic eligible records    : 180
Synthetic leakage components  : 20
Synthetic models validated    : {len(synthetic_profiles)}
Validation checks             : {len(CHECKS)}
Failed validation checks      : 0

RESEARCH STATUS
Action-risk implementation    : COMPLETED (SYNTHETIC)
Eligible-only scaling         : VALIDATED
Constant supervision          : VALIDATED
Risk clipping                 : VALIDATED
Insufficient support handling : VALIDATED
Model serialization           : VALIDATED
Ineligible risk policy        : NaN VALIDATED
Frozen specification evidence : RECOVERED
Frozen specification review   : PENDING
Frozen candidate review       : PENDING
Actual action-risk training   : BLOCKED
Primary hypothesis H3         : UNTESTED
Reserved calibration access   : BLOCKED
Outer test access             : BLOCKED
Frozen artifacts modified     : NO
"""

report_path = (
    OUT / "reports/04_action_risk_implementation_report.txt"
)

report_path.write_text(report)
SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 7,
    "script": "04",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,

    "action_risk_configurations": 4,
    "synthetic_models_validated": len(synthetic_profiles),
    "synthetic_records": 240,
    "synthetic_eligible_records": 180,

    "action_risk_estimator_implemented": True,
    "synthetic_validation_completed": True,

    "eligible_only_scaling_validated": True,
    "constant_supervision_validated": True,
    "risk_clipping_validated": True,
    "support_handling_validated": True,
    "serialization_validated": True,
    "ineligible_risk_policy_validated": True,

    "frozen_specification_evidence_recovered": True,
    "frozen_specification_reconciled": False,
    "frozen_candidate_utility_reconciled": False,

    "action_risk_training_authorized": False,
    "action_risk_training_performed": False,

    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,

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
    V / "04_action_risk_estimator_manifest.json",
    manifest
)

print(report)

print("\nFROZEN ACTION-RISK PROTOCOL EXTRACTS")

for item in protocol_extracts:

    print(
        f"\n{item['source']} | {item['path']}"
    )

    print(
        json.dumps(
            item["value"],
            indent=2,
            ensure_ascii=False
        )
    )

print("\nFROZEN CANDIDATE FUNCTION")
print(candidate_source)
