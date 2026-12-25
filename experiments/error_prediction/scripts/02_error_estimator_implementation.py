from pathlib import Path
from datetime import datetime, timezone
from tempfile import TemporaryDirectory
import hashlib
import json
import warnings

import numpy as np
import pandas as pd
import joblib

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
BASE = ROOT / "experiments/baselines"
ASSOC = ROOT / "experiments/defect_error_association"
WORK = ROOT / "experiments/error_prediction"

OUT = WORK / "outputs"
V = OUT / "validated"
T = OUT / "tables"
C = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

CHECKS = []
SAVED = []
VERIFIED = {}


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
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
        json.dumps(data, indent=2, allow_nan=False)
    )

    SAVED.append(path)


def save_csv(path, data):

    pd.DataFrame(data).to_csv(path, index=False)
    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 6 | DEFECT-INFORMED ERROR PREDICTION")
print("02 | ERROR ESTIMATOR IMPLEMENTATION")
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

        if directory == V and path.name.startswith("02_"):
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
    "Original frozen release unchanged",
    release_hash == initial["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check("Frozen artifact count", len(release["artifacts"]) == 422)

auth = read_json(C / "00_phase6_authorization.json")

check(
    "Development implementation authorized",
    auth["development_implementation_allowed"]
    and auth["development_error_estimator_fitting_allowed"]
)

check(
    "Reserved partitions and hypothesis testing blocked",
    not auth["outer_test_access_allowed"]
    and not auth["reserved_calibration_access_allowed"]
    and not auth["formal_hypothesis_testing_allowed"]
)

contract = read_json(
    BASE / "configs/13A_canonical_feature_contract.json"
)

FEATURES = contract["feature_columns"]

check(
    "Primary matched feature specification",
    FEATURES["E04"] == FEATURES["E03"] + [
        "predicted_non_conformance_probability"
    ]
)

check(
    "Primary supervision target preserved",
    contract["primary_error_target"]
    == "child_exact_set_error"
)


# ============================================================
# 2. REUSABLE ERROR ESTIMATOR MODULE
# ============================================================

module_path = WORK / "scripts/dshc_error_estimator.py"

module_code = '''
import warnings

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning


class ErrorEstimator:

    def __init__(
        self,
        estimator_id,
        feature_columns,
        outer_fold,
        oracle_only=False
    ):

        self.estimator_id = estimator_id
        self.feature_columns = list(feature_columns)
        self.outer_fold = int(outer_fold)
        self.oracle_only = bool(oracle_only)

        if not self.feature_columns:
            raise ValueError("Empty feature specification")

        if len(set(self.feature_columns)) != len(
            self.feature_columns
        ):
            raise ValueError("Duplicate feature names")

        if estimator_id == "E07" and not oracle_only:
            raise ValueError("E07 requires oracle-only mode")

        if not oracle_only and any(
            name.startswith("gold_")
            for name in self.feature_columns
        ):
            raise ValueError("Gold operational input prohibited")

        self.scaler = None
        self.model = None
        self.fitted = False
        self.fit_status = "NOT_FITTED"
        self.profile = None

    def _validate_features(self, features):

        if not isinstance(features, pd.DataFrame):
            raise TypeError("Expected pandas DataFrame")

        if features.columns.tolist() != self.feature_columns:
            raise ValueError("Feature schema or order mismatch")

        x = features.to_numpy(dtype=float)

        if len(x) == 0:
            raise ValueError("Empty feature matrix")

        if not np.isfinite(x).all():
            raise ValueError("Nonfinite feature values")

        return x

    def fit(
        self,
        features,
        outcome,
        role,
        outer_fold
    ):

        if role not in [
            "synthetic",
            "development_oof"
        ]:
            raise PermissionError("Unauthorized fitting role")

        if int(outer_fold) != self.outer_fold:
            raise PermissionError("Outer-fold mismatch")

        if self.fitted:
            raise RuntimeError("Refitting prohibited")

        x = self._validate_features(features)
        y = np.asarray(outcome)

        if y.ndim != 1 or len(y) != len(x):
            raise ValueError("Supervision shape mismatch")

        if not np.isin(y, [0, 1]).all():
            raise ValueError("Nonbinary supervision")

        self.profile = {
            "records": len(y),
            "error_records": int(y.sum()),
            "correct_records": int((y == 0).sum()),
            "features": x.shape[1],
            "constant_features": int(
                (np.ptp(x, axis=0) == 0).sum()
            ),
            "training_error_prevalence": float(y.mean())
        }

        if len(np.unique(y)) < 2:

            self.fit_status = "INFEASIBLE_SINGLE_CLASS"
            return self

        self.scaler = StandardScaler()

        z = self.scaler.fit_transform(x)

        self.model = LogisticRegression(
            C=1.0,
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=2000,
            class_weight=None,
            random_state=42
        )

        with warnings.catch_warnings(record=True) as captured:

            warnings.simplefilter("always")
            self.model.fit(z, y)

        if any(
            issubclass(w.category, ConvergenceWarning)
            for w in captured
        ):

            self.fit_status = "INFEASIBLE_NONCONVERGENCE"
            return self

        if not np.isfinite(self.model.coef_).all():
            raise RuntimeError("Nonfinite model coefficients")

        if not np.isfinite(self.model.intercept_).all():
            raise RuntimeError("Nonfinite intercept")

        self.fitted = True
        self.fit_status = "FITTED"

        self.profile["iterations"] = int(
            self.model.n_iter_[0]
        )

        return self

    def predict_proba(
        self,
        features,
        role,
        outer_fold
    ):

        if role not in [
            "synthetic",
            "development_fit_diagnostic"
        ]:
            raise PermissionError("Unauthorized prediction role")

        if int(outer_fold) != self.outer_fold:
            raise PermissionError("Outer-fold mismatch")

        if not self.fitted:
            raise RuntimeError("Estimator is not fitted")

        x = self._validate_features(features)

        z = self.scaler.transform(x)

        probability = self.model.predict_proba(z)[:, 1]

        if not np.isfinite(probability).all():
            raise RuntimeError("Nonfinite probabilities")

        if not ((probability >= 0) &
                (probability <= 1)).all():
            raise RuntimeError("Invalid probability range")

        return probability
'''

module_path.write_text(module_code.strip() + "\n")
SAVED.append(module_path)

from dshc_error_estimator import ErrorEstimator


# ============================================================
# 3. SYNTHETIC VALIDATION
# ============================================================

rng = np.random.default_rng(42)

columns = [
    "uncertainty",
    "linguistic_control",
    "constant_feature",
    "predicted_non_conformance_probability"
]

x = pd.DataFrame({
    "uncertainty": rng.uniform(0, 1, 300),
    "linguistic_control": rng.normal(0, 1, 300),
    "constant_feature": np.ones(300),
    "predicted_non_conformance_probability":
        rng.uniform(0, 1, 300)
})

logits = (
    -0.5
    + 2.0 * x["uncertainty"]
    + 0.5 * x["linguistic_control"]
    + x["predicted_non_conformance_probability"]
)

probability = 1 / (1 + np.exp(-logits))

y = (
    rng.random(len(x)) < probability
).astype(int)

estimator = ErrorEstimator(
    "SYNTHETIC",
    columns,
    outer_fold=1
)

estimator.fit(
    x, y,
    role="synthetic",
    outer_fold=1
)

check(
    "Synthetic estimator fitted",
    estimator.fitted
    and estimator.fit_status == "FITTED"
)

check(
    "Constant feature preserved",
    estimator.profile["constant_features"] == 1
    and estimator.model.coef_.shape == (1, 4)
)

check(
    "Training-only scaling mean reproduced",
    np.allclose(
        estimator.scaler.mean_,
        x.mean().to_numpy()
    )
)

check(
    "Constant feature scaling validated",
    estimator.scaler.scale_[2] == 1.0
)

check(
    "Constant feature coefficient zero",
    np.isclose(
        estimator.model.coef_[0, 2], 0
    )
)

p = estimator.predict_proba(
    x,
    role="synthetic",
    outer_fold=1
)

check(
    "Synthetic probability shape",
    p.shape == (300,)
)

check(
    "Synthetic probabilities valid",
    np.isfinite(p).all()
    and ((p >= 0) & (p <= 1)).all()
)

check(
    "Synthetic probabilities nonconstant",
    np.ptp(p) > 0
)


# ============================================================
# 4. DETERMINISM AND SERIALIZATION
# ============================================================

second = ErrorEstimator(
    "SYNTHETIC",
    columns,
    outer_fold=1
)

second.fit(
    x, y,
    role="synthetic",
    outer_fold=1
)

p2 = second.predict_proba(
    x,
    role="synthetic",
    outer_fold=1
)

check(
    "Repeated fitting reproducible",
    np.allclose(p, p2, atol=1e-12, rtol=0)
)

with TemporaryDirectory() as directory:

    path = Path(directory) / "synthetic.joblib"

    joblib.dump(estimator, path)

    restored = joblib.load(path)

    restored_p = restored.predict_proba(
        x,
        role="synthetic",
        outer_fold=1
    )

    check(
        "Serialization reproduces probabilities",
        np.array_equal(p, restored_p)
    )

    check(
        "Serialization preserves feature schema",
        restored.feature_columns == columns
    )


# ============================================================
# 5. FAILURE-MODE VALIDATION
# ============================================================

def expect_failure(name, exception, function):

    rejected = False

    try:
        function()

    except exception:
        rejected = True

    check(name, rejected)


expect_failure(
    "Reordered features rejected",
    ValueError,
    lambda: estimator.predict_proba(
        x[columns[::-1]],
        role="synthetic",
        outer_fold=1
    )
)

expect_failure(
    "Missing feature rejected",
    ValueError,
    lambda: estimator.predict_proba(
        x.drop(columns=["constant_feature"]),
        role="synthetic",
        outer_fold=1
    )
)

invalid = x.copy()
invalid.iloc[0, 0] = np.nan

expect_failure(
    "Missing values rejected",
    ValueError,
    lambda: estimator.predict_proba(
        invalid,
        role="synthetic",
        outer_fold=1
    )
)

invalid_inf = x.copy()
invalid_inf.iloc[0, 0] = np.inf

expect_failure(
    "Infinite values rejected",
    ValueError,
    lambda: estimator.predict_proba(
        invalid_inf,
        role="synthetic",
        outer_fold=1
    )
)

for role in ["test", "calibration", "outer_test"]:

    expect_failure(
        f"Prediction role blocked: {role}",
        PermissionError,
        lambda: estimator.predict_proba(
            x, role=role, outer_fold=1
        )
    )

    expect_failure(
        f"Fitting role blocked: {role}",
        PermissionError,
        lambda: ErrorEstimator(
            "SYNTHETIC", columns, 1
        ).fit(x, y, role=role, outer_fold=1)
    )

expect_failure(
    "Cross-fold prediction rejected",
    PermissionError,
    lambda: estimator.predict_proba(
        x,
        role="synthetic",
        outer_fold=2
    )
)

expect_failure(
    "Repeated fitting rejected",
    RuntimeError,
    lambda: estimator.fit(
        x, y,
        role="synthetic",
        outer_fold=1
    )
)

expect_failure(
    "Gold operational feature rejected",
    ValueError,
    lambda: ErrorEstimator(
        "E04",
        ["gold_non_conformance"],
        outer_fold=1
    )
)

expect_failure(
    "Oracle requires explicit isolation",
    ValueError,
    lambda: ErrorEstimator(
        "E07",
        FEATURES["E07"],
        outer_fold=1
    )
)

single_class = ErrorEstimator(
    "SYNTHETIC",
    columns,
    outer_fold=1
)

single_class.fit(
    x,
    np.ones(len(x)),
    role="synthetic",
    outer_fold=1
)

check(
    "Single-class supervision marked infeasible",
    not single_class.fitted
    and single_class.fit_status
    == "INFEASIBLE_SINGLE_CLASS"
)

expect_failure(
    "Infeasible estimator cannot predict",
    RuntimeError,
    lambda: single_class.predict_proba(
        x,
        role="synthetic",
        outer_fold=1
    )
)


# ============================================================
# 6. MODEL CONTRACT
# ============================================================

save_json(
    C / "02_error_estimator_model_contract.json",
    {
        "algorithm": "Binary logistic regression",
        "regularization": "L2",
        "C": 1.0,
        "solver": "lbfgs",
        "max_iter": 2000,
        "random_state": 42,
        "class_weight": None,
        "feature_scaling": "StandardScaler",
        "constant_features_preserved": True,
        "hyperparameter_tuning": False,
        "target": "child_exact_set_error",
        "primary_comparison": ["E03", "E04"],
        "training_scope": "Separate outer development OOF",
        "single_class_policy": "Mark infeasible",
        "nonconvergence_policy": "Mark infeasible",
        "oracle_estimator": "E07",
        "oracle_operationally_eligible": False,
        "synthetic_validation_only": True,
        "in_sample_performance_claims_allowed": False,
        "outer_test_access": False,
        "reserved_calibration_access": False
    }
)

save_json(
    V / "02_synthetic_estimator_profile.json",
    {
        "synthetic_training_profile": estimator.profile,
        "minimum_probability": float(p.min()),
        "maximum_probability": float(p.max()),
        "probability_standard_deviation": float(p.std()),
        "determinism_validated": True,
        "serialization_validated": True,
        "actual_research_models_trained": False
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

save_csv(
    T / "02_error_estimator_validation_checks.csv",
    CHECKS
)


# ============================================================
# 8. FINAL REPORT AND MANIFEST
# ============================================================

report = f"""
========================================================================
02 | FINAL ERROR ESTIMATOR IMPLEMENTATION SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Synthetic training records   : 300
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

RESEARCH STATUS
Error estimator implementation: COMPLETED
Feature scaling              : VALIDATED
Constant feature handling    : VALIDATED
Probability generation       : VALIDATED
Serialization                : VALIDATED
Reproducibility              : VALIDATED
Unauthorized roles           : BLOCKED
Actual estimator training    : NOT STARTED
Formal hypothesis testing    : BLOCKED
Reserved calibration access  : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

report_path = OUT / "reports/02_error_estimator_implementation_report.txt"
report_path.write_text(report)
SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 6,
    "script": "02",
    "created_at": datetime.now(timezone.utc).isoformat(),

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,
    "synthetic_training_records": 300,

    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,

    "error_estimator_implemented": True,
    "synthetic_validation_completed": True,
    "scaling_validated": True,
    "serialization_validated": True,
    "reproducibility_validated": True,

    "error_estimator_training_performed": False,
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
    V / "02_error_estimator_implementation_manifest.json",
    manifest
)

print(report)
