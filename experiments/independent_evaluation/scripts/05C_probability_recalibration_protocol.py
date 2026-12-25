import argparse
import hashlib
import json

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression


ROOT = Path.cwd()
WORK = ROOT / "experiments/independent_evaluation"

FROZEN = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

CONFIG = WORK / "configs"
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"

CHECKS = []
SOURCES = {}
SAVED = []

EPSILON = 1e-6
MINIMUM_RECORDS = 30

parser = argparse.ArgumentParser()

parser.add_argument(
    "--approve-protocol",
    action="store_true"
)

args = parser.parse_args()


def check(name, condition):

    condition = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if condition else "FAIL"
    })

    if not condition:
        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1048576), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def relative(path):
    return str(path.relative_to(ROOT))


def register(path):

    check(
        f"Source available: {path.name}",
        path.is_file()
    )

    SOURCES[relative(path)] = sha256(path)


def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=2) + "\n"
    )

    SAVED.append(path)


def save_csv(path, data):

    pd.DataFrame(data).to_csv(
        path, index=False
    )

    SAVED.append(path)


# ----------------------------------------------------------
# Synthetic probability recalibration interface
# ----------------------------------------------------------

class ProbabilityRecalibrator:

    def __init__(self, estimator_id, outer_fold):

        if estimator_id not in ["E03", "E04"]:
            raise ValueError("Unsupported estimator.")

        if outer_fold not in [1, 2, 3]:
            raise ValueError("Invalid outer fold.")

        self.estimator_id = estimator_id
        self.outer_fold = outer_fold
        self.model = None
        self.status = "NOT_FITTED"

    @staticmethod
    def transform_probabilities(probabilities):

        p = np.asarray(
            probabilities,
            dtype=float
        )

        if p.ndim != 1 or len(p) == 0:
            raise ValueError("Invalid probability shape.")

        if not np.isfinite(p).all():
            raise ValueError("Nonfinite probabilities.")

        if not ((p >= 0) & (p <= 1)).all():
            raise ValueError("Invalid probability range.")

        clipped = np.clip(
            p, EPSILON, 1 - EPSILON
        )

        logits = np.log(
            clipped / (1 - clipped)
        )

        return logits.reshape(-1, 1)

    def fit(
        self,
        probabilities,
        outcomes,
        role,
        outer_fold
    ):

        if role != "synthetic_calibration":

            raise PermissionError(
                "Empirical recalibration fitting prohibited."
            )

        if outer_fold != self.outer_fold:
            raise PermissionError("Outer-fold mismatch.")

        if self.status != "NOT_FITTED":
            raise RuntimeError("Refitting prohibited.")

        x = self.transform_probabilities(
            probabilities
        )

        y = np.asarray(outcomes)

        if y.shape != (len(x),):
            raise ValueError("Supervision alignment failure.")

        if not np.isin(y, [0, 1]).all():
            raise ValueError("Nonbinary outcomes.")

        if len(y) < MINIMUM_RECORDS:

            self.status = "INFEASIBLE_INSUFFICIENT_SUPPORT"

            return self

        if len(np.unique(y)) < 2:

            self.status = "INFEASIBLE_SINGLE_CLASS"

            return self

        if np.ptp(x) == 0:

            self.status = "INFEASIBLE_CONSTANT_SCORES"

            return self

        candidate = LogisticRegression(
            C=1.0,
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=2000,
            class_weight=None,
            random_state=42
        )

        candidate.fit(x, y)

        slope = float(candidate.coef_[0, 0])

        if not np.isfinite(slope):

            self.status = "INFEASIBLE_NONFINITE_MODEL"

            return self

        if slope <= 0:

            self.status = "INFEASIBLE_NONMONOTONIC_MAPPING"

            return self

        self.model = candidate
        self.status = "FITTED"

        return self

    def predict(
        self,
        probabilities,
        role,
        outer_fold
    ):

        if role != "synthetic_evaluation":

            raise PermissionError(
                "Empirical probability recalibration prohibited."
            )

        if outer_fold != self.outer_fold:
            raise PermissionError("Outer-fold mismatch.")

        if self.status != "FITTED":
            raise RuntimeError("Recalibrator unavailable.")

        x = self.transform_probabilities(
            probabilities
        )

        calibrated = self.model.predict_proba(x)[:, 1]

        if not np.isfinite(calibrated).all():
            raise RuntimeError("Invalid calibrated probabilities.")

        return calibrated


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
print("05C | PROBABILITY RECALIBRATION PROTOCOL")
print("=" * 72)


# ----------------------------------------------------------
# 1. Frozen integrity
# ----------------------------------------------------------

release_path = (
    FROZEN / "DSHC_v1_release_manifest.json"
)

check(
    "Frozen release manifest unchanged",
    sha256(release_path) ==
    "a109f60d8e1aec0cf51440acf0724379"
    "ab0724a81796bf8dbb37790d8d81511b"
)

release = json.loads(
    release_path.read_text()
)

check(
    "Frozen artifact count",
    len(release["artifacts"]) == 422
)

frozen_hashes = {}

for item in release["artifacts"]:

    path = FROZEN / item["path"]

    check(
        f"Frozen checksum: {item['path']}",
        path.is_file()
        and sha256(path) == item["sha256"]
    )

    frozen_hashes[path] = item["sha256"]


# ----------------------------------------------------------
# 2. Previous calibration integration contract
# ----------------------------------------------------------

previous_path = (
    CONFIG / "05B_aurc_calibration_contract.json"
)

manifest_path = (
    VALIDATED /
    "05B_aurc_calibration_integration_manifest.json"
)

approval_path = (
    CONFIG /
    "01B_practical_effect_calibration_contract.json"
)

for path in [
    previous_path,
    manifest_path,
    approval_path
]:

    register(path)

previous = json.loads(previous_path.read_text())
manifest = json.loads(manifest_path.read_text())
approval = json.loads(approval_path.read_text())

inventory = {
    item["path"]: item["sha256"]
    for item in manifest["artifacts"]
}

check(
    "Previous calibration contract checksum",
    inventory[relative(previous_path)]
    == sha256(previous_path)
)

check(
    "Previous AURC validation completed",
    previous["synthetic_aurc_validated"]
)

check(
    "Synthetic threshold transfer validated",
    previous["synthetic_threshold_transfer_validated"]
)

check(
    "Scientific approval preserved",
    approval["researcher_explicit_approval"]
)

for contract in [previous, approval]:

    for key in [
        "additional_training_authorized",
        "independent_prediction_authorized",
        "reserved_calibration_access_authorized",
        "outer_test_access_authorized"
    ]:

        check(
            f"Protected authorization: {key}",
            contract[key] is False
        )


# ----------------------------------------------------------
# 3. Final proposed coverage and calibration grid
# ----------------------------------------------------------

coverage_grid = sorted(set(
    previous["registered_coverage_grid"]
    + [previous["primary_coverage"]]
))

check(
    "All registered coverage points preserved",
    coverage_grid == [
        0.60, 0.70, 0.80, 0.90, 1.00
    ]
)

risk_targets = [
    0.25, 0.50, 0.75
]


# ----------------------------------------------------------
# 4. Controlled synthetic recalibration
# ----------------------------------------------------------

profiles = []
guard_rows = []

calibration_probabilities = np.linspace(
    0.01, 0.99, 80
)

calibration_outcomes = (
    calibration_probabilities >= 0.50
).astype(int)

evaluation_probabilities = np.linspace(
    0.05, 0.95, 40
)

for fold in [1, 2, 3]:

    for estimator_id in ["E03", "E04"]:

        prefix = f"{estimator_id}/Fold {fold}"

        calibrator = ProbabilityRecalibrator(
            estimator_id,
            fold
        )

        calibrator.fit(
            calibration_probabilities,
            calibration_outcomes,
            "synthetic_calibration",
            fold
        )

        check(
            f"{prefix}: calibrator fitted",
            calibrator.status == "FITTED"
        )

        calibrated = calibrator.predict(
            evaluation_probabilities,
            "synthetic_evaluation",
            fold
        )

        repeated = calibrator.predict(
            evaluation_probabilities,
            "synthetic_evaluation",
            fold
        )

        check(
            f"{prefix}: probability dimensions",
            calibrated.shape == (40,)
        )

        check(
            f"{prefix}: finite calibrated probabilities",
            np.isfinite(calibrated).all()
            and ((calibrated >= 0)
                 & (calibrated <= 1)).all()
        )

        check(
            f"{prefix}: monotonic ranking",
            np.all(np.diff(calibrated) > 0)
        )

        check(
            f"{prefix}: reproducibility",
            np.array_equal(
                calibrated, repeated
            )
        )

        for role in [
            "calibration",
            "test",
            "outer_test",
            "development_oof"
        ]:

            blocked = False

            try:

                calibrator.predict(
                    evaluation_probabilities,
                    role,
                    fold
                )

            except PermissionError:

                blocked = True

            check(
                f"{prefix}: reject role {role}",
                blocked
            )

            guard_rows.append({
                "estimator": estimator_id,
                "outer_fold": fold,
                "role": role,
                "status": "REJECTED"
            })

        blocked = False

        try:

            calibrator.fit(
                calibration_probabilities,
                calibration_outcomes,
                "calibration",
                fold
            )

        except PermissionError:

            blocked = True

        check(
            f"{prefix}: empirical fitting blocked",
            blocked
        )

        profiles.append({
            "estimator": estimator_id,
            "outer_fold": fold,
            "synthetic_calibration_records": 80,
            "synthetic_evaluation_records": 40,
            "slope": float(
                calibrator.model.coef_[0, 0]
            ),
            "intercept": float(
                calibrator.model.intercept_[0]
            ),
            "monotonic_mapping": True,
            "status": "VALIDATED"
        })


# ----------------------------------------------------------
# 5. Recalibration infeasibility handling
# ----------------------------------------------------------

failure_cases = [
    (
        "insufficient_support",
        np.linspace(0.1, 0.9, 20),
        np.array([0, 1] * 10),
        "INFEASIBLE_INSUFFICIENT_SUPPORT"
    ),
    (
        "single_class",
        np.linspace(0.1, 0.9, 40),
        np.ones(40, dtype=int),
        "INFEASIBLE_SINGLE_CLASS"
    ),
    (
        "constant_scores",
        np.full(40, 0.5),
        np.array([0, 1] * 20),
        "INFEASIBLE_CONSTANT_SCORES"
    ),
    (
        "reversed_relationship",
        calibration_probabilities,
        1 - calibration_outcomes,
        "INFEASIBLE_NONMONOTONIC_MAPPING"
    )
]

failure_profiles = []

for name, probabilities, outcomes, expected in failure_cases:

    calibrator = ProbabilityRecalibrator(
        "E03", 1
    )

    calibrator.fit(
        probabilities,
        outcomes,
        "synthetic_calibration",
        1
    )

    check(
        f"Recalibration failure case: {name}",
        calibrator.status == expected
    )

    failure_profiles.append({
        "case": name,
        "expected": expected,
        "observed": calibrator.status
    })


# ----------------------------------------------------------
# 6. Explicit protocol approval
# ----------------------------------------------------------

status = (
    "APPROVED"
    if args.approve_protocol
    else "PENDING APPROVAL"
)

contract_path = (
    CONFIG / "05C_final_calibration_protocol.json"
)

if contract_path.exists():

    existing = json.loads(
        contract_path.read_text()
    )

    check(
        "Existing approval cannot be downgraded",
        not (
            existing.get("researcher_explicit_approval")
            and not args.approve_protocol
        )
    )

protocol = {
    "research_name": "DSHC",
    "amendment_id": "DSHC_v1_Calibration_Reconciliation_01",
    "created_at":
        datetime.now(timezone.utc).isoformat(),

    "researcher_explicit_approval":
        args.approve_protocol,

    "approval_status": status,

    "primary_error_comparison": ["E03", "E04"],
    "primary_error_metric": "average_precision",
    "primary_error_probability_source":
        "Original uncalibrated probabilities",

    "primary_selective_comparison": ["S04", "S05"],
    "primary_coverage": 0.8,

    "coverage_grid": coverage_grid,

    "aurc": {
        "aggregation": "Retained requirement weighted",
        "integration": "Unnormalized trapezoidal area",
        "domain": "Common feasible registered coverage range",
        "minimum_common_points": 2,
        "extrapolate_to_zero": False,
        "undefined_if_insufficient_common_range": True,
        "approved": args.approve_protocol
    },

    "empirical_threshold_calibration": {
        "risk_targets": risk_targets,
        "minimum_retained_records": 30,
        "role": "SECONDARY_EXPLORATORY",
        "target_source": "Research planning targets",
        "practitioner_validated": False,
        "selection_scope": "Current outer reserved calibration",
        "test_threshold_adjustment": False,
        "formal_risk_guarantee": False,
        "approved": args.approve_protocol
    },

    "probability_recalibration": {
        "method": "Logistic sigmoid on clipped probability logits",
        "estimators": ["E03", "E04"],
        "fit_separately_per_outer_fold": True,
        "role": "SECONDARY",
        "epsilon": EPSILON,
        "regularization_C": 1.0,
        "solver": "lbfgs",
        "minimum_calibration_records": MINIMUM_RECORDS,
        "positive_slope_required": True,
        "parameter_tuning": False,
        "single_class_fallback": None,
        "infeasible_policy": "Report unavailable",
        "approved": args.approve_protocol
    },

    "primary_action_risk_recalibration": False,
    "D02_probability_recalibration": False,
    "primary_classification_threshold": 0.5,

    "synthetic_recalibration_validation": True,

    "additional_training_authorized": False,
    "independent_prediction_authorized": False,
    "reserved_calibration_access_authorized": False,
    "outer_test_access_authorized": False,
    "formal_hypothesis_testing_authorized": False,
    "hypotheses_tested": False,

    "source_artifacts": SOURCES
}


# ----------------------------------------------------------
# 7. Artifact preservation
# ----------------------------------------------------------

for path, expected in frozen_hashes.items():

    check(
        f"Frozen artifact preserved: {path.name}",
        sha256(path) == expected
    )

for source, expected in SOURCES.items():

    check(
        f"Inherited artifact preserved: {source}",
        sha256(ROOT / source) == expected
    )


# ----------------------------------------------------------
# 8. Save outputs
# ----------------------------------------------------------

save_csv(
    TABLES / "05C_synthetic_recalibration_profiles.csv",
    profiles
)

save_csv(
    TABLES / "05C_recalibration_failure_cases.csv",
    failure_profiles
)

save_csv(
    TABLES / "05C_prediction_guard_checks.csv",
    guard_rows
)

save_csv(
    TABLES / "05C_validation_checks.csv",
    CHECKS
)

save_json(
    contract_path,
    protocol
)

save_json(
    VALIDATED /
    "05C_final_calibration_protocol_manifest.json",
    {
        "status": "COMPLETED",
        "protocol_approval": status,
        "frozen_artifacts_verified": 422,
        "synthetic_recalibrators_fitted": len(profiles),
        "recalibration_failure_cases": len(failure_profiles),
        "validation_checks": len(CHECKS),
        "failed_validation_checks": 0,
        "input_artifacts": SOURCES,
        "artifacts": [
            {
                "path": relative(path),
                "sha256": sha256(path)
            }
            for path in SAVED
        ],
        "empirical_model_training_performed": False,
        "reserved_data_loaded": False
    }
)


# ----------------------------------------------------------
# 9. Compact final summary
# ----------------------------------------------------------

print("\n" + "=" * 72)
print("05C | FINAL CALIBRATION PROTOCOL SUMMARY")
print("=" * 72)

print("Frozen artifacts verified    : 422")
print("Complete coverage grid       :", coverage_grid)
print("Proposed risk targets        :", risk_targets)
print(f"Synthetic recalibrators      : {len(profiles)}")
print(f"Infeasibility cases validated: {len(failure_profiles)}")
print(f"Prediction guard checks      : {len(guard_rows)}")
print(f"Validation checks            : {len(CHECKS)}")
print("Failed validation checks     : 0")

print("\nRESEARCH STATUS")
print("Probability recalibration    : SYNTHETIC VALIDATED")
print(f"AURC convention              : {status}")
print(f"Calibration risk targets     : {status}")
print(f"Recalibration protocol       : {status}")
print("Primary H2 probabilities     : UNCHANGED")
print("Primary action-risk scores   : UNCHANGED")
print("Formal risk guarantee        : NOT ESTABLISHED")
print("Empirical model training     : NO")
print("Formal hypothesis testing    : BLOCKED")
print("Reserved calibration access  : BLOCKED")
print("Outer test access            : BLOCKED")
print("Frozen artifacts modified    : NO")

print("\n" + "=" * 72)
print("05C | CALIBRATION PROTOCOL REVIEW COMPLETED")
print("=" * 72)
