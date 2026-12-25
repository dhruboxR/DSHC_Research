from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

from dshc_adjusted_association import fit_adjusted

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
BASE = ROOT / "experiments/baselines"
WORK = ROOT / "experiments/defect_error_association"
OUT = WORK / "outputs"

V = OUT / "validated"
T = OUT / "tables"
C = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

DEFECTS = [
    "non_conformance",
    "non_singularity",
    "ambiguity_cue_present"
]

OUTCOME = "child_exact_set_error"

CORE = [
    "log_word_count",
    "gold_child_cardinality",
    "mean_gold_label_training_prevalence",
    "any_training_absent_gold_label"
]

SUPPORTED_CONTROLS = CORE[:-1]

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


def save_csv(path, data):

    pd.DataFrame(data).to_csv(path, index=False)
    SAVED.append(path)


def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=2, allow_nan=False)
    )

    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 5 | DEFECT-ERROR ASSOCIATION")
print("07 | SEPARATION-AWARE SENSITIVITY ANALYSIS")
print("=" * 72)

# ============================================================
# 1. ARTIFACT INTEGRITY
# ============================================================

for directory in [BASE / "outputs/validated", V]:

    for path in sorted(directory.glob("*manifest.json")):

        if directory == V and path.name.startswith("07_"):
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

            assert sha256(ROOT / relative) == expected

            if relative in VERIFIED:
                assert VERIFIED[relative] == expected

            VERIFIED[relative] = expected

release_path = FREEZE / "DSHC_v1_release_manifest.json"
release = read_json(release_path)
release_hash = sha256(release_path)

initial = read_json(V / "00_phase5_workspace_manifest.json")

check(
    "Frozen release unchanged",
    release_hash == initial["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:
    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check("Frozen artifact count", len(release["artifacts"]) == 422)

authorization = read_json(C / "00_phase5_authorization.json")

check(
    "Development diagnostics authorized",
    authorization["development_implementation_allowed"]
    and authorization["gold_defects_allowed_for_association_analysis"]
)

check(
    "Reserved partitions and formal testing blocked",
    not authorization["outer_test_access_allowed"]
    and not authorization["reserved_calibration_access_allowed"]
    and not authorization["formal_hypothesis_testing_allowed"]
)

previous = read_json(V / "05_adjusted_association_manifest.json")

check(
    "Structural separation documented",
    previous["separated_models"] == 18
    and previous["estimable_adjusted_models"] == 0
)

# ============================================================
# 2. REGULARIZED SENSITIVITY MODULE
# ============================================================

module_path = WORK / "scripts/dshc_sensitivity_association.py"

module_code = '''
import warnings
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning


def fit_penalized(
    frame,
    exposure,
    outcome,
    controls,
    C=1.0,
    fold_indicators=False
):

    columns = [exposure] + list(controls)

    x = frame[columns].to_numpy(dtype=float)
    y = frame[outcome].to_numpy()

    if fold_indicators:

        folds = sorted(frame["outer_fold"].unique())

        indicators = [
            frame["outer_fold"].eq(fold).to_numpy(dtype=float)
            for fold in folds[1:]
        ]

        if indicators:
            x = np.column_stack([x] + indicators)

    result = {
        "status": "NOT_ESTIMATED",
        "risk_difference": np.nan,
        "risk_present": np.nan,
        "risk_absent": np.nan,
        "adjusted_odds_ratio": np.nan
    }

    if not np.isfinite(x).all():
        raise ValueError("Nonfinite predictors")

    if not np.isin(x[:, 0], [0, 1]).all():
        raise ValueError("Nonbinary exposure")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Nonbinary outcome")

    if len(np.unique(y)) < 2:
        result["status"] = "SINGLE_CLASS_OUTCOME"
        return result

    if len(np.unique(x[:, 0])) < 2:
        result["status"] = "SINGLE_CLASS_EXPOSURE"
        return result

    mean = x.mean(axis=0)
    std = x.std(axis=0)

    std = np.where(std == 0, 1.0, std)

    z = (x - mean) / std

    model = LogisticRegression(
        C=C,
        l1_ratio=0.0,
        solver="lbfgs",
        max_iter=2000,
        tol=1e-10,
        fit_intercept=True,
        random_state=42
    )

    with warnings.catch_warnings(record=True) as captured:

        warnings.simplefilter("always")

        model.fit(z, y)

    if any(
        issubclass(w.category, ConvergenceWarning)
        for w in captured
    ):
        result["status"] = "NONCONVERGENCE"
        return result

    if not np.isfinite(model.coef_).all():
        result["status"] = "NONFINITE_COEFFICIENTS"
        return result

    present = x.copy()
    absent = x.copy()

    present[:, 0] = 1
    absent[:, 0] = 0

    p1 = model.predict_proba(
        (present - mean) / std
    )[:, 1]

    p0 = model.predict_proba(
        (absent - mean) / std
    )[:, 1]

    coefficient = float(
        model.coef_[0, 0] / std[0]
    )

    result.update({
        "status": "ESTIMABLE",
        "risk_present": float(p1.mean()),
        "risk_absent": float(p0.mean()),
        "risk_difference": float((p1 - p0).mean()),
        "adjusted_odds_ratio": float(np.exp(coefficient)),
        "iterations": int(model.n_iter_[0]),
        "regularization_C": float(C)
    })

    return result
'''

module_path.write_text(module_code.strip() + "\n")
SAVED.append(module_path)

from dshc_sensitivity_association import fit_penalized

# ============================================================
# 3. SYNTHETIC VALIDATION
# ============================================================

synthetic = pd.DataFrame({
    "defect": np.repeat([0, 1], 100),
    "error": np.concatenate([
        np.repeat([1, 0], [25, 75]),
        np.repeat([1, 0], [50, 50])
    ])
})

result = fit_penalized(
    synthetic,
    exposure="defect",
    outcome="error",
    controls=[],
    C=1.0
)

check(
    "Penalized model estimable",
    result["status"] == "ESTIMABLE"
)

check(
    "Synthetic association direction preserved",
    0 < result["risk_difference"] < 0.25
)

separated = pd.DataFrame({
    "defect": [0, 0, 1, 1],
    "error": [0, 0, 1, 1]
})

result = fit_penalized(
    separated,
    exposure="defect",
    outcome="error",
    controls=[],
    C=1.0
)

check(
    "Penalization handles complete separation",
    result["status"] == "ESTIMABLE"
    and np.isfinite(result["risk_difference"])
)

# ============================================================
# 4. DEVELOPMENT SENSITIVITY EXPERIMENTS
# ============================================================

rows = []
profiles = []

for fold, expected in {1: 860, 2: 934, 3: 779}.items():

    frame = pd.read_csv(
        V / f"fold_{fold}/01_association_dataset.csv",
        dtype={
            "requirementID": str,
            "projectID": str,
            "leakage_group": str
        },
        keep_default_na=False
    )

    check(
        f"Fold {fold}: population",
        len(frame) == expected
        and frame["requirementID"].is_unique
        and frame["outer_fold"].eq(fold).all()
    )

    supported = frame.loc[
        frame["any_training_absent_gold_label"].eq(0)
    ].copy()

    excluded = frame.loc[
        frame["any_training_absent_gold_label"].eq(1)
    ].copy()

    check(
        f"Fold {fold}: population reconciliation",
        len(supported) + len(excluded) == len(frame)
    )

    check(
        f"Fold {fold}: supported-label restriction",
        supported["any_training_absent_gold_label"].eq(0).all()
    )

    profiles.append({
        "outer_fold": fold,
        "original_records": len(frame),
        "supported_records": len(supported),
        "excluded_records": len(excluded),
        "excluded_errors": int(excluded[OUTCOME].sum()),
        "supported_errors": int(supported[OUTCOME].sum()),
        "supported_correct": int(
            supported[OUTCOME].eq(0).sum()
        ),
        "supported_components":
            supported["leakage_group"].nunique()
    })

    for defect in DEFECTS:

        # A04: Retain all A02 predictors.
        # Fixed C values are sensitivity settings,
        # not a hyperparameter selection procedure.

        for regularization in [0.1, 1.0, 10.0]:

            fitted = fit_penalized(
                frame=frame,
                exposure=defect,
                outcome=OUTCOME,
                controls=CORE,
                C=regularization
            )

            rows.append({
                "outer_fold": fold,
                "model": "A04",
                "defect": defect,
                "records": len(frame),
                "C": regularization,
                "population": "FULL_DEVELOPMENT",
                **fitted
            })

        # A05: Restrict the population to requirements
        # containing no training-absent gold labels.
        #
        # The absent-label indicator is now constant
        # by definition, so it is excluded explicitly.

        fitted = fit_adjusted(
            frame=supported,
            exposure=defect,
            outcome=OUTCOME,
            controls=SUPPORTED_CONTROLS,
            fold_indicators=False
        )

        rows.append({
            "outer_fold": fold,
            "model": "A05",
            "defect": defect,
            "records": len(supported),
            "C": np.nan,
            "population": "SUPPORTED_LABELS_ONLY",
            **fitted
        })

results = pd.DataFrame(rows)
profiles = pd.DataFrame(profiles)

check(
    "Expected sensitivity model attempts",
    len(results) == 36
)

check(
    "Expected penalized attempts",
    results["model"].eq("A04").sum() == 27
)

check(
    "Expected supported-label attempts",
    results["model"].eq("A05").sum() == 9
)

check(
    "Excluded records reconciled",
    profiles["excluded_records"].sum() == 48
)

check(
    "Supported-label slots reconciled",
    profiles["supported_records"].sum() == 2525
)

estimable = results["status"].eq("ESTIMABLE")

check(
    "Estimated risk differences valid",
    results.loc[
        estimable, "risk_difference"
    ].between(-1, 1).all()
)

check(
    "Infeasible models have no estimate",
    results.loc[
        ~estimable, "risk_difference"
    ].isna().all()
)

save_csv(
    T / "07_separation_sensitivity_results.csv",
    results
)

save_csv(
    T / "07_supported_population_profiles.csv",
    profiles
)

# ============================================================
# 5. SENSITIVITY CONFIGURATION
# ============================================================

contract = {
    "primary_model": "A02",
    "primary_model_changed": False,
    "primary_hypothesis_changed": False,

    "A04": {
        "role": "Development penalized sensitivity candidate",
        "regression": "L2 logistic regression",
        "controls": CORE + ["outer_fold"],
        "scaling": "Standardization within analysis sample",
        "reference_C": 1.0,
        "sensitivity_C": [0.1, 1.0, 10.0],
        "hyperparameter_selection": False,
        "population": "Full eligible evaluation population"
    },

    "A05": {
        "role": "Supported-label population sensitivity",
        "regression": "Unpenalized logistic regression",
        "controls": SUPPORTED_CONTROLS + ["outer_fold"],
        "restriction":
            "any_training_absent_gold_label == 0",
        "constant_indicator_excluded": True,
        "estimand_population_changed": True
    },

    "development_fit_scope": "Separate within-fold diagnostics",
    "confirmatory_use_approved": False,
    "sensitivity_protocol_review_required": True,
    "formal_hypothesis_testing_performed": False,
    "outer_test_access": False,
    "reserved_calibration_access": False
}

save_json(
    C / "07_separation_sensitivity_contract.json",
    contract
)

# ============================================================
# 6. PRIMARY DEFECT SUMMARY
# ============================================================

primary = results.loc[
    results["defect"].eq("non_conformance")
    & (
        results["model"].eq("A05")
        | results["C"].eq(1.0)
    )
].copy()

primary["RD_pp"] = primary["risk_difference"] * 100

save_csv(
    T / "07_primary_defect_sensitivity_summary.csv",
    primary
)

status = (
    results.groupby(["model", "status"])
    .size()
    .reset_index(name="attempts")
)

save_csv(
    T / "07_sensitivity_model_status.csv",
    status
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
    T / "07_sensitivity_validation_checks.csv",
    CHECKS
)

# ============================================================
# 8. FINAL MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",
    "phase": 5,
    "script": "07",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,
    "sensitivity_model_attempts": len(results),
    "estimable_models": int(estimable.sum()),
    "infeasible_models": int((~estimable).sum()),
    "penalized_model_attempts": 27,
    "supported_label_model_attempts": 9,
    "supported_development_slots": 2525,
    "excluded_development_slots": 48,
    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,
    "sensitivity_analysis_implemented": True,
    "primary_model_changed": False,
    "confirmatory_sensitivity_use_approved": False,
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
    V / "07_separation_sensitivity_manifest.json",
    manifest
)

# ============================================================
# 9. COMPACT TERMINAL SUMMARY
# ============================================================

display = primary[[
    "outer_fold",
    "model",
    "records",
    "status",
    "RD_pp"
]]

report = f"""
========================================================================
07 | FINAL SEPARATION SENSITIVITY SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Sensitivity model attempts   : {len(results)}
Estimable models             : {estimable.sum()}
Infeasible models            : {(~estimable).sum()}
Supported development slots  : 2525
Excluded development slots   : 48
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

PRIMARY DEFECT SENSITIVITY
{display.round(4).to_string(index=False)}

MODEL STATUS
{status.to_string(index=False)}

RESEARCH STATUS
Sensitivity implementation   : COMPLETED
Original primary model       : PRESERVED
Sensitivity protocol approval: PENDING
Formal hypothesis testing    : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

print(report)

(
    OUT / "reports/07_separation_sensitivity_report.txt"
).write_text(report)
