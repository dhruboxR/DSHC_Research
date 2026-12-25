from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import warnings

import numpy as np
import pandas as pd

from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
BASE = ROOT / "experiments/baselines"
WORK = ROOT / "experiments/defect_error_association"
OUT = WORK / "outputs"

V = OUT / "validated"
T = OUT / "tables"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

DEFECTS = [
    "non_conformance",
    "non_singularity",
    "ambiguity_cue_present"
]

OUTCOME = "child_exact_set_error"

CHECKS = []
SAVED = []
VERIFIED = {}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
print("04 | UNADJUSTED ASSOCIATION MODEL")
print("=" * 72)


# ============================================================
# 1. INHERITED ARTIFACT INTEGRITY
# ============================================================

for directory in [BASE / "outputs/validated", V]:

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

            assert sha256(ROOT / relative) == expected

            if relative in VERIFIED:
                assert VERIFIED[relative] == expected

            VERIFIED[relative] = expected

release_path = FREEZE / "DSHC_v1_release_manifest.json"
release = read_json(release_path)
release_hash = sha256(release_path)

initial = read_json(V / "00_phase5_workspace_manifest.json")

check(
    "Original frozen release unchanged",
    release_hash == initial["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check("Frozen artifact count", len(release["artifacts"]) == 422)

authorization = read_json(
    WORK / "configs/00_phase5_authorization.json"
)

check(
    "Development association authorized",
    authorization["development_implementation_allowed"]
    and authorization["gold_defects_allowed_for_association_analysis"]
)

check(
    "Formal testing and reserved partitions blocked",
    not authorization["formal_hypothesis_testing_allowed"]
    and not authorization["outer_test_access_allowed"]
    and not authorization["reserved_calibration_access_allowed"]
)

contract = read_json(
    WORK / "configs/03_adjustment_covariate_contract.json"
)

check(
    "A01 unadjusted specification preserved",
    contract["models"]["A01"] == []
    and contract["primary_outcome"] == OUTCOME
)


# ============================================================
# 2. REUSABLE UNADJUSTED ASSOCIATION MODULE
# ============================================================

module_path = (
    WORK / "scripts/dshc_unadjusted_association.py"
)

module_code = '''
import warnings
import numpy as np

from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning


def fit_unadjusted(exposure, outcome):

    x = np.asarray(exposure)
    y = np.asarray(outcome)

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("Expected one-dimensional arrays")

    if len(x) != len(y) or len(x) == 0:
        raise ValueError("Invalid input dimensions")

    if not np.isin(x, [0, 1]).all():
        raise ValueError("Nonbinary exposure")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Nonbinary outcome")

    a = int(((x == 1) & (y == 1)).sum())
    b = int(((x == 1) & (y == 0)).sum())
    c = int(((x == 0) & (y == 1)).sum())
    d = int(((x == 0) & (y == 0)).sum())

    if min(a, b, c, d) == 0:

        return {
            "status": "INFEASIBLE_ZERO_CELL",
            "risk_difference": np.nan
        }

    # Unpenalized maximum-likelihood logistic regression.

    model = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        fit_intercept=True,
        max_iter=2000,
        tol=1e-10
    )

    with warnings.catch_warnings(record=True) as captured:

        warnings.simplefilter("always", ConvergenceWarning)

        model.fit(x.reshape(-1, 1), y)

    if any(
        issubclass(w.category, ConvergenceWarning)
        for w in captured
    ):

        return {
            "status": "INFEASIBLE_NONCONVERGENCE",
            "risk_difference": np.nan
        }

    intercept = float(model.intercept_[0])
    coefficient = float(model.coef_[0, 0])

    if not np.isfinite([intercept, coefficient]).all():
        raise ValueError("Nonfinite coefficients")

    risk_absent = float(expit(intercept))
    risk_present = float(expit(intercept + coefficient))

    return {
        "status": "ESTIMABLE",
        "intercept": intercept,
        "coefficient": coefficient,
        "odds_ratio": float(np.exp(coefficient)),
        "risk_absent": risk_absent,
        "risk_present": risk_present,
        "risk_difference": risk_present - risk_absent,
        "risk_ratio": risk_present / risk_absent,
        "iterations": int(model.n_iter_[0]),
        "observed_risk_absent": c / (c + d),
        "observed_risk_present": a / (a + b),
        "observed_odds_ratio": (a * d) / (b * c)
    }
'''

module_path.write_text(module_code.strip() + "\n")
SAVED.append(module_path)

from dshc_unadjusted_association import fit_unadjusted


# ============================================================
# 3. SYNTHETIC VALIDATION
# ============================================================

# Exposure absent: 25% error.
# Exposure present: 50% error.

x = np.repeat([0, 1], 100)

y = np.concatenate([
    np.repeat([1, 0], [25, 75]),
    np.repeat([1, 0], [50, 50])
])

result = fit_unadjusted(x, y)

check(
    "Synthetic model estimable",
    result["status"] == "ESTIMABLE"
)

check(
    "Synthetic risk difference reproduced",
    np.isclose(
        result["risk_difference"], 0.25, atol=1e-6
    )
)

check(
    "Synthetic odds ratio reproduced",
    np.isclose(
        result["odds_ratio"], 3.0, atol=1e-5
    )
)

result = fit_unadjusted(x, x)

check(
    "Complete separation identified",
    result["status"] == "INFEASIBLE_ZERO_CELL"
)

result = fit_unadjusted(x, np.zeros_like(x))

check(
    "Single-class outcome identified",
    result["status"] == "INFEASIBLE_ZERO_CELL"
)

result = fit_unadjusted(x, 1 - y)

check(
    "Reversed outcome risk difference",
    np.isclose(
        result["risk_difference"], -0.25, atol=1e-6
    )
)

# ============================================================
# 4. DEVELOPMENT A01 MODEL FITTING
# ============================================================

historical = pd.read_csv(
    T / "02_primary_outcome_associations.csv"
)

rows = []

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

    for defect in DEFECTS:

        fitted = fit_unadjusted(
            frame[defect],
            frame[OUTCOME]
        )

        prefix = f"Fold {fold}/{defect}"

        check(
            f"{prefix}: estimable",
            fitted["status"] == "ESTIMABLE"
        )

        observed = historical.loc[
            historical["outer_fold"].eq(fold)
            & historical["defect"].eq(defect)
        ]

        check(
            f"{prefix}: unique historical comparison",
            len(observed) == 1
        )

        observed = observed.iloc[0]

        for column in [
            "risk_difference",
            "risk_ratio",
            "odds_ratio"
        ]:

            check(
                f"{prefix}: {column} reproduced",
                np.isclose(
                    fitted[column],
                    observed[column],
                    rtol=1e-5,
                    atol=1e-6
                )
            )

        rows.append({
            "outer_fold": fold,
            "model": "A01",
            "defect": defect,
            "outcome": OUTCOME,
            "records": len(frame),
            **fitted
        })

results = pd.DataFrame(rows)

check("Nine A01 models fitted", len(results) == 9)

save_csv(
    T / "04_A01_unadjusted_associations.csv",
    results
)

# ============================================================
# 5. DESCRIPTIVE CROSS-FOLD SUMMARY
# ============================================================

summary = (
    results.groupby("defect", sort=False)
    .agg(
        folds=("outer_fold", "nunique"),
        mean_risk_difference=("risk_difference", "mean"),
        minimum_risk_difference=("risk_difference", "min"),
        maximum_risk_difference=("risk_difference", "max")
    )
    .reset_index()
)

save_csv(
    T / "04_A01_cross_fold_descriptive_summary.csv",
    summary
)

save_json(
    WORK / "configs/04_unadjusted_model_contract.json",
    {
        "model": "A01",
        "outcome": OUTCOME,
        "exposures": DEFECTS,
        "regression": "Binary logistic regression",
        "penalty": None,
        "solver": "lbfgs",
        "max_iter": 2000,
        "tolerance": 1e-10,
        "fit_intercept": True,
        "covariates": [],
        "development_fit_scope": "Within outer fold",
        "primary_adjusted_estimand": "Marginal risk difference",
        "zero_cell_policy": "Mark infeasible",
        "continuity_correction": False,
        "inference_performed": False,
        "association_is_causal": False,
        "outer_test_access": False,
        "reserved_calibration_access": False
    }
)

# ============================================================
# 6. ARTIFACT PRESERVATION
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
    T / "04_unadjusted_model_validation_checks.csv",
    CHECKS
)

# ============================================================
# 7. FINAL MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",
    "phase": 5,
    "script": "04",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,
    "development_oof_slots": 2573,
    "unadjusted_models_fitted": 9,
    "estimable_models": int(
        results["status"].eq("ESTIMABLE").sum()
    ),
    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,
    "unadjusted_model_implemented": True,
    "descriptive_associations_reproduced": True,
    "association_models_fitted": True,
    "adjusted_models_fitted": False,
    "statistical_inference_performed": False,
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
    V / "04_unadjusted_association_manifest.json",
    manifest
)

# ============================================================
# 8. COMPACT FINAL OUTPUT
# ============================================================

display = results[[
    "outer_fold",
    "defect",
    "risk_difference",
    "risk_ratio",
    "odds_ratio"
]].copy()

display["risk_difference"] *= 100

display = display.rename(columns={
    "risk_difference": "RD_pp",
    "risk_ratio": "RR",
    "odds_ratio": "OR"
})

report = f"""
========================================================================
04 | FINAL UNADJUSTED ASSOCIATION SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Development OOF slots        : 2573
A01 models fitted            : 9
Estimable models             : {manifest["estimable_models"]}
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

UNADJUSTED DEVELOPMENT ASSOCIATIONS
{display.round(4).to_string(index=False)}

RESEARCH STATUS
A01 implementation           : COMPLETED
Descriptive reconciliation   : PASS
Adjusted models              : PENDING
Statistical inference        : NOT STARTED
Formal hypothesis testing    : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

print(report)

(
    OUT / "reports/04_unadjusted_association_report.txt"
).write_text(report)
