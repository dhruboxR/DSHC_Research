from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import warnings

import numpy as np
import pandas as pd

from scipy.optimize import linprog
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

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

EXTRA = [
    "contains_mandatory_modal",
    "contains_weak_modal",
    "contains_and"
]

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

    path.write_text(json.dumps(
        data, indent=2, allow_nan=False
    ))

    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 5 | DEFECT-ERROR ASSOCIATION")
print("05 | ADJUSTED ASSOCIATION MODEL")
print("=" * 72)

# ============================================================
# 1. ARTIFACT INTEGRITY
# ============================================================

for directory in [BASE / "outputs/validated", V]:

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
    "Development implementation authorized",
    authorization["development_implementation_allowed"]
    and authorization["gold_defects_allowed_for_association_analysis"]
)

check(
    "Reserved partitions and hypothesis testing blocked",
    not authorization["outer_test_access_allowed"]
    and not authorization["reserved_calibration_access_allowed"]
    and not authorization["formal_hypothesis_testing_allowed"]
)

contract = read_json(C / "03_adjustment_covariate_contract.json")

check(
    "A02 specification preserved",
    contract["models"]["A02"] == CORE + ["outer_fold"]
)

check(
    "A03 specification preserved",
    contract["models"]["A03"] == CORE + EXTRA + ["outer_fold"]
)

# ============================================================
# 2. REUSABLE ADJUSTED REGRESSION MODULE
# ============================================================

module_path = WORK / "scripts/dshc_adjusted_association.py"

module_code = '''
import warnings

import numpy as np
import pandas as pd

from scipy.optimize import linprog
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning


def detect_separation(design, outcome, tolerance=1e-8):

    x = np.asarray(design, dtype=float)
    y = np.asarray(outcome, dtype=int)

    # Signed design matrix.
    # A separating direction produces nonnegative margins.

    signed = (2 * y - 1)[:, None] * x

    dimensions = x.shape[1]

    # Complete separation:
    # Test whether every signed margin can be >= 1.

    complete = linprog(
        c=np.zeros(dimensions),
        A_ub=-signed,
        b_ub=-np.ones(len(y)),
        bounds=[(None, None)] * dimensions,
        method="highs"
    )

    if complete.success:
        return "COMPLETE_SEPARATION"

    if complete.status != 2:
        return "SEPARATION_CHECK_FAILED"

    # Quasi-complete separation:
    # Nonnegative margins with at least one positive margin.

    quasi = linprog(
        c=-signed.sum(axis=0),
        A_ub=-signed,
        b_ub=np.zeros(len(y)),
        bounds=[(-1, 1)] * dimensions,
        method="highs"
    )

    if not quasi.success:
        return "SEPARATION_CHECK_FAILED"

    if -quasi.fun > tolerance:
        return "QUASI_COMPLETE_SEPARATION"

    return "NO_SEPARATION"


def build_design(frame, exposure, controls, fold_indicators=False):

    columns = [exposure] + list(controls)

    design = frame[columns].astype(float).copy()

    if fold_indicators:

        folds = sorted(frame["outer_fold"].unique())

        for fold in folds[1:]:

            design[f"outer_fold_{fold}"] = (
                frame["outer_fold"].eq(fold).astype(float)
            )

    return design


def fit_adjusted(
    frame,
    exposure,
    outcome,
    controls,
    fold_indicators=False
):

    design = build_design(
        frame,
        exposure,
        controls,
        fold_indicators
    )

    x = design.to_numpy(dtype=float)
    y = frame[outcome].to_numpy()

    result = {
        "status": "NOT_ESTIMATED",
        "risk_difference": np.nan,
        "risk_present": np.nan,
        "risk_absent": np.nan,
        "adjusted_odds_ratio": np.nan,
        "coefficient": np.nan
    }

    if not np.isfinite(x).all():
        raise ValueError("Nonfinite design matrix")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Nonbinary outcome")

    if not np.isin(x[:, 0], [0, 1]).all():
        raise ValueError("Nonbinary exposure")

    if len(np.unique(y)) != 2:

        result["status"] = "SINGLE_CLASS_OUTCOME"
        return result

    # Numerical conditioning only.
    # Scaling does not change the unpenalized model estimand.

    mean = x.mean(axis=0)
    std = x.std(axis=0)

    if np.any(std == 0):

        result["status"] = "CONSTANT_PREDICTOR"
        return result

    z = (x - mean) / std

    augmented = np.column_stack([
        np.ones(len(z)),
        z
    ])

    rank = np.linalg.matrix_rank(augmented)

    result["design_columns"] = augmented.shape[1]
    result["matrix_rank"] = int(rank)

    if rank < augmented.shape[1]:

        result["status"] = "RANK_DEFICIENT"
        return result

    separation = detect_separation(augmented, y)

    result["separation"] = separation

    if separation != "NO_SEPARATION":

        result["status"] = separation
        return result

    # Unpenalized maximum-likelihood logistic regression.

    model = LogisticRegression(
        C=np.inf,
        solver="lbfgs",
        max_iter=2000,
        tol=1e-10,
        fit_intercept=True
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

    # Evaluate both exposure settings over the same
    # empirical covariate distribution.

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

    coefficient = float(model.coef_[0, 0] / std[0])

    if not np.isfinite(coefficient):
        result["status"] = "NONFINITE_COEFFICIENT"
        return result

    with np.errstate(over="ignore"):
        odds_ratio = float(np.exp(coefficient))

    result.update({
        "status": "ESTIMABLE",
        "risk_present": float(p1.mean()),
        "risk_absent": float(p0.mean()),
        "risk_difference": float((p1 - p0).mean()),
        "adjusted_odds_ratio": odds_ratio,
        "coefficient": coefficient,
        "iterations": int(model.n_iter_[0])
    })

    return result
'''

module_path.write_text(module_code.strip() + "\n")
SAVED.append(module_path)

from dshc_adjusted_association import (
    detect_separation,
    fit_adjusted,
    build_design
)

# ============================================================
# 3. SYNTHETIC SEPARATION VALIDATION
# ============================================================

x = np.column_stack([
    np.ones(4),
    [0, 0, 1, 1]
])

check(
    "Complete separation detected",
    detect_separation(x, [0, 0, 1, 1])
    == "COMPLETE_SEPARATION"
)

check(
    "Quasi-complete separation detected",
    detect_separation(x, [0, 1, 1, 1])
    == "QUASI_COMPLETE_SEPARATION"
)

check(
    "Nonseparated design identified",
    detect_separation(x, [0, 1, 0, 1])
    == "NO_SEPARATION"
)

synthetic = pd.DataFrame({
    "defect": np.repeat([0, 1], 100),
    "error": np.concatenate([
        np.repeat([1, 0], [25, 75]),
        np.repeat([1, 0], [50, 50])
    ])
})

result = fit_adjusted(
    synthetic,
    exposure="defect",
    outcome="error",
    controls=[]
)

check(
    "Synthetic model estimable",
    result["status"] == "ESTIMABLE"
)

check(
    "Synthetic marginal risk difference reproduced",
    np.isclose(
        result["risk_difference"],
        0.25,
        atol=1e-6
    )
)

# ============================================================
# 4. LOAD DEVELOPMENT DATASETS
# ============================================================

datasets = {}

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

    datasets[fold] = frame

# ============================================================
# 5. STRUCTURAL SEPARATION DIAGNOSTICS
# ============================================================

structural_rows = []

for fold, frame in datasets.items():

    absent = frame.loc[
        frame["any_training_absent_gold_label"].eq(1)
    ]

    structural_rows.append({
        "outer_fold": fold,
        "training_absent_gold_records": len(absent),
        "errors": int(absent[OUTCOME].sum()),
        "correct": int(absent[OUTCOME].eq(0).sum()),
        "components": absent["leakage_group"].nunique(),
        "all_training_absent_records_erroneous":
            bool(len(absent) > 0 and absent[OUTCOME].eq(1).all())
    })

structural = pd.DataFrame(structural_rows)

check(
    "Training-absent gold count reconciled",
    structural["training_absent_gold_records"].sum() == 48
)

save_csv(
    T / "05_structural_separation_diagnostics.csv",
    structural
)

# ============================================================
# 6. ADJUSTED DEVELOPMENT MODEL DIAGNOSTICS
# ============================================================

rows = []

for fold, frame in datasets.items():

    for defect in DEFECTS:

        for model_id, controls in [
            ("A02", CORE),
            ("A03", CORE + EXTRA)
        ]:

            result = fit_adjusted(
                frame=frame,
                exposure=defect,
                outcome=OUTCOME,
                controls=controls,
                fold_indicators=False
            )

            rows.append({
                "outer_fold": fold,
                "model": model_id,
                "defect": defect,
                "records": len(frame),
                "scope": "WITHIN_FOLD_DEVELOPMENT_DIAGNOSTIC",
                **result
            })

results = pd.DataFrame(rows)

check(
    "18 adjusted model attempts recorded",
    len(results) == 18
)

estimable = results["status"].eq("ESTIMABLE")

check(
    "Estimable risk differences valid",
    results.loc[
        estimable,
        "risk_difference"
    ].between(-1, 1).all()
)

check(
    "Infeasible models have no reported risk difference",
    results.loc[
        ~estimable,
        "risk_difference"
    ].isna().all()
)

save_csv(
    T / "05_adjusted_association_diagnostics.csv",
    results
)

# ============================================================
# 7. REGISTER SEPARATION POLICY
# ============================================================

policy = {
    "primary_model": "A02",
    "sensitivity_model": "A03",
    "primary_outcome": OUTCOME,
    "primary_exposure": "non_conformance",
    "models": {
        "A02": CORE + ["outer_fold"],
        "A03": CORE + EXTRA + ["outer_fold"]
    },
    "regression": "Unpenalized binary logistic regression",
    "separation_detection": "Linear programming",
    "complete_separation_policy": "Report infeasible",
    "quasi_complete_separation_policy": "Report infeasible",
    "rank_deficiency_policy": "Report infeasible",
    "nonconvergence_policy": "Report infeasible",
    "automatic_covariate_removal": False,
    "automatic_penalized_fallback": False,
    "marginal_risk_difference":
        "Mean predicted risk under exposure=1 minus exposure=0",
    "development_fit_scope":
        "Separate within-fold diagnostic models",
    "final_inference_fold_indicators_required": True,
    "development_slots_treated_as_independent_population": False,
    "formal_hypothesis_testing_performed": False,
    "association_is_causal": False,
    "outer_test_access": False,
    "reserved_calibration_access": False
}

save_json(
    C / "05_adjusted_regression_contract.json",
    policy
)

# ============================================================
# 8. ARTIFACT PRESERVATION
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
    T / "05_adjusted_association_validation_checks.csv",
    CHECKS
)

# ============================================================
# 9. FINAL MANIFEST
# ============================================================

separated = results["status"].isin([
    "COMPLETE_SEPARATION",
    "QUASI_COMPLETE_SEPARATION"
])

manifest = {
    "research_name": "DSHC",
    "phase": 5,
    "script": "05",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,
    "development_oof_slots": 2573,
    "adjusted_model_attempts": len(results),
    "estimable_adjusted_models": int(estimable.sum()),
    "separated_models": int(separated.sum()),
    "infeasible_models": int((~estimable).sum()),
    "training_absent_gold_records": 48,
    "adjusted_model_implementation_completed": True,
    "separation_detection_validated": True,
    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,
    "automatic_covariate_removal_performed": False,
    "penalized_fallback_performed": False,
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
    V / "05_adjusted_association_manifest.json",
    manifest
)

# ============================================================
# 10. COMPACT TERMINAL SUMMARY
# ============================================================

status = (
    results.groupby(["model", "status"])
    .size()
    .reset_index(name="models")
)

report = f"""
========================================================================
05 | FINAL ADJUSTED ASSOCIATION SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Development OOF slots        : 2573
Adjusted model attempts      : {len(results)}
Estimable adjusted models    : {estimable.sum()}
Separated models             : {separated.sum()}
Infeasible models            : {(~estimable).sum()}
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

STRUCTURAL SEPARATION
{structural.to_string(index=False)}

MODEL STATUS
{status.to_string(index=False)}

RESEARCH STATUS
Adjusted model implementation : COMPLETED
Separation detection          : VALIDATED
Covariates removed            : NO
Penalized fallback            : NO
Statistical inference         : NOT STARTED
Formal hypothesis testing     : BLOCKED
Reserved calibration access   : BLOCKED
Outer test access             : BLOCKED
Frozen artifacts modified     : NO
"""

print(report)

(
    OUT / "reports/05_adjusted_association_report.txt"
).write_text(report)
