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
