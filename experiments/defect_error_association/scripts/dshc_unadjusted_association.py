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
