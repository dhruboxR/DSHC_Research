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
