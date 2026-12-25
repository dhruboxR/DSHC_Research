from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sys
import time
import signal
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss
)

from threadpoolctl import threadpool_limits

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.dont_write_bytecode = True


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

WORK = ROOT / "experiments/robustness"
ERROR = ROOT / "experiments/error_prediction"

OUT = WORK / "outputs"

V = OUT / "validated"
T = OUT / "tables"
P = OUT / "predictions"
M = OUT / "metrics"
F = OUT / "figures"
R = OUT / "reports"

C = WORK / "configs"

MODELS = WORK / "models/error_estimators"

FREEZE = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

CHECKS, VERIFIED, SAVED = [], {}, []

CONFIGURATIONS = [
    "B02", "R-B01", "R-B02", "R-B03"
]

ESTIMATORS = ["E03", "E04"]

METADATA = [
    "requirementID",
    "projectID",
    "leakage_group",
    "outer_fold",
    "crossfit_fold"
]

FIT_COUNT = 0
MAX_FITS = 24
MAX_RUNTIME = 600

START = time.monotonic()

MANIFEST = (
    V / "07A_robustness_error_estimator_manifest.json"
)


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL"
    })

    if not passed:
        raise RuntimeError(name)


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1048576),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def verified_file(path):

    relative = str(
        path.relative_to(ROOT)
    )

    check(
        f"Verified source: {relative}",

        relative in VERIFIED

        and sha256(path) == VERIFIED[relative]
    )

    return path


def read_csv(path):

    return pd.read_csv(
        verified_file(path),

        dtype={
            "requirementID": str,
            "projectID": str,
            "leakage_group": str
        }
    )


def save_csv(path, value):

    pd.DataFrame(value).to_csv(
        path,
        index=False
    )

    SAVED.append(path)


def save_json(path, value):

    path.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False
        )
    )

    SAVED.append(path)


def save_figure(name):

    path = F / name

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    SAVED.append(path)


def runtime_guard():

    if time.monotonic() - START >= MAX_RUNTIME:
        raise TimeoutError("Approved runtime exceeded")


def timeout_handler(signum, frame):

    raise TimeoutError(
        "Robustness error estimator timeout"
    )


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 8 | ABLATION AND ROBUSTNESS EVALUATION")
print("07A | ROBUSTNESS ERROR ESTIMATOR TRAINING")
print("=" * 72)

check(
    "Training not previously completed",
    not MANIFEST.exists()
)

signal.signal(
    signal.SIGALRM,
    timeout_handler
)

signal.setitimer(
    signal.ITIMER_REAL,
    MAX_RUNTIME
)


# ============================================================
# 1. INHERITED ARTIFACT INTEGRITY
# ============================================================

directories = [
    ROOT / "experiments/baselines/outputs/validated",

    ROOT / (
        "experiments/defect_error_association/"
        "outputs/validated"
    ),

    ERROR / "outputs/validated",

    ROOT / (
        "experiments/selective_classification/"
        "outputs/validated"
    ),

    V
]

for directory in directories:

    for path in sorted(
        directory.glob("*manifest.json")
    ):

        manifest = read_json(path)

        if "exported_artifacts" not in manifest:
            continue

        check(
            f"Inherited validation: {path.name}",

            manifest.get(
                "all_validation_checks_passed",

                manifest.get(
                    "validation_passed",
                    False
                )
            ) is True
        )

        exported = manifest["exported_artifacts"]

        entries = (
            exported.items()

            if isinstance(exported, dict)

            else [
                (
                    item["path"],
                    item["sha256"]
                )
                for item in exported
            ]
        )

        for relative, expected in entries:

            artifact = (ROOT / relative).resolve()

            check(
                f"Artifact integrity: {relative}",

                artifact.is_relative_to(
                    ROOT.resolve()
                )

                and artifact.is_file()

                and sha256(artifact) == expected
            )

            if relative in VERIFIED:

                check(
                    "Consistent inherited checksum",

                    VERIFIED[relative] == expected
                )

            VERIFIED[relative] = expected


approval = read_json(
    verified_file(
        C / "07_robustness_error_estimator_authorization.json"
    )
)

protocol = read_json(
    V / "07_error_estimator_protocol_manifest.json"
)

check(
    "Explicit error estimator training authorization",

    approval["researcher_explicit_approval"]

    and approval[
        "error_estimator_training_authorized"
    ]

    and protocol[
        "error_estimator_training_authorized"
    ]
)

check(
    "Approved computational limits",

    approval["maximum_model_fits"] == MAX_FITS

    and approval[
        "proposed_runtime_ceiling_seconds"
    ] == MAX_RUNTIME

    and approval["cpu_threads"] == 1
)

check(
    "Development-only fitting scope",

    approval["training_scope"]

    == "CURRENT_OUTER_DEVELOPMENT_OOF_ONLY"
)

for permission in [
    "hyperparameter_tuning_allowed",
    "independent_meta_evaluation_authorized",
    "action_risk_training_authorized",
    "empirical_policy_selection_authorized",
    "reserved_calibration_access_authorized",
    "outer_test_access_authorized",
    "formal_hypothesis_testing_authorized"
]:

    check(
        f"Unauthorized scope blocked: {permission}",

        approval[permission] is False
    )

release_path = (
    FREEZE / "DSHC_v1_release_manifest.json"
)

release_hash = sha256(release_path)

release = read_json(release_path)

check(
    "Frozen release preserved",

    release_hash

    == protocol[
        "frozen_release_manifest_sha256"
    ]
)

inventory = {
    artifact["path"]: artifact["sha256"]
    for artifact in release["artifacts"]
}

check(
    "Frozen inventory count",

    len(inventory) == 422
)

for relative, expected in inventory.items():

    path = (FREEZE / relative).resolve()

    check(
        f"Frozen integrity: {relative}",

        path.is_relative_to(
            FREEZE.resolve()
        )

        and path.is_file()

        and sha256(path) == expected
    )


# ============================================================
# 2. RECOVER ORIGINAL ESTIMATOR
# ============================================================

for relative, expected in (
    approval["source_fingerprints"].items()
):

    check(
        f"Original Phase 6 source preserved: {relative}",

        sha256(ROOT / relative) == expected
    )

utility_path = verified_file(
    ERROR / "scripts/dshc_error_estimator.py"
)

sys.path.insert(
    0,
    str(utility_path.parent)
)

import dshc_error_estimator

from dshc_error_estimator import ErrorEstimator

check(
    "Original estimator utility imported",

    Path(
        dshc_error_estimator.__file__
    ).resolve()

    == utility_path.resolve()
)


# ============================================================
# 3. PREPARE APPROVED TRAINING JOBS
# ============================================================

plan = read_csv(
    T / "07_robustness_error_estimator_training_plan.csv"
)

supervision = read_csv(
    M / "06_robustness_error_supervision.csv"
)

check(
    "Approved model fit population",

    len(plan) == 24

    and plan[
        "scheduled_model_fits"
    ].sum() == 24

    and not plan.duplicated(
        [
            "configuration",
            "outer_fold",
            "estimator"
        ]
    ).any()
)

check(
    "Complete robustness error supervision",
    len(supervision) == 10292
)

check(
    "Binary supervision",

    np.isin(
        supervision[
            "child_exact_set_error"
        ],
        [0, 1]
    ).all()
)

check(
    "Supervision cannot become an operational feature",

    supervision[
        "supervision_only"
    ].all()

    and not supervision[
        "operational_feature_eligible"
    ].any()
)

keys = [
    "outer_fold",
    "crossfit_fold",
    "requirementID"
]

check(
    "Unique supervision identifiers",

    not supervision.duplicated(
        keys + ["configuration"]
    ).any()
)

jobs = {}

for row in plan.itertuples(index=False):

    configuration = row.configuration
    outer = int(row.outer_fold)
    estimator_id = row.estimator

    path = ROOT / row.feature_source

    check(
        "Approved feature fingerprint",

        sha256(path) == row.feature_sha256
    )

    frame = read_csv(path)

    columns = [
        column

        for column in frame.columns

        if column not in METADATA
    ]

    check(
        "Registered feature dimensions",

        len(columns) == row.feature_dimensions
    )

    check(
        "No gold or outcome columns in features",

        "child_exact_set_error" not in columns

        and not any(
            column.startswith("gold_")

            for column in columns
        )
    )

    target = supervision.loc[
        supervision[
            "configuration"
        ].eq(configuration)

        & supervision[
            "outer_fold"
        ].eq(outer)
    ]

    aligned = frame[
        keys
    ].merge(
        target[
            keys + ["child_exact_set_error"]
        ],

        on=keys,

        how="left",

        validate="one_to_one"
    )

    check(
        "Training supervision aligned",

        len(aligned) == len(frame)

        and len(frame) == int(row.records)

        and not aligned[
            "child_exact_set_error"
        ].isna().any()
    )

    x = frame[columns].copy()

    y = aligned[
        "child_exact_set_error"
    ].to_numpy(dtype=int)

    check(
        "Approved outcome counts preserved",

        int(y.sum()) == row.error_records

        and int((y == 0).sum())
        == row.correct_records
    )

    check(
        "Finite approved training features",

        np.isfinite(
            x.to_numpy(dtype=float)
        ).all()
    )

    jobs[
        (
            configuration,
            outer,
            estimator_id
        )
    ] = {
        "metadata": frame[
            METADATA
        ].copy(),

        "features": x,

        "outcome": y,

        "feature_columns": columns
    }

check(
    "All 24 model training jobs ready",
    len(jobs) == MAX_FITS
)

for configuration in CONFIGURATIONS:

    for outer in [1, 2, 3]:

        e03 = jobs[
            (
                configuration, outer, "E03"
            )
        ]

        e04 = jobs[
            (
                configuration, outer, "E04"
            )
        ]

        check(
            "Matched estimator supervision",

            np.array_equal(
                e03["outcome"],

                e04["outcome"]
            )
        )

        check(
            "Matched estimator metadata",

            e03["metadata"].equals(
                e04["metadata"]
            )
        )

        check(
            "Matched conventional feature values",

            e03["features"].equals(
                e04["features"][
                    e03["feature_columns"]
                ]
            )
        )

print("PREFLIGHT PASSED")
print("Approved estimator fits:", MAX_FITS)


# ============================================================
# 4. TRAIN MATCHED ERROR ESTIMATORS
# ============================================================

models = {}
scores = {}

training_rows = []
coefficient_rows = []
score_frames = []
reference_rows = []

with threadpool_limits(limits=1):

    for configuration in CONFIGURATIONS:

        for outer in [1, 2, 3]:

            for estimator_id in ESTIMATORS:

                runtime_guard()

                identity = (
                    configuration,
                    outer,
                    estimator_id
                )

                job = jobs[identity]

                x = job["features"]
                y = job["outcome"]

                estimator = ErrorEstimator(
                    estimator_id=estimator_id,

                    feature_columns=job[
                        "feature_columns"
                    ],

                    outer_fold=outer
                )

                check(
                    "Model fit budget available",
                    FIT_COUNT < MAX_FITS
                )

                FIT_COUNT += 1

                start = time.monotonic()

                estimator.fit(
                    features=x,

                    outcome=y,

                    role="development_oof",

                    outer_fold=outer
                )

                fit_seconds = (
                    time.monotonic() - start
                )

                check(
                    "Error estimator successfully fitted",

                    estimator.fitted

                    and estimator.fit_status == "FITTED"
                )

                params = estimator.model.get_params()

                check(
                    "Original logistic configuration preserved",

                    params["C"] == 1.0

                    and params["solver"] == "lbfgs"

                    and params["l1_ratio"] == 0.0

                    and params["max_iter"] == 2000

                    and params["class_weight"] is None

                    and params["random_state"] == 42
                )

                check(
                    "Binary error class order",

                    list(
                        estimator.model.classes_
                    ) == [0, 1]
                )

                constant = (
                    np.ptp(
                        x.to_numpy(dtype=float),

                        axis=0
                    ) == 0
                )

                check(
                    "Constant feature coefficient handling",

                    np.allclose(
                        estimator.model.coef_[0, constant],

                        0,

                        atol=1e-10
                    )
                )

                probability = estimator.predict_proba(
                    x,

                    role="development_fit_diagnostic",

                    outer_fold=outer
                )

                check(
                    "Valid training diagnostic probability",

                    probability.shape == (len(y),)

                    and np.isfinite(
                        probability
                    ).all()

                    and (
                        (probability >= 0)

                        & (probability <= 1)
                    ).all()
                )


                # --------------------------------------------
                # 5. REPRODUCE ORIGINAL PHASE 6 B02 MODELS
                # --------------------------------------------

                if configuration == "B02":

                    original_path = verified_file(
                        ERROR

                        / "models"

                        / estimator_id

                        / (
                            f"04_{estimator_id}"
                            f"_outer_{outer:02d}.joblib"
                        )
                    )

                    original = joblib.load(
                        original_path
                    )

                    check(
                        "Original model identity verified",

                        original.estimator_id
                        == estimator_id

                        and original.outer_fold == outer

                        and original.feature_columns
                        == job["feature_columns"]
                    )

                    original_probability = (
                        original.predict_proba(
                            x,

                            role=(
                                "development_fit_diagnostic"
                            ),

                            outer_fold=outer
                        )
                    )

                    difference = float(
                        np.abs(
                            probability

                            - original_probability
                        ).max()
                    )

                    print(
                        f"B02/{outer}/{estimator_id}"
                        f" reproduction difference:"
                        f" {difference:.3e}"
                    )

                    check(
                        "Original B02 fitted scores reproduced",

                        difference <= 1e-8
                    )

                    reference_rows.append({
                        "outer_fold": outer,

                        "estimator": estimator_id,

                        "records": len(y),

                        "maximum_probability_difference":
                            difference,

                        "reproduced": True
                    })


                # --------------------------------------------
                # 6. TRAINING DIAGNOSTICS
                # --------------------------------------------

                estimator.robustness_configuration = (
                    configuration
                )

                models[identity] = estimator

                scores[identity] = probability

                training_rows.append({
                    "configuration": configuration,

                    "outer_fold": outer,

                    "estimator": estimator_id,

                    **estimator.profile,

                    "fit_seconds": fit_seconds,

                    "intercept": float(
                        estimator.model.intercept_[0]
                    ),

                    "fit_diagnostic_average_precision":
                        float(
                            average_precision_score(
                                y,
                                probability
                            )
                        ),

                    "fit_diagnostic_auroc":
                        float(
                            roc_auc_score(
                                y,
                                probability
                            )
                        ),

                    "fit_diagnostic_brier":
                        float(
                            brier_score_loss(
                                y,
                                probability
                            )
                        ),

                    "independent_evaluation": False
                })

                frame = job[
                    "metadata"
                ].copy()

                frame["configuration"] = (
                    configuration
                )

                frame["estimator"] = estimator_id

                frame[
                    "predicted_error_probability"
                ] = probability

                frame["score_role"] = (
                    "IN_SAMPLE_TRAINING_DIAGNOSTIC_ONLY"
                )

                frame[
                    "independent_evaluation"
                ] = False

                frame[
                    "operational_policy_eligible"
                ] = False

                score_frames.append(frame)

                for j, feature in enumerate(
                    job["feature_columns"]
                ):

                    coefficient_rows.append({
                        "configuration": configuration,

                        "outer_fold": outer,

                        "estimator": estimator_id,

                        "feature": feature,

                        "standardized_coefficient": float(
                            estimator.model.coef_[0, j]
                        ),

                        "scaler_mean": float(
                            estimator.scaler.mean_[j]
                        ),

                        "scaler_scale": float(
                            estimator.scaler.scale_[j]
                        ),

                        "constant_feature":
                            bool(constant[j])
                    })

                # Test reserved-role rejection using only
                # the already loaded development features.

                denied = False

                try:

                    estimator.predict_proba(
                        x,

                        role="outer_test",

                        outer_fold=outer
                    )

                except PermissionError:

                    denied = True

                check(
                    "Reserved prediction role rejected",
                    denied
                )


# ============================================================
# 7. MATCHED E03/E04 DIAGNOSTICS
# ============================================================

matched_rows = []

for configuration in CONFIGURATIONS:

    for outer in [1, 2, 3]:

        key03 = (
            configuration, outer, "E03"
        )

        key04 = (
            configuration, outer, "E04"
        )

        model03 = models[key03]
        model04 = models[key04]

        p03 = scores[key03]
        p04 = scores[key04]

        check(
            "Shared feature scaler means identical",

            np.allclose(
                model03.scaler.mean_,

                model04.scaler.mean_[:-1],

                atol=1e-12,
                rtol=0
            )
        )

        check(
            "Shared feature scaler scales identical",

            np.allclose(
                model03.scaler.scale_,

                model04.scaler.scale_[:-1],

                atol=1e-12,
                rtol=0
            )
        )

        check(
            "Defect probability is the final additional feature",

            model04.feature_columns[-1]

            == "predicted_non_conformance_probability"
        )

        rank03 = pd.Series(p03).rank(
            method="average"
        )

        rank04 = pd.Series(p04).rank(
            method="average"
        )

        correlation = float(
            rank03.corr(rank04)
        )

        difference = np.abs(
            p03 - p04
        )

        matched_rows.append({
            "configuration": configuration,

            "outer_fold": outer,

            "records": len(p03),

            "defect_standardized_coefficient":

                float(
                    model04.model.coef_[0, -1]
                ),

            "mean_absolute_score_change":

                float(
                    difference.mean()
                ),

            "maximum_absolute_score_change":

                float(
                    difference.max()
                ),

            "spearman_correlation":
                correlation,

            "fraction_score_change_above_001":

                float(
                    (difference > 0.01).mean()
                ),

            "independent_evaluation": False
        })

matched = pd.DataFrame(
    matched_rows
)

training = pd.DataFrame(
    training_rows
)

coefficients = pd.DataFrame(
    coefficient_rows
)

reproduction = pd.DataFrame(
    reference_rows
)

diagnostic_scores = pd.concat(
    score_frames,

    ignore_index=True
)

check(
    "Exact authorized fit count",

    FIT_COUNT == MAX_FITS

    and len(models) == 24
)

check(
    "Six original B02 estimators reproduced",

    len(reproduction) == 6

    and reproduction["reproduced"].all()
)

check(
    "Complete diagnostic score population",

    len(diagnostic_scores) == 20584
)

check(
    "Twelve matched estimator comparisons",
    len(matched) == 12
)

check(
    "Complete coefficient profiles",

    len(coefficients)
    == 4 * 3 * (155 + 156)
)

check(
    "No duplicate diagnostic score slots",

    not diagnostic_scores.duplicated(
        [
            "configuration",

            "estimator",

            "outer_fold",

            "requirementID"
        ]
    ).any()
)


# ============================================================
# 8. SERIALIZE ROBUSTNESS MODELS
# ============================================================

model_rows = []

with threadpool_limits(limits=1):

    for identity, estimator in models.items():

        configuration, outer, estimator_id = (
            identity
        )

        directory = (
            MODELS

            / configuration

            / estimator_id
        )

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        path = directory / (
            f"07A_{estimator_id}"
            f"_outer_{outer:02d}.joblib"
        )

        joblib.dump(
            estimator,

            path
        )

        SAVED.append(path)

        restored = joblib.load(path)

        reproduced = restored.predict_proba(
            jobs[identity]["features"],

            role="development_fit_diagnostic",

            outer_fold=outer
        )

        check(
            "Serialized robustness model reproduced",

            np.array_equal(
                reproduced,

                scores[identity]
            )
        )

        check(
            "Serialized robustness model identity preserved",

            restored.robustness_configuration

            == configuration

            and restored.estimator_id

            == estimator_id

            and restored.outer_fold == outer
        )

        model_rows.append({
            "configuration": configuration,

            "outer_fold": outer,

            "estimator": estimator_id,

            "model_path": str(
                path.relative_to(ROOT)
            ),

            "model_sha256": sha256(path),

            "score_role":
                "IN_SAMPLE_TRAINING_DIAGNOSTIC_ONLY",

            "independent_prediction_authorized":
                False,

            "reserved_prediction_authorized":
                False
        })


# ============================================================
# 9. SAVE DIAGNOSTIC OUTPUTS
# ============================================================

save_csv(
    T / "07A_error_estimator_training_profiles.csv",
    training
)

save_csv(
    T / "07A_standardized_coefficients.csv",
    coefficients
)

save_csv(
    T / "07A_B02_estimator_reproduction.csv",
    reproduction
)

save_csv(
    T / "07A_matched_error_score_diagnostics.csv",
    matched
)

save_csv(
    T / "07A_robustness_error_model_registry.csv",
    model_rows
)

save_csv(
    P / "07A_robustness_error_diagnostic_scores.csv",
    diagnostic_scores
)

summary = (
    matched.groupby(
        "configuration",
        as_index=False
    )
    .agg(
        mean_defect_coefficient=(
            "defect_standardized_coefficient",
            "mean"
        ),

        positive_defect_coefficients=(
            "defect_standardized_coefficient",

            lambda x: int((x > 0).sum())
        ),

        negative_defect_coefficients=(
            "defect_standardized_coefficient",

            lambda x: int((x < 0).sum())
        ),

        mean_absolute_score_change=(
            "mean_absolute_score_change",
            "mean"
        ),

        mean_spearman_correlation=(
            "spearman_correlation",
            "mean"
        )
    )
)

save_csv(
    T / "07A_error_estimator_robustness_summary.csv",
    summary
)


# ============================================================
# 10. FIGURES
# ============================================================

coefficient_plot = matched.pivot(
    index="outer_fold",

    columns="configuration",

    values="defect_standardized_coefficient"
)[CONFIGURATIONS]

ax = coefficient_plot.plot(
    kind="bar",

    figsize=(10, 5),

    rot=0,

    color=[
        "#64748b",
        "#2563eb",
        "#0d9488",
        "#ea580c"
    ]
)

ax.axhline(
    0,

    color="black",

    linewidth=0.8
)

ax.set_title(
    "Standardized Non-conformance Coefficients"
)

ax.set_xlabel("Outer development fold")

ax.set_ylabel(
    "Fitted standardized coefficient"
)

save_figure(
    "07A_defect_coefficient_robustness.png"
)

difference_plot = matched.pivot(
    index="outer_fold",

    columns="configuration",

    values="mean_absolute_score_change"
)[CONFIGURATIONS]

ax = difference_plot.plot(
    kind="bar",

    figsize=(10, 5),

    rot=0
)

ax.set_title(
    "Matched E03/E04 Fitted Error Score Differences"
)

ax.set_xlabel("Outer development fold")

ax.set_ylabel(
    "Mean absolute probability difference"
)

ax.grid(
    axis="y",
    alpha=0.25
)

save_figure(
    "07A_error_score_change_robustness.png"
)


# ============================================================
# 11. FINAL ARTIFACT PRESERVATION
# ============================================================

for relative, expected in VERIFIED.items():

    check(
        f"Inherited preservation: {relative}",

        sha256(ROOT / relative) == expected
    )

for relative, expected in inventory.items():

    check(
        f"Frozen preservation: {relative}",

        sha256(FREEZE / relative) == expected
    )

for relative, expected in (
    approval["source_fingerprints"].items()
):

    check(
        "Original error estimator source preserved",

        sha256(ROOT / relative) == expected
    )

check(
    "Frozen release preserved",

    sha256(release_path) == release_hash
)

check(
    "Twenty-four serialized robustness estimators",

    len(model_rows) == 24
)

check(
    "Two diagnostic figures generated",

    sum(
        path.suffix == ".png"
        for path in SAVED
    ) == 2
)

runtime_guard()

save_csv(
    T / "07A_error_estimator_validation_checks.csv",
    CHECKS
)

elapsed = time.monotonic() - START

maximum_difference = float(
    reproduction[
        "maximum_probability_difference"
    ].max()
)

report = f"""
========================================================================
07A | FINAL ROBUSTNESS ERROR ESTIMATOR SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Classifier configurations    : 4
Estimators trained           : {FIT_COUNT}
Serialized estimators        : {len(model_rows)}
Original B02 reproductions   : 6/6
Maximum B02 score difference : {maximum_difference:.3e}
Fitted diagnostic scores     : {len(diagnostic_scores)}
Coefficient profiles         : {len(coefficients)}
Matched comparisons          : {len(matched)}
Figures generated            : 2
Execution seconds            : {elapsed:.2f}
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

MATCHED ROBUSTNESS ERROR DIAGNOSTICS
{summary.round(6).to_string(index=False)}

RESEARCH STATUS
Robustness error training     : COMPLETED
Original B02 estimators       : REPRODUCED
Matched E03/E04 scaling       : VALIDATED
Model serialization           : VALIDATED
Diagnostic score role         : IN-SAMPLE ONLY
Independent improvement       : NOT ESTABLISHED
Action-risk training          : BLOCKED
Empirical policy selection    : BLOCKED
Primary classifier            : B02 PRESERVED
Primary hypotheses H1/H2/H3    : UNTESTED
Formal hypothesis testing     : BLOCKED
Reserved calibration access   : BLOCKED
Outer test access              : BLOCKED
Frozen artifacts modified      : NO
"""

report_path = (
    R / "07A_robustness_error_estimator_report.txt"
)

report_path.write_text(report)

SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",

    "phase": 8,

    "script": "07A",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "all_validation_checks_passed": True,

    "robustness_error_estimator_training_completed":
        True,

    "estimators_trained": FIT_COUNT,

    "models_serialized": 24,

    "B02_models_reproduced": 6,

    "maximum_B02_score_difference":
        maximum_difference,

    "frozen_artifacts_verified": 422,

    "frozen_release_manifest_sha256":
        release_hash,

    "verified_inherited_artifacts":
        len(VERIFIED),

    "diagnostic_scores":
        len(diagnostic_scores),

    "score_role":
        "IN_SAMPLE_TRAINING_DIAGNOSTIC_ONLY",

    "matched_comparisons": 12,

    "figures_generated": 2,

    "runtime_seconds": elapsed,

    "validation_checks": len(CHECKS),

    "independent_evaluation_performed": False,

    "action_risk_training_performed": False,

    "primary_classifier_changed": False,

    "formal_hypothesis_testing_performed": False,

    "reserved_calibration_accessed": False,

    "outer_test_accessed": False,

    "frozen_artifacts_modified": False,

    "exported_artifacts": [
        {
            "path": str(path.relative_to(ROOT)),

            "sha256": sha256(path)
        }

        for path in SAVED
    ]
}

runtime_guard()

save_json(
    MANIFEST,
    manifest
)

signal.setitimer(
    signal.ITIMER_REAL,
    0
)

print(report)

print("=" * 72)
print("07A | ROBUSTNESS ERROR ESTIMATOR TRAINING COMPLETED")
print("=" * 72)
