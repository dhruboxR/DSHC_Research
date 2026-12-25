from pathlib import Path
from datetime import datetime
from dataclasses import replace

import hashlib
import json
import time
import warnings
import gc

import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    brier_score_loss,
    log_loss
)

from dshc_dataset_loader import FrozenDatasetLoader

from dshc_training_preprocessing import (
    TrainingOnlyTransformer,
    training_target_profile
)

# ============================================================
# DSHC RESEARCH
# PHASE 4 | BASELINE IMPLEMENTATION
# 05 | SPECIFICATION DEFECT PREDICTION BASELINES
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
WORK = ROOT / "experiments/baselines"
OUT = WORK / "outputs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

SCRIPTS = WORK / "scripts"
TABLES = OUT / "tables"
METRICS = OUT / "metrics"
PREDICTIONS = OUT / "predictions"
VALIDATED = OUT / "validated"
REPORTS = OUT / "reports"

TARGETS = [
    "non_conformance",
    "non_singularity",
    "ambiguity_cue_present"
]

MODELS = {
    "D00": None,
    "D01": "linguistic",
    "D02": "tfidf"
}

C_GRID = [0.1, 1.0, 10.0]
THRESHOLD = 0.5

REPORT = []
CHECKS = []
SAVED = []

TUNING = []
SELECTION = []
FITS = []
PREDICTION_ROWS = []
GOLD_ROWS = []
METRIC_ROWS = []
SUPPORT = []
MODEL_REGISTER = []

START = time.perf_counter()


def log(message=""):

    print(message, flush=True)
    REPORT.append(str(message))


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=2, allow_nan=False)
    )

    SAVED.append(path)


def save_csv(path, rows):

    pd.DataFrame(rows).to_csv(path, index=False)

    SAVED.append(path)


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL"
    })

    log(f"{name:62s}: {'PASS' if passed else 'FAIL'}")

    if not passed:
        raise RuntimeError(name)


def rejected(function, exception=PermissionError):

    try:
        function()
    except exception:
        return True

    return False


log("=" * 78)
log("DSHC RESEARCH")
log("PHASE 4 | BASELINE IMPLEMENTATION")
log("05 | SPECIFICATION DEFECT PREDICTION BASELINES")
log("=" * 78)
log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

log("\n1. INHERITED ARTIFACT VERIFICATION")

manifest_files = [
    "00_baseline_workspace_initialization_manifest.json",
    "01_frozen_dataset_loader_manifest.json",
    "02_training_preprocessing_manifest.json",
    "03_B01_prevalence_baseline_manifest.json",
    "04_B02_logistic_baseline_manifest.json"
]

manifests = [
    read_json(VALIDATED / name)
    for name in manifest_files
]

verified = set()

for manifest in manifests:

    check(
        f"Script {manifest['script']} validation",
        manifest["all_validation_checks_passed"]
    )

    for artifact in manifest["exported_artifacts"]:

        path = ROOT / artifact["path"]

        if sha256(path) != artifact["sha256"]:
            raise RuntimeError(f"Modified artifact: {path}")

        verified.add(artifact["path"])

release_path = FREEZE / "DSHC_v1_release_manifest.json"
release = read_json(release_path)

check(
    "Frozen release manifest unchanged",
    sha256(release_path)
    == manifests[0]["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:

    if sha256(FREEZE / artifact["path"]) != artifact["sha256"]:

        raise RuntimeError(
            f"Modified frozen artifact: {artifact['path']}"
        )

log(f"Verified inherited artifacts: {len(verified)}")
log(f"Verified frozen artifacts: {len(release['artifacts'])}")

loader = FrozenDatasetLoader()

# ============================================================
# 2. CREATE REUSABLE DEFECT PREDICTION MODULE
# ============================================================

log("\n2. CREATE DEFECT PREDICTION MODULE")

module_path = SCRIPTS / "dshc_defect_baselines.py"

module_code = r'''
import warnings

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

from dshc_training_preprocessing import (
    TrainingOnlyTransformer,
    training_target_profile,
    batch_context,
    EXPECTED_VALIDATION_ROLES
)


class DefectBaseline:

    REPRESENTATIONS = {
        "D00": None,
        "D01": "linguistic",
        "D02": "tfidf"
    }

    def __init__(self, model_id, target, C=None):

        if model_id not in self.REPRESENTATIONS:
            raise ValueError("Unknown model.")

        if model_id != "D00" and (
            C is None or C <= 0
        ):
            raise ValueError("Invalid regularization parameter.")

        self.model_id = model_id
        self.target = target
        self.C = C

        self._fitted = False
        self.transformer = None
        self.estimator = None
        self.convergence_warnings = 0

    def fit(self, batch):

        batch.require_fit()

        if batch.task != "defect":
            raise ValueError("Defect task required.")

        if self._fitted:
            raise RuntimeError("Model already fitted.")

        if self.target not in batch.targets.columns:
            raise ValueError("Unknown defect target.")

        profile = training_target_profile(batch)

        self.profile = profile.set_index(
            "target"
        ).loc[self.target].to_dict()

        self.prevalence = float(
            self.profile["training_prevalence"]
        )

        self.trainable = bool(
            self.profile["trainable"]
        )

        self.context = batch_context(batch)
        self.fit_role = batch.role

        self.fit_metadata = {
            column: set(batch.metadata[column])
            for column in [
                "requirementID",
                "projectID",
                "leakage_group"
            ]
        }

        y = batch.targets[
            self.target
        ].to_numpy(dtype=int)

        if self.model_id != "D00" and self.trainable:

            self.transformer = TrainingOnlyTransformer(
                self.REPRESENTATIONS[self.model_id]
            )

            x = self.transformer.fit_transform(batch)

            self.estimator = LogisticRegression(
                C=self.C,
                solver="lbfgs",
                l1_ratio=0.0,
                max_iter=2000,
                class_weight=None,
                random_state=42
            )

            with warnings.catch_warnings(record=True) as caught:

                warnings.simplefilter(
                    "always", ConvergenceWarning
                )

                self.estimator.fit(x, y)

            self.convergence_warnings = sum(
                issubclass(item.category, ConvergenceWarning)
                for item in caught
            )

            if list(self.estimator.classes_) != [0, 1]:

                raise RuntimeError(
                    "Unexpected binary class ordering."
                )

        self._fitted = True

        return self

    def predict_proba(self, batch):

        if not self._fitted:
            raise RuntimeError("Model not fitted.")

        if batch_context(batch) != self.context:

            raise PermissionError(
                "Prediction partition context mismatch."
            )

        expected_role = EXPECTED_VALIDATION_ROLES.get(
            self.fit_role
        )

        if batch.role != expected_role:
            raise PermissionError("Prediction role prohibited.")

        for column, training_values in self.fit_metadata.items():

            if not training_values.isdisjoint(
                batch.metadata[column]
            ):
                raise PermissionError(f"Overlap: {column}")

        if self.estimator is None:

            return np.full(
                batch.size,
                self.prevalence,
                dtype=float
            )

        x = self.transformer.transform(batch)

        return self.estimator.predict_proba(x)[:, 1]

    def predict(self, batch):

        return (
            self.predict_proba(batch) >= 0.5
        ).astype(int)
'''

module_path.write_text(
    module_code.strip() + "\n",
    encoding="utf-8"
)

SAVED.append(module_path)

from dshc_defect_baselines import DefectBaseline

log(f"Created: {module_path.name}")

# ============================================================
# 3. BINARY EVALUATION
# ============================================================

def evaluate(y, p):

    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    if len(y) != len(p) or not len(y):
        raise ValueError("Invalid prediction alignment.")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Nonbinary gold targets.")

    if not np.isfinite(p).all():
        raise ValueError("Nonfinite probabilities.")

    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Probability outside valid range.")

    predicted = (p >= THRESHOLD).astype(int)

    both_classes = len(np.unique(y)) == 2

    return {
        "records": len(y),

        "positive_records": int(y.sum()),

        "negative_records": int((y == 0).sum()),

        "positive_prevalence": float(y.mean()),

        "average_precision": (
            float(average_precision_score(y, p))
            if both_classes else np.nan
        ),

        "auroc": (
            float(roc_auc_score(y, p))
            if both_classes else np.nan
        ),

        "f1": float(
            f1_score(y, predicted, zero_division=0)
        ),

        "precision": float(
            precision_score(y, predicted, zero_division=0)
        ),

        "recall": float(
            recall_score(y, predicted, zero_division=0)
        ),

        "balanced_accuracy": (
            float(balanced_accuracy_score(y, predicted))
            if both_classes else np.nan
        ),

        "mcc": float(
            matthews_corrcoef(y, predicted)
        ),

        "brier_score": float(
            brier_score_loss(y, p)
        ),

        "log_loss": float(
            log_loss(
                y,
                np.clip(p, 1e-12, 1 - 1e-12),
                labels=[0, 1]
            )
        )
    }


def load_batch(**kwargs):

    return loader.load(
        **kwargs,
        population="primary",
        task="defect"
    )


def fit_model(model_id, target, batch, C, purpose):

    started = time.perf_counter()

    model = DefectBaseline(
        model_id,
        target,
        C
    ).fit(batch)

    FITS.append({
        "model_id": model_id,
        "target": target,
        "outer_fold": batch.outer_fold,
        "crossfit_fold": batch.crossfit_fold,
        "tuning_fold": batch.tuning_fold,
        "stage": batch.stage,
        "purpose": purpose,
        "C": C,
        "training_records": batch.size,
        "training_prevalence": model.prevalence,
        "trainable": model.trainable,
        "logistic_model_fitted": (
            model.estimator is not None
        ),
        "convergence_warnings": (
            model.convergence_warnings
        ),
        "fit_seconds": (
            time.perf_counter() - started
        )
    })

    return model


def save_model(model, outer_fold, crossfit_fold):

    directory = WORK / "models" / model.model_id
    directory.mkdir(parents=True, exist_ok=True)

    suffix = (
        f"crossfit_{crossfit_fold:02d}"
        if crossfit_fold is not None
        else "final"
    )

    path = directory / (
        f"05_{model.model_id}_{model.target}_"
        f"outer_{outer_fold:02d}_{suffix}.joblib"
    )

    joblib.dump(model, path, compress=3)

    SAVED.append(path)

    MODEL_REGISTER.append({
        "model_id": model.model_id,
        "target": model.target,
        "outer_fold": outer_fold,
        "crossfit_fold": crossfit_fold,
        "C": model.C,
        "training_prevalence": model.prevalence,
        "path": str(path.relative_to(ROOT)),
        "sha256": sha256(path)
    })


# ============================================================
# 4. NESTED HYPERPARAMETER SELECTION
# ============================================================

def select_C(model_id, target, outer_fold, crossfit_fold):

    if model_id == "D00":
        return None

    final_refit = crossfit_fold is None

    stage = (
        "final_refit_tuning"
        if final_refit else "nested_tuning"
    )

    fit_role = (
        "refit_tuning_fit"
        if final_refit else "tuning_fit"
    )

    validation_role = (
        "refit_tuning_validation"
        if final_refit else "tuning_validation"
    )

    scores = {C: [] for C in C_GRID}

    for tuning_fold in [1, 2, 3]:

        context = {
            "outer_fold": outer_fold,
            "stage": stage,
            "tuning_fold": tuning_fold
        }

        if not final_refit:

            context["crossfit_fold"] = crossfit_fold

        fit = load_batch(
            **context, role=fit_role
        )

        validation = load_batch(
            **context, role=validation_role
        )

        y = validation.targets[
            target
        ].to_numpy(dtype=int)

        for C in C_GRID:

            model = fit_model(
                model_id, target, fit, C,
                "nested_tuning"
            )

            p = model.predict_proba(validation)

            metrics = evaluate(y, p)

            scores[C].append(
                metrics["average_precision"]
            )

            TUNING.append({
                "model_id": model_id,
                "target": target,
                **context,
                "C": C,
                "training_records": fit.size,
                **metrics
            })

            del model

    means = {}

    for C, values in scores.items():

        means[C] = (
            float(np.mean(values))
            if np.isfinite(values).all()
            else np.nan
        )

    feasible = [
        C for C in C_GRID
        if np.isfinite(means[C])
    ]

    if not feasible:

        raise RuntimeError(
            f"No feasible tuning configuration: "
            f"{model_id}/{target}/{outer_fold}/"
            f"{crossfit_fold}"
        )

    best_C = max(
        feasible,
        key=lambda C: means[C]
    )

    for C in C_GRID:

        SELECTION.append({
            "model_id": model_id,
            "target": target,
            "outer_fold": outer_fold,
            "crossfit_fold": crossfit_fold,
            "selection_scope": stage,
            "C": C,
            "mean_average_precision": means[C],
            "selected": C == best_C
        })

    log(
        f"SELECTED | {model_id} | {target} | "
        f"Outer={outer_fold} | Crossfit={crossfit_fold} | "
        f"C={best_C} | AP={means[best_C]:.4f}"
    )

    return best_C


# ============================================================
# 5. DEVELOPMENT OOF PREDICTIONS
# ============================================================

log("\n3. DEVELOPMENT OOF PREDICTIONS")

for model_id in MODELS:

    for target in TARGETS:

        for outer_fold in [1, 2, 3]:

            fold_y = []
            fold_p = []

            for crossfit_fold in [1, 2, 3]:

                C = select_C(
                    model_id,
                    target,
                    outer_fold,
                    crossfit_fold
                )

                fit = load_batch(
                    outer_fold=outer_fold,
                    stage="crossfit",
                    role="crossfit_fit",
                    crossfit_fold=crossfit_fold
                )

                holdout = load_batch(
                    outer_fold=outer_fold,
                    stage="crossfit",
                    role="crossfit_holdout",
                    crossfit_fold=crossfit_fold
                )

                model = fit_model(
                    model_id, target, fit, C,
                    "crossfit_refit"
                )

                p = model.predict_proba(holdout)

                y = holdout.targets[
                    target
                ].to_numpy(dtype=int)

                context = {
                    "model_id": model_id,
                    "target": target,
                    "population": "primary",
                    "outer_fold": outer_fold,
                    "crossfit_fold": crossfit_fold,
                    "selected_C": C
                }

                check(
                    f"{model_id}/{target}/{outer_fold}/"
                    f"{crossfit_fold}: valid OOF probabilities",
                    len(p) == holdout.size
                    and np.isfinite(p).all()
                    and np.all((p >= 0) & (p <= 1))
                )

                for i, metadata in enumerate(
                    holdout.metadata.to_dict("records")
                ):

                    PREDICTION_ROWS.append({
                        **context,
                        **metadata,
                        "probability": float(p[i]),
                        "prediction": int(p[i] >= THRESHOLD),
                        "training_prevalence": model.prevalence,
                        "trainable": int(model.trainable)
                    })

                    if model_id == "D00":

                        GOLD_ROWS.append({
                            "target": target,
                            "outer_fold": outer_fold,
                            "crossfit_fold": crossfit_fold,
                            **metadata,
                            "gold": int(y[i])
                        })

                SUPPORT.append({
                    **context,
                    **model.profile
                })

                result = evaluate(y, p)

                METRIC_ROWS.append({
                    **context,
                    "evaluation_scope": "crossfit_holdout",
                    **result
                })

                fold_y.append(y)
                fold_p.append(p)

                save_model(
                    model,
                    outer_fold,
                    crossfit_fold
                )

                log(
                    f"OOF | {model_id} | {target} | "
                    f"Outer={outer_fold} | "
                    f"Crossfit={crossfit_fold} | "
                    f"AP={result['average_precision']:.4f}"
                )

                del model

            METRIC_ROWS.append({
                "model_id": model_id,
                "target": target,
                "population": "primary",
                "outer_fold": outer_fold,
                "crossfit_fold": None,
                "selected_C": None,
                "evaluation_scope": "outer_development_oof",
                **evaluate(
                    np.concatenate(fold_y),
                    np.concatenate(fold_p)
                )
            })

            gc.collect()

# ============================================================
# 6. FINAL DEVELOPMENT REFITS
# ============================================================

log("\n4. FINAL DEVELOPMENT REFITS")

for model_id in MODELS:

    for target in TARGETS:

        for outer_fold in [1, 2, 3]:

            C = select_C(
                model_id,
                target,
                outer_fold,
                None
            )

            development = load_batch(
                outer_fold=outer_fold,
                stage="outer",
                role="train"
            )

            model = fit_model(
                model_id, target, development, C,
                "final_development_refit"
            )

            save_model(
                model,
                outer_fold,
                None
            )

            log(
                f"REFIT | {model_id} | {target} | "
                f"Outer={outer_fold} | C={C}"
            )

            del model

        gc.collect()

# ============================================================
# 7. PREDICTION RECONCILIATION
# ============================================================

log("\n5. PREDICTION RECONCILIATION")

predictions = pd.DataFrame(PREDICTION_ROWS)
gold = pd.DataFrame(GOLD_ROWS)
metrics = pd.DataFrame(METRIC_ROWS)

tuning = pd.DataFrame(TUNING)
selections = pd.DataFrame(SELECTION)
fits = pd.DataFrame(FITS)

keys = [
    "outer_fold",
    "crossfit_fold",
    "requirementID"
]

expected = pd.read_csv(
    FREEZE /
    "dataset/preparation/outputs/splits/"
    "06_primary_oof_prediction_slots.csv",
    dtype=str,
    keep_default_na=False
)

expected_slots = set(
    map(tuple, expected[keys].to_numpy())
)

for model_id in MODELS:

    for target in TARGETS:

        subset = predictions.loc[
            predictions["model_id"].eq(model_id)
            & predictions["target"].eq(target)
        ]

        check(
            f"{model_id}/{target}: all 2573 OOF slots aligned",
            len(subset) == 2573
            and set(
                map(
                    tuple,
                    subset[keys].astype(str).to_numpy()
                )
            ) == expected_slots
        )

        check(
            f"{model_id}/{target}: unique OOF predictions",
            not subset.duplicated(
                ["outer_fold", "requirementID"]
            ).any()
        )

check(
    "Total defect prediction records",
    len(predictions) == 2573 * 3 * 3
)

check(
    "Gold defect outcome count",
    len(gold) == 2573 * 3
)

check(
    "Gold defect outcomes unique",
    not gold.duplicated(
        ["target", "outer_fold", "requirementID"]
    ).any()
)

check(
    "Gold defect values excluded from prediction file",
    "gold" not in predictions.columns
    and not set(TARGETS).intersection(
        predictions.columns
    )
)

check(
    "All 648 tuning configurations evaluated",
    len(tuning) == 648
)

check(
    "All 72 logistic configurations selected",
    int(selections["selected"].sum()) == 72
)

check(
    "All 756 estimator fits completed",
    len(fits) == 756
)

check(
    "All 108 final and crossfit estimators saved",
    len(MODEL_REGISTER) == 108
)

check(
    "Development metric record count",
    len(metrics) == 108
)

check(
    "No single-class training cases encountered",
    fits["trainable"].all()
)

# ============================================================
# 8. DEVELOPMENT RESULTS
# ============================================================

log("\n6. DEVELOPMENT RESULTS")

fold_results = metrics.loc[
    metrics["evaluation_scope"].eq(
        "outer_development_oof"
    )
].copy()

summary = fold_results.groupby(
    ["target", "model_id"]
)[
    [
        "average_precision",
        "auroc",
        "f1",
        "mcc",
        "brier_score"
    ]
].mean().reset_index()

log("\nMean development metrics across outer folds:")

log(
    summary.round(4)
    .to_string(index=False)
)

log("\nPrimary defect: Non-conformance")

log(
    fold_results.loc[
        fold_results["target"].eq("non_conformance"),
        [
            "model_id",
            "outer_fold",
            "records",
            "positive_prevalence",
            "average_precision",
            "auroc",
            "f1",
            "mcc",
            "brier_score"
        ]
    ].round(4).to_string(index=False)
)

# Matched comparisons are descriptive only.

comparisons = []

for target in TARGETS:

    for outer_fold in [1, 2, 3]:

        subset = fold_results.loc[
            fold_results["target"].eq(target)
            & fold_results["outer_fold"].eq(outer_fold)
        ].set_index("model_id")

        comparisons.append({
            "target": target,
            "outer_fold": outer_fold,
            "D00_AP": subset.loc[
                "D00", "average_precision"
            ],
            "D01_AP": subset.loc[
                "D01", "average_precision"
            ],
            "D02_AP": subset.loc[
                "D02", "average_precision"
            ],
            "D02_minus_D01_AP": (
                subset.loc["D02", "average_precision"]
                - subset.loc["D01", "average_precision"]
            ),
            "D01_minus_D00_AP": (
                subset.loc["D01", "average_precision"]
                - subset.loc["D00", "average_precision"]
            )
        })

# ============================================================
# 9. SERIALIZATION AND LEAKAGE VALIDATION
# ============================================================

log("\n7. SERIALIZATION AND LEAKAGE VALIDATION")

fit = load_batch(
    outer_fold=1,
    stage="crossfit",
    role="crossfit_fit",
    crossfit_fold=1
)

holdout = load_batch(
    outer_fold=1,
    stage="crossfit",
    role="crossfit_holdout",
    crossfit_fold=1
)

for model_id in MODELS:

    for target in TARGETS:

        path = WORK / "models" / model_id / (
            f"05_{model_id}_{target}_"
            "outer_01_crossfit_01.joblib"
        )

        model = joblib.load(path)

        saved = predictions.loc[
            predictions["model_id"].eq(model_id)
            & predictions["target"].eq(target)
            & predictions["outer_fold"].eq(1)
            & predictions["crossfit_fold"].eq(1)
        ].set_index("requirementID").loc[
            holdout.metadata["requirementID"]
        ]

        p = model.predict_proba(holdout)

        check(
            f"{model_id}/{target}: serialization reproduced",
            np.allclose(
                p,
                saved["probability"].to_numpy()
            )
        )

        modified_gold = replace(
            holdout,
            targets=1 - holdout.targets
        )

        check(
            f"{model_id}/{target}: gold-independent prediction",
            np.array_equal(
                p,
                model.predict_proba(modified_gold)
            )
        )

        check(
            f"{model_id}/{target}: holdout fitting denied",
            rejected(
                lambda: DefectBaseline(
                    model_id,
                    target,
                    C=None if model_id == "D00" else 1.0
                ).fit(holdout)
            )
        )

        check(
            f"{model_id}/{target}: refitting denied",
            rejected(
                lambda: model.fit(fit),
                RuntimeError
            )
        )

check(
    "Outer test access blocked",
    rejected(
        lambda: load_batch(
            outer_fold=1,
            stage="outer",
            role="test"
        )
    )
)

check(
    "Reserved calibration access blocked",
    rejected(
        lambda: load_batch(
            outer_fold=1,
            stage="outer",
            role="calibration"
        )
    )
)

# ============================================================
# 10. CONVERGENCE AND COMPUTATIONAL REVIEW
# ============================================================

log("\n8. COMPUTATIONAL REVIEW")

logistic_fits = int(
    fits["logistic_model_fitted"].sum()
)

convergence_warnings = int(
    fits["convergence_warnings"].sum()
)

check(
    "Expected logistic regression fits",
    logistic_fits == 720
)

log(f"Total estimator fits: {len(fits)}")
log(f"Logistic regression fits: {logistic_fits}")
log(f"Convergence warnings: {convergence_warnings}")

if convergence_warnings:

    log(
        "WARNING: Convergence review required "
        "before final evaluation."
    )

# ============================================================
# 11. CONFIGURATION AND OUTPUTS
# ============================================================

configuration = {
    "models": {
        "D00": "Training prevalence",
        "D01": "29 linguistic features and logistic regression",
        "D02": "TF-IDF and logistic regression"
    },

    "targets": TARGETS,
    "primary_target": "non_conformance",
    "primary_training_population": "primary",

    "C_candidates": C_GRID,
    "solver": "lbfgs",
    "regularization": "L2",
    "l1_ratio": 0.0,
    "max_iter": 2000,
    "class_weight": None,
    "random_state": 42,
    "threshold": THRESHOLD,

    "selection_metric": (
        "Mean nested validation average precision"
    ),

    "independent_target_configuration_selection": True,

    "undefined_tuning_metric_policy": (
        "Candidate infeasible if any tuning-fold AP is undefined"
    ),

    "tie_break": "First registered grid candidate",
    "training_only_preprocessing": True,
    "outer_test_access": False,
    "calibration_access": False
}

save_json(
    WORK / "configs/05_defect_baseline_configuration.json",
    configuration
)

outputs = {
    TABLES / "05_defect_nested_tuning_results.csv":
        tuning,

    TABLES / "05_defect_configuration_selection.csv":
        selections,

    TABLES / "05_defect_fit_diagnostics.csv":
        fits,

    TABLES / "05_defect_training_support.csv":
        SUPPORT,

    TABLES / "05_defect_model_register.csv":
        MODEL_REGISTER,

    PREDICTIONS / "05_defect_development_oof_predictions.csv":
        predictions,

    METRICS / "05_defect_development_oof_gold.csv":
        gold,

    METRICS / "05_defect_development_metrics.csv":
        metrics,

    METRICS / "05_defect_mean_development_metrics.csv":
        summary,

    METRICS / "05_defect_matched_comparisons.csv":
        comparisons
}

for path, rows in outputs.items():

    save_csv(path, rows)

# ============================================================
# 12. FROZEN ARTIFACT PRESERVATION
# ============================================================

log("\n9. FROZEN ARTIFACT PRESERVATION")

for artifact in release["artifacts"]:

    if sha256(FREEZE / artifact["path"]) != artifact["sha256"]:

        raise RuntimeError(
            f"Frozen artifact modified: {artifact['path']}"
        )

check(
    "All 422 frozen artifacts preserved",
    len(release["artifacts"]) == 422
)

check(
    "Frozen release manifest preserved",
    sha256(release_path)
    == manifests[0]["frozen_release_manifest_sha256"]
)

save_csv(
    TABLES / "05_defect_baseline_validation_tests.csv",
    CHECKS
)

# ============================================================
# 13. BASELINE MANIFEST
# ============================================================

elapsed = time.perf_counter() - START

manifest = {
    "research_name": "DSHC",
    "phase": 4,
    "script": "05",

    "created_at": datetime.now().isoformat(),

    "source_dataset_sha256":
        manifests[0]["source_dataset_sha256"],

    "frozen_inventory_sha256":
        release["inventory_sha256"],

    "frozen_artifacts_verified": 422,
    "verified_inherited_artifacts": len(verified),

    "defect_baselines_implemented": list(MODELS),
    "defect_targets": TARGETS,
    "primary_population": "primary",

    "nested_tuning_configurations": len(tuning),
    "selected_logistic_configurations": 72,

    "total_estimator_fits": len(fits),
    "logistic_regression_fits": logistic_fits,

    "saved_estimators": len(MODEL_REGISTER),

    "development_oof_prediction_records": len(predictions),
    "development_gold_records": len(gold),

    "development_metric_records": len(metrics),
    "convergence_warnings": convergence_warnings,

    "validation_checks": len(CHECKS),

    "all_validation_checks_passed": all(
        row["status"] == "PASS"
        for row in CHECKS
    ),

    "execution_seconds": elapsed,

    "defect_model_training_performed": True,
    "actual_oof_predictions_generated": True,

    "transformer_training_performed": False,
    "outer_test_execution_authorized": False,
    "outer_test_predictions_generated": False,
    "calibration_predictions_generated": False,
    "empirical_hypotheses_tested": False,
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
    VALIDATED / "05_defect_baselines_manifest.json",
    manifest
)

# ============================================================
# 14. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 78)
log("05 | FINAL DEFECT BASELINE SUMMARY")
log("=" * 78)

log("Implemented defect baselines : D00, D01, D02")
log("Defect targets               : 3")
log(f"Tuning configurations        : {len(tuning)}")
log(f"Total estimator fits         : {len(fits)}")
log(f"Logistic regression fits      : {logistic_fits}")
log(f"Saved estimators              : {len(MODEL_REGISTER)}")
log(f"OOF prediction records        : {len(predictions)}")
log(f"Gold outcome records          : {len(gold)}")
log(f"Development metric records    : {len(metrics)}")
log(f"Convergence warnings          : {convergence_warnings}")
log(f"Validation checks             : {len(CHECKS)}")
log("Failed checks                 : 0")
log(f"Execution seconds             : {elapsed:.2f}")

log("\nRESEARCH STATUS")

log("Traditional defect baselines  : COMPLETED")
log("Nested tuning                 : COMPLETED")
log("Development OOF predictions   : GENERATED")
log("Final development estimators  : SAVED")
log("Primary defect                : NON-CONFORMANCE")
log("Transformer training          : NO")
log("Reserved calibration access   : BLOCKED")
log("Outer test access             : BLOCKED")
log("Research hypotheses tested    : NO")
log("Frozen artifacts modified     : NO")

log("\nSAVED OUTPUTS")

for path in SAVED:
    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 78)
log("05 | SPECIFICATION DEFECT BASELINES COMPLETED")
log("=" * 78)

(
    REPORTS /
    "05_specification_defect_baselines_report.txt"
).write_text(
    "\n".join(REPORT) + "\n"
)
