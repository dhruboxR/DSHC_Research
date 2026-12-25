from pathlib import Path
from datetime import datetime

import hashlib
import json
import py_compile
import time
import warnings
import gc

import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import f1_score

from dshc_dataset_loader import FrozenDatasetLoader

from dshc_training_preprocessing import (
    training_target_profile,
    threshold_probabilities,
    TrainingOnlyTransformer
)

# ============================================================
# DSHC RESEARCH
# PHASE 4 | BASELINE IMPLEMENTATION
# 04 | B02 TF-IDF AND LOGISTIC REGRESSION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
WORK = ROOT / "experiments/baselines"
OUT = WORK / "outputs"

SCRIPT_DIR = WORK / "scripts"
TABLE_DIR = OUT / "tables"
REPORT_DIR = OUT / "reports"
VALIDATED_DIR = OUT / "validated"
PREDICTION_DIR = OUT / "predictions"
METRIC_DIR = OUT / "metrics"

MODEL_DIR = WORK / "models/B02"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

CANDIDATES = [0.1, 1.0, 10.0]
THRESHOLD = 0.5

REPORT = []
TESTS = []
SAVED = []

START_TIME = time.perf_counter()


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
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    SAVED.append(path)


def save_csv(path, data):

    pd.DataFrame(data).to_csv(path, index=False)
    SAVED.append(path)


def check(name, condition):

    passed = bool(condition)

    TESTS.append({
        "test": name,
        "status": "PASS" if passed else "FAIL"
    })

    log(f"{name:65s}: {'PASS' if passed else 'FAIL'}")

    assert passed, name


def rejected(function, exception):

    try:
        function()
    except exception:
        return True

    return False


log("=" * 80)
log("DSHC RESEARCH")
log("PHASE 4 | BASELINE IMPLEMENTATION")
log("04 | B02 TF-IDF AND LOGISTIC REGRESSION")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. VERIFY INHERITED ARTIFACTS
# ============================================================

log("\n1. INHERITED ARTIFACT VERIFICATION")
log("-" * 80)

manifest_files = [
    "00_baseline_workspace_initialization_manifest.json",
    "01_frozen_dataset_loader_manifest.json",
    "02_training_preprocessing_manifest.json",
    "03_B01_prevalence_baseline_manifest.json"
]

manifests = [
    read_json(VALIDATED_DIR / filename)
    for filename in manifest_files
]

verified = set()

for manifest in manifests:

    check(
        f"Script {manifest['script']} validation passed",
        manifest["all_validation_checks_passed"]
    )

    for artifact in manifest["exported_artifacts"]:

        path = ROOT / artifact["path"]

        assert sha256(path) == artifact["sha256"], path

        verified.add(artifact["path"])

release_path = FREEZE / "DSHC_v1_release_manifest.json"
release = read_json(release_path)

check(
    "Frozen release manifest unchanged",
    sha256(release_path)
    == manifests[0]["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:

    path = FREEZE / artifact["path"]

    assert sha256(path) == artifact["sha256"], path

log(f"Verified inherited artifacts: {len(verified)}")
log(f"Verified frozen artifacts: {len(release['artifacts'])}")

loader = FrozenDatasetLoader()

PARENTS = loader.taxonomy["parent_target_columns"]
CHILDREN = loader.taxonomy["child_target_columns"]
TARGETS = PARENTS + CHILDREN

INCIDENCE = np.asarray(
    loader.taxonomy["incidence_matrix"],
    dtype=int
)

# ============================================================
# 2. CREATE REUSABLE LOGISTIC CLASSIFIER
# ============================================================

log("\n2. CREATE REUSABLE LOGISTIC CLASSIFIER")
log("-" * 80)

module_path = SCRIPT_DIR / "dshc_logistic_baseline.py"

module_code = r'''
import numpy as np
import warnings

from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

from dshc_training_preprocessing import (
    TrainingOnlyTransformer,
    training_target_profile,
    restore_full_probabilities,
    threshold_probabilities,
    batch_context
)


class LogisticClassificationBaseline:

    def __init__(self, C=1.0, threshold=0.5):

        if C <= 0:
            raise ValueError("Invalid C.")

        self.C = float(C)
        self.threshold = threshold
        self._fitted = False

    def fit(self, batch):

        batch.require_fit()

        if batch.task != "classification":
            raise ValueError("Classification task required.")

        if self._fitted:
            raise RuntimeError("Model already fitted.")

        self.profile = training_target_profile(batch)
        self.context = batch_context(batch)

        self.target_columns = list(batch.targets.columns)

        self.transformer = TrainingOnlyTransformer("tfidf")

        x = self.transformer.fit_transform(batch)
        y = batch.targets.to_numpy(dtype=int)

        self.trainable = self.profile[
            "trainable"
        ].to_numpy(dtype=bool)

        self.models = {}
        self.convergence_warnings = []

        for j in np.flatnonzero(self.trainable):

            estimator = LogisticRegression(
                C=self.C,
                solver="lbfgs",
                l1_ratio=0.0,
                max_iter=2000,
                class_weight=None,
                random_state=42
            )

            with warnings.catch_warnings(record=True) as captured:

                warnings.simplefilter(
                    "always", ConvergenceWarning
                )

                estimator.fit(x, y[:, j])

            for warning in captured:

                if issubclass(
                    warning.category, ConvergenceWarning
                ):

                    self.convergence_warnings.append(
                        self.target_columns[j]
                    )

            if list(estimator.classes_) != [0, 1]:

                raise RuntimeError(
                    "Unexpected binary class ordering."
                )

            self.models[int(j)] = estimator

        self._fitted = True

        return self

    def predict_proba(self, batch):

        if not self._fitted:
            raise RuntimeError("Model not fitted.")

        if batch.role == self.transformer._fit_role:
            raise PermissionError(
                "Held-out prediction batch required."
            )

        if list(batch.targets.columns) != self.target_columns:
            raise ValueError("Target dimension mismatch.")

        x = self.transformer.transform(batch)

        probabilities = np.empty(
            (batch.size, int(self.trainable.sum())),
            dtype=float
        )

        for column, j in enumerate(
            np.flatnonzero(self.trainable)
        ):

            probabilities[:, column] = (
                self.models[int(j)]
                .predict_proba(x)[:, 1]
            )

        return restore_full_probabilities(
            probabilities,
            self.profile,
            batch.size
        )

    def predict(self, batch):

        return threshold_probabilities(
            self.predict_proba(batch),
            self.threshold
        )
'''

module_path.write_text(
    module_code.strip() + "\n",
    encoding="utf-8"
)

py_compile.compile(str(module_path), doraise=True)

SAVED.append(module_path)

from dshc_logistic_baseline import (
    LogisticClassificationBaseline
)

log(f"Created module: {module_path.name}")

# ============================================================
# 3. METRIC UTILITIES
# ============================================================

def evaluate(y, probabilities):

    predicted = threshold_probabilities(
        probabilities, THRESHOLD
    )

    gp, gc = y[:, :9], y[:, 9:]
    pp, pc = predicted[:, :9], predicted[:, 9:]

    implied_parents = (
        pc @ INCIDENCE.T > 0
    ).astype(int)

    closed_parents = np.maximum(
        pp, implied_parents
    )

    return {
        "records": len(y),

        "parent_micro_f1": float(
            f1_score(gp, pp, average="micro", zero_division=0)
        ),

        "parent_macro_f1": float(
            f1_score(gp, pp, average="macro", zero_division=0)
        ),

        "child_micro_f1": float(
            f1_score(gc, pc, average="micro", zero_division=0)
        ),

        "child_macro_f1": float(
            f1_score(gc, pc, average="macro", zero_division=0)
        ),

        "hierarchical_micro_f1": float(
            f1_score(
                np.concatenate([gp, gc], axis=1),
                np.concatenate([closed_parents, pc], axis=1),
                average="micro",
                zero_division=0
            )
        ),

        "child_exact_set_accuracy": float(
            np.all(gc == pc, axis=1).mean()
        ),

        "child_exact_set_error_rate": float(
            np.any(gc != pc, axis=1).mean()
        ),

        "child_hamming_loss": float(
            np.mean(gc != pc)
        ),

        "child_brier_score": float(
            np.mean((gc - probabilities[:, 9:]) ** 2)
        ),

        "mean_predicted_child_cardinality": float(
            pc.sum(axis=1).mean()
        ),

        "empty_child_predictions": int(
            (pc.sum(axis=1) == 0).sum()
        ),

        "empty_child_prediction_rate": float(
            (pc.sum(axis=1) == 0).mean()
        ),

        "raw_hierarchy_violation_records": int(
            np.any(
                (implied_parents == 1) & (pp == 0),
                axis=1
            ).sum()
        )
    }


# ============================================================
# 4. NESTED HYPERPARAMETER TUNING
# ============================================================

log("\n3. NESTED HYPERPARAMETER TUNING")
log("-" * 80)

tuning_records = []
selection_records = []
support_records = []
fit_records = []

predictions = []
gold_records = []
metric_records = []

fit_count = 0
binary_model_count = 0


def fit_model(batch, C, purpose):

    global fit_count, binary_model_count

    started = time.perf_counter()

    model = LogisticClassificationBaseline(
        C=C,
        threshold=THRESHOLD
    ).fit(batch)

    elapsed = time.perf_counter() - started

    fit_count += 1
    binary_model_count += len(model.models)

    fit_records.append({
        "outer_fold": batch.outer_fold,
        "crossfit_fold": batch.crossfit_fold,
        "tuning_fold": batch.tuning_fold,
        "stage": batch.stage,
        "purpose": purpose,
        "C": C,
        "training_records": batch.size,
        "vocabulary_size": model.transformer.feature_count,
        "binary_models_fitted": len(model.models),
        "convergence_warning_count": len(
            model.convergence_warnings
        ),
        "fit_seconds": elapsed
    })

    if model.convergence_warnings:

        log(
            "WARNING: Convergence warnings for "
            + ", ".join(model.convergence_warnings)
        )

    return model


def select_configuration(outer_fold, crossfit_fold=None):

    final_refit = crossfit_fold is None

    stage = (
        "final_refit_tuning"
        if final_refit
        else "nested_tuning"
    )

    fit_role = (
        "refit_tuning_fit"
        if final_refit
        else "tuning_fit"
    )

    validation_role = (
        "refit_tuning_validation"
        if final_refit
        else "tuning_validation"
    )

    scores = {
        C: [] for C in CANDIDATES
    }

    for tuning_fold in [1, 2, 3]:

        context = {
            "outer_fold": outer_fold,
            "stage": stage,
            "tuning_fold": tuning_fold
        }

        if not final_refit:

            context["crossfit_fold"] = crossfit_fold

        fit = loader.load(
            **context,
            role=fit_role
        )

        validation = loader.load(
            **context,
            role=validation_role
        )

        for C in CANDIDATES:

            model = fit_model(
                fit, C, "hyperparameter_tuning"
            )

            probabilities = model.predict_proba(
                validation
            )

            result = evaluate(
                validation.targets.to_numpy(dtype=int),
                probabilities
            )

            score = result["child_micro_f1"]

            scores[C].append(score)

            tuning_records.append({
                "model_id": "B02",
                **context,
                "C": C,
                "training_records": fit.size,
                "validation_records": validation.size,
                **result
            })

            log(
                f"Outer={outer_fold} | "
                f"Crossfit={crossfit_fold} | "
                f"Tuning={tuning_fold} | "
                f"C={C} | "
                f"Child F1={score:.4f}"
            )

            del model, probabilities
            gc.collect()

    means = {
        C: float(np.mean(values))
        for C, values in scores.items()
    }

    # First candidate wins an exact tie.

    best_C = max(
        CANDIDATES,
        key=lambda C: means[C]
    )

    for C in CANDIDATES:

        selection_records.append({
            "outer_fold": outer_fold,
            "crossfit_fold": crossfit_fold,
            "selection_scope": stage,
            "C": C,
            "mean_child_micro_f1": means[C],
            "selected": C == best_C
        })

    log(
        f"SELECTED | Outer={outer_fold} | "
        f"Crossfit={crossfit_fold} | "
        f"C={best_C} | Mean F1={means[best_C]:.4f}"
    )

    return best_C


# ============================================================
# 5. DEVELOPMENT OOF GENERATION
# ============================================================

log("\n4. DEVELOPMENT OOF GENERATION")
log("-" * 80)

for outer_fold in [1, 2, 3]:

    fold_gold = []
    fold_probabilities = []

    for crossfit_fold in [1, 2, 3]:

        best_C = select_configuration(
            outer_fold,
            crossfit_fold
        )

        fit = loader.load(
            outer_fold=outer_fold,
            stage="crossfit",
            role="crossfit_fit",
            crossfit_fold=crossfit_fold
        )

        holdout = loader.load(
            outer_fold=outer_fold,
            stage="crossfit",
            role="crossfit_holdout",
            crossfit_fold=crossfit_fold
        )

        model = fit_model(
            fit,
            best_C,
            "crossfit_refit"
        )

        probabilities = model.predict_proba(holdout)

        predicted = threshold_probabilities(
            probabilities,
            THRESHOLD
        )

        y = holdout.targets.to_numpy(dtype=int)

        prefix = (
            f"Outer {outer_fold}, crossfit {crossfit_fold}"
        )

        check(
            f"{prefix}: output dimensions",
            probabilities.shape == (holdout.size, 49)
        )

        check(
            f"{prefix}: valid probabilities",
            np.isfinite(probabilities).all()
            and np.all(probabilities >= 0)
            and np.all(probabilities <= 1)
        )

        check(
            f"{prefix}: unsupported label fallback",
            np.allclose(
                probabilities[:, ~model.trainable],
                model.profile.loc[
                    ~model.trainable,
                    "training_prevalence"
                ].to_numpy()
            )
        )

        check(
            f"{prefix}: correct training boundaries",
            model.transformer._fit_ids
            == set(fit.metadata["requirementID"])
            and model.transformer._fit_ids.isdisjoint(
                holdout.metadata["requirementID"]
            )
        )

        context = {
            "model_id": "B02",
            "population": "primary",
            "outer_fold": outer_fold,
            "crossfit_fold": crossfit_fold,
            "selected_C": best_C
        }

        prevalence = model.profile[
            "training_prevalence"
        ].to_numpy()

        for record in model.profile.to_dict("records"):

            support_records.append({
                **context,
                **record
            })

        for i, metadata in enumerate(
            holdout.metadata.to_dict("records")
        ):

            row = {**context, **metadata}
            gold = {**context, **metadata}

            for j, target in enumerate(TARGETS):

                row[f"prob__{target}"] = float(
                    probabilities[i, j]
                )

                row[f"pred__{target}"] = int(
                    predicted[i, j]
                )

                row[f"trainable__{target}"] = int(
                    model.trainable[j]
                )

                row[f"prevalence__{target}"] = float(
                    prevalence[j]
                )

                gold[target] = int(y[i, j])

            predictions.append(row)
            gold_records.append(gold)

        result = evaluate(y, probabilities)

        metric_records.append({
            **context,
            "evaluation_scope": "crossfit_holdout",
            "training_records": fit.size,
            **result
        })

        fold_gold.append(y)
        fold_probabilities.append(probabilities)

        model_path = MODEL_DIR / (
            f"04_B02_outer_{outer_fold:02d}_"
            f"crossfit_{crossfit_fold:02d}.joblib"
        )

        joblib.dump(
            model,
            model_path,
            compress=3
        )

        SAVED.append(model_path)

        log(
            f"OOF | {prefix} | "
            f"C={best_C} | "
            f"Child micro-F1={result['child_micro_f1']:.4f}"
        )

        del model
        gc.collect()

    result = evaluate(
        np.concatenate(fold_gold, axis=0),
        np.concatenate(fold_probabilities, axis=0)
    )

    metric_records.append({
        "model_id": "B02",
        "population": "primary",
        "outer_fold": outer_fold,
        "crossfit_fold": None,
        "selected_C": None,
        "evaluation_scope": "outer_development_oof",
        "training_records": None,
        **result
    })

# ============================================================
# 6. FINAL DEVELOPMENT REFIT
# ============================================================

log("\n5. FINAL DEVELOPMENT REFIT")
log("-" * 80)

# These models are trained on outer development data only.
# No calibration or outer test predictions are generated.

refit_records = []

for outer_fold in [1, 2, 3]:

    best_C = select_configuration(
        outer_fold,
        crossfit_fold=None
    )

    development = loader.load(
        outer_fold=outer_fold,
        stage="outer",
        role="train"
    )

    model = fit_model(
        development,
        best_C,
        "final_development_refit"
    )

    model_path = MODEL_DIR / (
        f"04_B02_outer_{outer_fold:02d}_final.joblib"
    )

    joblib.dump(
        model,
        model_path,
        compress=3
    )

    SAVED.append(model_path)

    refit_records.append({
        "outer_fold": outer_fold,
        "selected_C": best_C,
        "development_records": development.size,
        "trainable_targets": len(model.models),
        "vocabulary_size": model.transformer.feature_count,
        "model_path": str(model_path.relative_to(ROOT)),
        "model_sha256": sha256(model_path),
        "outer_test_predictions_generated": False
    })

    log(
        f"REFIT | Outer={outer_fold} | "
        f"C={best_C} | Records={development.size}"
    )

    del model
    gc.collect()

# ============================================================
# 7. OOF PREDICTION RECONCILIATION
# ============================================================

log("\n6. OOF PREDICTION RECONCILIATION")
log("-" * 80)

prediction_df = pd.DataFrame(predictions)
gold_df = pd.DataFrame(gold_records)
metric_df = pd.DataFrame(metric_records)

tuning_df = pd.DataFrame(tuning_records)
selection_df = pd.DataFrame(selection_records)
fit_df = pd.DataFrame(fit_records)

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

check(
    "Expected 2573 OOF predictions",
    len(prediction_df) == 2573
)

check(
    "OOF predictions unique within outer fold",
    not prediction_df.duplicated(
        ["outer_fold", "requirementID"]
    ).any()
)

check(
    "Predictions match frozen OOF slots",
    set(map(tuple, prediction_df[keys].astype(str).to_numpy()))
    == set(map(tuple, expected[keys].to_numpy()))
)

check(
    "Gold and prediction identifiers aligned",
    prediction_df[keys].equals(gold_df[keys])
)

check(
    "All 49 probability dimensions retained",
    len([
        c for c in prediction_df.columns
        if c.startswith("prob__")
    ]) == 49
)

check(
    "Gold labels excluded from prediction file",
    not set(TARGETS).intersection(prediction_df.columns)
)

check(
    "All 108 tuning configurations evaluated",
    len(tuning_df) == 108
)

check(
    "All 12 model configurations selected",
    int(selection_df["selected"].sum()) == 12
)

check(
    "Expected total classification pipeline fits",
    fit_count == 120
)

check(
    "Expected development metric records",
    len(metric_df) == 12
)

check(
    "Three final development models saved",
    len(refit_records) == 3
)

# ============================================================
# 8. MODEL COMPARISON WITH B01
# ============================================================

log("\n7. DEVELOPMENT BASELINE COMPARISON")
log("-" * 80)

b01 = pd.read_csv(
    METRIC_DIR /
    "03_B01_primary_development_metrics.csv"
)

b01_gold = pd.read_csv(
    METRIC_DIR /
    "03_B01_primary_development_oof_gold.csv",
    dtype={"requirementID": str}
)

b01_aligned = b01_gold.set_index(keys).loc[
    pd.MultiIndex.from_frame(gold_df[keys])
]

check(
    "B01 and B02 gold outcomes identical",
    np.array_equal(
        b01_aligned[TARGETS].to_numpy(dtype=int),
        gold_df[TARGETS].to_numpy(dtype=int)
    )
)

combined = pd.concat(
    [
        b01.loc[
            b01["evaluation_scope"].eq(
                "outer_development_oof"
            )
        ],

        metric_df.loc[
            metric_df["evaluation_scope"].eq(
                "outer_development_oof"
            )
        ]
    ],
    ignore_index=True
)

display_columns = [
    "model_id",
    "outer_fold",
    "records",
    "parent_micro_f1",
    "child_micro_f1",
    "child_macro_f1",
    "hierarchical_micro_f1",
    "child_exact_set_error_rate",
    "empty_child_prediction_rate",
    "child_brier_score"
]

log(
    combined[display_columns]
    .sort_values(["outer_fold", "model_id"])
    .round(4)
    .to_string(index=False)
)

comparison_records = []

for fold in [1, 2, 3]:

    subset = combined.loc[
        combined["outer_fold"].eq(fold)
    ].set_index("model_id")

    comparison_records.append({
        "outer_fold": fold,

        "B01_child_micro_f1": float(
            subset.loc["B01", "child_micro_f1"]
        ),

        "B02_child_micro_f1": float(
            subset.loc["B02", "child_micro_f1"]
        ),

        "child_micro_f1_difference": float(
            subset.loc["B02", "child_micro_f1"]
            - subset.loc["B01", "child_micro_f1"]
        ),

        "exact_set_error_reduction": float(
            subset.loc["B01", "child_exact_set_error_rate"]
            - subset.loc["B02", "child_exact_set_error_rate"]
        )
    })

log("\nDevelopment differences only:")

log(
    pd.DataFrame(comparison_records)
    .round(4)
    .to_string(index=False)
)

# ============================================================
# 9. LEAKAGE GUARD AND SERIALIZATION TESTS
# ============================================================

log("\n8. LEAKAGE AND SERIALIZATION TESTS")
log("-" * 80)

fit = loader.load(
    outer_fold=1,
    stage="crossfit",
    role="crossfit_fit",
    crossfit_fold=1
)

holdout = loader.load(
    outer_fold=1,
    stage="crossfit",
    role="crossfit_holdout",
    crossfit_fold=1
)

check(
    "Holdout fitting prohibited",
    rejected(
        lambda: LogisticClassificationBaseline().fit(holdout),
        PermissionError
    )
)

model = joblib.load(
    MODEL_DIR / "04_B02_outer_01_crossfit_01.joblib"
)

check(
    "Serialized model cannot be refitted",
    rejected(
        lambda: model.fit(fit),
        RuntimeError
    )
)

from dataclasses import replace

altered = replace(
    holdout,
    targets=1 - holdout.targets
)

check(
    "Predictions independent of holdout gold values",
    np.array_equal(
        model.predict_proba(holdout),
        model.predict_proba(altered)
    )
)

saved_predictions = prediction_df.loc[
    prediction_df["outer_fold"].eq(1)
    & prediction_df["crossfit_fold"].eq(1)
].set_index("requirementID").loc[
    holdout.metadata["requirementID"]
]

probability_columns = [
    f"prob__{target}" for target in TARGETS
]

check(
    "Serialized model reproduces OOF predictions",
    np.allclose(
        model.predict_proba(holdout),
        saved_predictions[probability_columns]
        .to_numpy(dtype=float)
    )
)

check(
    "Outer test access remains prohibited",
    rejected(
        lambda: loader.load(
            outer_fold=1,
            stage="outer",
            role="test"
        ),
        PermissionError
    )
)

check(
    "Reserved calibration access remains prohibited",
    rejected(
        lambda: loader.load(
            outer_fold=1,
            stage="outer",
            role="calibration"
        ),
        PermissionError
    )
)

del model
gc.collect()

# ============================================================
# 10. CONVERGENCE REVIEW
# ============================================================

log("\n9. TRAINING CONVERGENCE REVIEW")
log("-" * 80)

convergence_count = int(
    fit_df["convergence_warning_count"].sum()
)

log(f"Classification pipeline fits: {fit_count}")
log(f"Individual binary models fitted: {binary_model_count}")
log(f"Convergence warnings: {convergence_count}")

if convergence_count:

    log(
        "WARNING: Review convergence diagnostics before "
        "approving empirical outer test execution."
    )

# ============================================================
# 11. SAVE CONFIGURATION
# ============================================================

configuration = {
    "model_id": "B02",
    "name": "TF-IDF One-vs-Rest Logistic Regression",
    "population": "primary",
    "C_candidates": CANDIDATES,
    "solver": "lbfgs",
    "regularization": "L2",
    "l1_ratio": 0.0,
    "max_iter": 2000,
    "class_weight": None,
    "random_state": 42,
    "threshold": THRESHOLD,
    "selection_metric": "Mean nested validation child micro-F1",
    "tie_break": "First candidate in registered grid",
    "constant_target_policy": "Training-only fixed probability",
    "preprocessing_fitted_per_training_partition": True,
    "crossfit_holdout_used_for_tuning": False,
    "calibration_access": False,
    "outer_test_access": False
}

save_json(
    WORK / "configs/04_B02_logistic_configuration.json",
    configuration
)

# ============================================================
# 12. SAVE RESULTS
# ============================================================

log("\n10. SAVE DEVELOPMENT RESULTS")
log("-" * 80)

tables = {
    TABLE_DIR / "04_B02_nested_tuning_results.csv":
        tuning_df,

    TABLE_DIR / "04_B02_configuration_selection.csv":
        selection_df,

    TABLE_DIR / "04_B02_training_target_support.csv":
        support_records,

    TABLE_DIR / "04_B02_fit_diagnostics.csv":
        fit_df,

    TABLE_DIR / "04_B02_final_refit_register.csv":
        refit_records,

    METRIC_DIR / "04_B02_primary_development_metrics.csv":
        metric_df,

    METRIC_DIR / "04_B02_primary_development_oof_gold.csv":
        gold_df,

    METRIC_DIR / "04_B01_B02_development_comparison.csv":
        comparison_records,

    PREDICTION_DIR / "04_B02_primary_development_oof_predictions.csv":
        prediction_df
}

for path, data in tables.items():

    save_csv(path, data)

# ============================================================
# 13. FROZEN ARTIFACT PRESERVATION
# ============================================================

log("\n11. FROZEN ARTIFACT PRESERVATION")
log("-" * 80)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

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
    TABLE_DIR / "04_B02_validation_tests.csv",
    TESTS
)

# ============================================================
# 14. BASELINE MANIFEST
# ============================================================

elapsed = time.perf_counter() - START_TIME

manifest = {
    "research_name": "DSHC",
    "phase": 4,
    "script": "04",
    "model_id": "B02",
    "created_at": datetime.now().isoformat(),

    "source_dataset_sha256":
        manifests[0]["source_dataset_sha256"],

    "frozen_inventory_sha256":
        release["inventory_sha256"],

    "frozen_artifacts_verified": 422,
    "verified_inherited_artifacts": len(verified),

    "classification_dimensions": 49,
    "tuning_configurations_evaluated": len(tuning_df),
    "classification_pipeline_fits": fit_count,
    "binary_models_fitted": binary_model_count,

    "crossfit_models_saved": 9,
    "final_development_models_saved": 3,

    "development_oof_predictions": len(prediction_df),
    "development_metric_records": len(metric_df),

    "convergence_warnings": convergence_count,

    "validation_checks": len(TESTS),
    "all_validation_checks_passed": all(
        row["status"] == "PASS"
        for row in TESTS
    ),

    "execution_seconds": elapsed,

    "baseline_implemented": True,
    "model_training_performed": True,
    "development_model_training_performed": True,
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
    VALIDATED_DIR / "04_B02_logistic_baseline_manifest.json",
    manifest
)

# ============================================================
# 15. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("04 | FINAL B02 CLASSIFICATION BASELINE SUMMARY")
log("=" * 80)

log(f"Tuning configurations         : {len(tuning_df)}")
log(f"Classification pipeline fits  : {fit_count}")
log(f"Binary models fitted           : {binary_model_count}")
log("Crossfit models saved          : 9")
log("Final development models saved : 3")
log(f"OOF predictions                : {len(prediction_df)}")
log(f"Convergence warnings           : {convergence_count}")
log(f"Validation checks              : {len(TESTS)}")
log("Failed checks                  : 0")
log(f"Execution seconds              : {elapsed:.2f}")

log("\nRESEARCH STATUS")

log("B02 implementation             : COMPLETED")
log("Nested hyperparameter tuning   : COMPLETED")
log("Development OOF predictions    : GENERATED")
log("Final development models       : SAVED")
log("B01 versus B02 comparison      : COMPLETED")
log("Reserved calibration access    : BLOCKED")
log("Outer test access              : BLOCKED")
log("Transformer training           : NO")
log("Frozen artifacts modified      : NO")
log("Research hypotheses tested     : NO")

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED:
    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("04 | B02 CLASSIFICATION BASELINE COMPLETED")
log("=" * 80)

(
    REPORT_DIR /
    "04_tfidf_logistic_classification_baseline_report.txt"
).write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
