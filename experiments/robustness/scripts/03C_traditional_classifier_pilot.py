from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sys
import time
import signal
import warnings
import os

# Restrict numerical computation to one thread.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score, precision_score, recall_score

from threadpoolctl import threadpool_limits

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

BASE = ROOT / "experiments/baselines"
SELECT = ROOT / "experiments/selective_classification"
WORK = ROOT / "experiments/robustness"

OUT = WORK / "outputs"
V = OUT / "validated"
T = OUT / "tables"
F = OUT / "figures"
P = OUT / "predictions"
C = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

CHECKS, SAVED, VERIFIED = [], [], {}

OUTER = 1
CROSSFIT = 1

FIT_COUNT = 0
CONVERGENCE_WARNINGS = []

MAX_FITS = 400
MAX_RUNTIME = 600

START = time.monotonic()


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
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )
    )

    SAVED.append(path)


def verified_file(path):

    relative = str(path.relative_to(ROOT))

    check(
        f"Verified source: {relative}",
        relative in VERIFIED
        and sha256(path) == VERIFIED[relative]
    )

    return path


def save_figure(filename):

    path = F / filename

    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    SAVED.append(path)


def runtime_guard():

    if time.monotonic() - START >= MAX_RUNTIME:
        raise TimeoutError("Approved runtime budget exceeded.")


def timeout_handler(signum, frame):

    raise TimeoutError(
        "Traditional pilot runtime limit reached."
    )


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 8 | ABLATION AND ROBUSTNESS EVALUATION")
print("03C | CONTROLLED TRADITIONAL CLASSIFIER PILOT")
print("=" * 72)


# ============================================================
# 1. INHERITED ARTIFACT INTEGRITY
# ============================================================

check(
    "No subsequent robustness manifests",
    not any(
        p.name[:2].isdigit()
        and int(p.name[:2]) >= 3
        and not p.name.startswith(
            ("03A_", "03B_", "03C_")
        )
        for p in V.glob("*manifest.json")
    )
)

check(
    "Pilot has not previously completed",
    not (
        V / "03C_traditional_classifier_pilot_manifest.json"
    ).exists()
)

directories = [
    BASE / "outputs/validated",
    ROOT / "experiments/defect_error_association/outputs/validated",
    ROOT / "experiments/error_prediction/outputs/validated",
    SELECT / "outputs/validated",
    V
]

for directory in directories:

    for path in sorted(directory.glob("*manifest.json")):

        manifest = read_json(path)

        if "exported_artifacts" not in manifest:
            continue

        check(
            f"Previous validation: {path.name}",
            manifest["all_validation_checks_passed"]
        )

        for artifact in manifest["exported_artifacts"]:

            relative = artifact["path"]
            expected = artifact["sha256"]

            check(
                f"Artifact integrity: {relative}",
                sha256(ROOT / relative) == expected
            )

            if relative in VERIFIED:

                check(
                    f"Consistent checksum: {relative}",
                    VERIFIED[relative] == expected
                )

            VERIFIED[relative] = expected


release_path = FREEZE / "DSHC_v1_release_manifest.json"

release = read_json(release_path)
release_hash = sha256(release_path)

previous = read_json(
    V / "03B_exact_training_reconciliation_manifest.json"
)

check(
    "Frozen release preserved",
    release_hash == previous["frozen_release_manifest_sha256"]
)

inventory = {
    item["path"]: item["sha256"]
    for item in release["artifacts"]
}

check(
    "Frozen artifact count",
    len(inventory) == 422
)

for relative, expected in inventory.items():

    check(
        f"Frozen integrity: {relative}",
        sha256(FREEZE / relative) == expected
    )


def frozen_file(filename):

    matches = [
        relative for relative in inventory
        if Path(relative).name == filename
    ]

    check(
        f"Unique frozen source: {filename}",
        len(matches) == 1
    )

    return FREEZE / matches[0]


# ============================================================
# 2. AUTHORIZATION AND PREFLIGHT
# ============================================================

auth = read_json(
    verified_file(
        C / "02A_robustness_protocol_authorization.json"
    )
)

budget = read_json(
    verified_file(
        C / "02A_traditional_pilot_budget.json"
    )
)

policy = read_json(
    verified_file(
        C / "02A_threshold_selection_contract.json"
    )
)

reconciliation = read_json(
    verified_file(
        C / "03B_pilot_reconciliation_contract.json"
    )
)

check(
    "Researcher conditional pilot approval",
    auth["researcher_explicit_pilot_approval"]
    and auth["traditional_pilot_training_conditionally_authorized"]
    and budget["pilot_training_conditionally_approved"]
)

check(
    "Exact training reconciliation completed",
    reconciliation["exact_selected_C_reconciled"]
    and reconciliation["original_B02_configuration_reconciled"]
    and reconciliation["nested_partition_reconciliation_completed"]
    and reconciliation["leakage_component_separation_validated"]
)

check(
    "Authorized pilot identity",
    reconciliation["outer_fold"] == OUTER
    and reconciliation["crossfit_fold"] == CROSSFIT
)

check(
    "Pilot resource limits",
    budget["maximum_binary_logistic_fits"] == MAX_FITS
    and budget["maximum_cpu_runtime_seconds"] == MAX_RUNTIME
    and budget["maximum_parallel_training_jobs"] == 1
)

check(
    "Reserved evaluation prohibited",
    not auth["reserved_calibration_access_authorized"]
    and not auth["outer_test_execution_authorized"]
    and not auth["formal_hypothesis_testing_authorized"]
)

check(
    "No unauthorized training expansion",
    not budget["full_nine_crossfit_execution_allowed"]
    and not budget["automatic_budget_expansion_allowed"]
    and not budget["gpu_training_allowed"]
)

SELECTED_C = float(reconciliation["selected_C"])

check(
    "Matched original regularization",
    SELECTED_C == 10.0
)

THRESHOLDS = policy["threshold_grid"]
PRIORITY = policy["threshold_priority"]
TIE_TOLERANCE = policy["metric_tie_tolerance"]

check(
    "Registered threshold grid",
    len(THRESHOLDS) == 17
    and set(THRESHOLDS) == set(PRIORITY)
    and PRIORITY[0] == 0.5
)


# ============================================================
# 3. IMPORT VERIFIED TRAINING UTILITIES
# ============================================================

for filename in [
    "dshc_dataset_loader.py",
    "dshc_training_preprocessing.py",
    "dshc_logistic_baseline.py"
]:

    verified_file(BASE / "scripts" / filename)

sys.path.insert(0, str(BASE / "scripts"))

from dshc_dataset_loader import FrozenDatasetLoader

from dshc_training_preprocessing import (
    TrainingOnlyTransformer,
    training_target_profile,
    restore_full_probabilities,
    batch_context,
    TFIDF_CONFIG
)

from dshc_logistic_baseline import (
    LogisticClassificationBaseline
)


# Verify the inherited preprocessing parameters.

# Verify effective inherited preprocessing parameters,
# including scikit-learn defaults.

from sklearn.feature_extraction.text import TfidfVectorizer

frozen_tfidf = auth["frozen_tfidf_configuration"]

effective_tfidf = TfidfVectorizer(
    **TFIDF_CONFIG
).get_params(deep=False)

for key in [
    "analyzer",
    "lowercase",
    "min_df",
    "max_features",
    "sublinear_tf",
    "norm",
    "stop_words"
]:

    check(
        f"TF-IDF parameter: {key}",
        effective_tfidf[key] == frozen_tfidf[key]
    )

check(
    "TF-IDF ngram range",
    list(effective_tfidf["ngram_range"])
    == frozen_tfidf["ngram_range"]
)

print("Effective TF-IDF configuration: VERIFIED")

loader = FrozenDatasetLoader()

taxonomy = read_json(
    frozen_file("03_hierarchical_taxonomy.json")
)

TARGETS = (
    taxonomy["parent_target_columns"]
    + taxonomy["child_target_columns"]
)

PARENTS = taxonomy["parent_labels"]
CHILDREN = taxonomy["child_labels"]

check(
    "Frozen taxonomy dimensions",
    len(TARGETS) == 49
    and len(PARENTS) == 9
    and len(CHILDREN) == 40
)


# ============================================================
# 4. LOAD AUTHORIZED PRIMARY DEVELOPMENT BATCHES
# ============================================================

nested_batches = []

for tuning_fold in reconciliation["nested_tuning_folds"]:

    training = loader.load(
        outer_fold=OUTER,
        stage="nested_tuning",
        role="tuning_fit",
        population="primary",
        task="classification",
        crossfit_fold=CROSSFIT,
        tuning_fold=tuning_fold
    )

    validation = loader.load(
        outer_fold=OUTER,
        stage="nested_tuning",
        role="tuning_validation",
        population="primary",
        task="classification",
        crossfit_fold=CROSSFIT,
        tuning_fold=tuning_fold
    )

    nested_batches.append(
        (tuning_fold, training, validation)
    )

training = loader.load(
    outer_fold=OUTER,
    stage="crossfit",
    role="crossfit_fit",
    population="primary",
    task="classification",
    crossfit_fold=CROSSFIT
)

holdout = loader.load(
    outer_fold=OUTER,
    stage="crossfit",
    role="crossfit_holdout",
    population="primary",
    task="classification",
    crossfit_fold=CROSSFIT
)

check(
    "Exact pilot population sizes",
    training.size == 600
    and holdout.size == 260
)


def validate_pair(fit_batch, prediction_batch):

    check(
        "Training and prediction roles",
        fit_batch.fit_allowed
        and not prediction_batch.fit_allowed
    )

    check(
        "Primary classification population",
        fit_batch.population == "primary"
        and prediction_batch.population == "primary"
        and fit_batch.task == "classification"
        and prediction_batch.task == "classification"
    )

    check(
        "Matched experimental context",
        batch_context(fit_batch)
        == batch_context(prediction_batch)
    )

    for column in [
        "requirementID",
        "projectID",
        "leakage_group"
    ]:

        check(
            f"Partition separation: {column}",
            set(fit_batch.metadata[column]).isdisjoint(
                prediction_batch.metadata[column]
            )
        )

    for batch in [fit_batch, prediction_batch]:

        check(
            "Exact target schema",
            list(batch.targets.columns) == TARGETS
        )

        check(
            "Binary target validity",
            np.isin(
                batch.targets.to_numpy(),
                [0, 1]
            ).all()
        )


validate_pair(training, holdout)

training_ids = set(
    training.metadata["requirementID"]
)

holdout_ids = set(
    holdout.metadata["requirementID"]
)

nested_profiles = pd.read_csv(
    verified_file(
        T / "03B_pilot_nested_partition_profiles.csv"
    )
)

all_validation_ids = []

for fold, fit_batch, validation_batch in nested_batches:

    validate_pair(fit_batch, validation_batch)

    fit_ids = set(
        fit_batch.metadata["requirementID"]
    )

    val_ids = set(
        validation_batch.metadata["requirementID"]
    )

    check(
        f"Nested {fold}: exact training population",
        fit_ids | val_ids == training_ids
        and not (fit_ids | val_ids) & holdout_ids
    )

    expected = nested_profiles.loc[
        nested_profiles["tuning_fold"].eq(fold)
    ].iloc[0]

    check(
        f"Nested {fold}: exact partition sizes",
        fit_batch.size == expected["training_records"]
        and validation_batch.size
        == expected["validation_records"]
    )

    all_validation_ids.extend(
        validation_batch.metadata["requirementID"].tolist()
    )

check(
    "Complete nested validation population",
    len(all_validation_ids) == len(training_ids)
    and set(all_validation_ids) == training_ids
)


# ============================================================
# 5. ACTUAL FIT COUNT BEFORE TRAINING
# ============================================================

fit_profiles = []

for stage, fold, batch in [
    (
        "nested",
        tuning_fold,
        fit_batch
    )
    for tuning_fold, fit_batch, _ in nested_batches
] + [
    ("crossfit_refit", 0, training)
]:

    profile = training_target_profile(batch)

    trainable = int(
        profile["trainable"].sum()
    )

    fit_profiles.append({
        "stage": stage,
        "tuning_fold": fold,
        "training_records": batch.size,
        "trainable_outputs": trainable,
        "constant_outputs": 49 - trainable,
        "weighting_conditions": 2,
        "planned_binary_fits": 2 * trainable
    })

planned_fits = sum(
    row["planned_binary_fits"]
    for row in fit_profiles
)

check(
    "Actual planned fit count within approved budget",
    0 < planned_fits <= MAX_FITS
    and planned_fits
        <= reconciliation["maximum_planned_binary_fits"]
)

save_csv(
    T / "03C_actual_binary_fit_budget.csv",
    fit_profiles
)

print("PREFLIGHT PASSED")
print("Planned binary fits:", planned_fits)
print("Approved ceiling   :", MAX_FITS)

# Enforce elapsed wall-clock runtime.
runtime_guard()

remaining = MAX_RUNTIME - (time.monotonic() - START)

signal.signal(signal.SIGALRM, timeout_handler)
signal.setitimer(signal.ITIMER_REAL, remaining)


# ============================================================
# 6. GUARDED WEIGHTED CLASSIFIER
# ============================================================

class RobustnessLogisticBaseline(
    LogisticClassificationBaseline
):

    def __init__(self, C, class_weight):

        super().__init__(
            C=C,
            threshold=0.5
        )

        if class_weight not in [None, "balanced"]:

            raise ValueError(
                "Unregistered class weighting."
            )

        self.class_weight = class_weight

    def fit(self, batch):

        global FIT_COUNT

        runtime_guard()

        batch.require_fit()

        if batch.task != "classification":
            raise ValueError("Invalid task.")

        if batch.population != "primary":
            raise PermissionError("Invalid population.")

        if batch.outer_fold != OUTER:
            raise PermissionError("Invalid outer fold.")

        if batch.crossfit_fold != CROSSFIT:
            raise PermissionError("Invalid crossfit fold.")

        if batch.role not in [
            "tuning_fit",
            "crossfit_fit"
        ]:
            raise PermissionError("Invalid fitting role.")

        if self._fitted:
            raise RuntimeError("Model already fitted.")

        self.profile = training_target_profile(batch)
        self.context = batch_context(batch)

        self.target_columns = list(
            batch.targets.columns
        )

        self.transformer = TrainingOnlyTransformer(
            "tfidf"
        )

        x = self.transformer.fit_transform(batch)

        y = batch.targets.to_numpy(dtype=int)

        self.trainable = self.profile[
            "trainable"
        ].to_numpy(dtype=bool)

        self.models = {}
        self.convergence_warnings = []

        for j in np.flatnonzero(self.trainable):

            runtime_guard()

            if FIT_COUNT >= MAX_FITS:

                raise RuntimeError(
                    "Binary fit budget exceeded."
                )

            estimator = LogisticRegression(
                C=self.C,
                solver="lbfgs",
                l1_ratio=0.0,
                max_iter=2000,
                class_weight=self.class_weight,
                random_state=42
            )

            # Count attempted fits, including failed fits.
            FIT_COUNT += 1

            with warnings.catch_warnings(
                record=True
            ) as captured:

                warnings.simplefilter(
                    "always",
                    ConvergenceWarning
                )

                estimator.fit(x, y[:, j])

            for warning in captured:

                if issubclass(
                    warning.category,
                    ConvergenceWarning
                ):

                    self.convergence_warnings.append(
                        self.target_columns[j]
                    )

                    CONVERGENCE_WARNINGS.append({
                        "stage": batch.stage,
                        "tuning_fold": batch.tuning_fold,
                        "class_weight": str(
                            self.class_weight
                        ),
                        "target": self.target_columns[j]
                    })

            check(
                "Binary estimator class ordering",
                list(estimator.classes_) == [0, 1]
            )

            self.models[int(j)] = estimator

        self._fitted = True

        return self


def fit_predict(fit_batch, prediction_batch, weight):

    validate_pair(fit_batch, prediction_batch)

    model = RobustnessLogisticBaseline(
        C=SELECTED_C,
        class_weight=weight
    )

    model.fit(fit_batch)

    probabilities = model.predict_proba(
        prediction_batch
    )

    check(
        "Prediction shape",
        probabilities.shape
        == (prediction_batch.size, 49)
    )

    check(
        "Finite probability range",
        np.isfinite(probabilities).all()
        and (
            (probabilities >= 0)
            & (probabilities <= 1)
        ).all()
    )

    absent = model.profile[
        "positive_records"
    ].eq(0).to_numpy()

    universal = model.profile[
        "negative_records"
    ].eq(0).to_numpy()

    check(
        "Absent category fallback preserved",
        (probabilities[:, absent] == 0).all()
    )

    check(
        "Universal category fallback preserved",
        (probabilities[:, universal] == 1).all()
    )

    return model, probabilities


# ============================================================
# 7. NESTED TRAINING-ONLY THRESHOLD SELECTION
# ============================================================

threshold_rows = []
selected_thresholds = {}

weighting_conditions = {
    "UNWEIGHTED": None,
    "BALANCED": "balanced"
}

with threadpool_limits(limits=1):

    for condition, weight in weighting_conditions.items():

        fold_predictions = []

        for tuning_fold, fit_batch, validation_batch in (
            nested_batches
        ):

            _, probabilities = fit_predict(
                fit_batch,
                validation_batch,
                weight
            )

            gold = validation_batch.targets.to_numpy(
                dtype=int
            )

            check(
                "Nested validation has positive child targets",
                gold[:, 9:].sum() > 0
            )

            fold_predictions.append(
                (tuning_fold, gold, probabilities)
            )

        mean_scores = {}

        for threshold in THRESHOLDS:

            scores = []

            for tuning_fold, gold, probabilities in (
                fold_predictions
            ):

                prediction = (
                    probabilities >= threshold
                ).astype(int)

                score = float(
                    f1_score(
                        gold[:, 9:],
                        prediction[:, 9:],
                        average="micro",
                        zero_division=0
                    )
                )

                scores.append(score)

                threshold_rows.append({
                    "weighting": condition,
                    "tuning_fold": tuning_fold,
                    "threshold": threshold,
                    "child_micro_f1": score,
                    "selection_role": "NESTED_VALIDATION"
                })

            mean_scores[threshold] = float(
                np.mean(scores)
            )

        best_score = max(
            mean_scores.values()
        )

        chosen = next(
            threshold
            for threshold in PRIORITY
            if best_score - mean_scores[threshold]
            <= TIE_TOLERANCE
        )

        selected_thresholds[condition] = chosen

        for threshold in THRESHOLDS:

            threshold_rows.append({
                "weighting": condition,
                "tuning_fold": 0,
                "threshold": threshold,
                "child_micro_f1": mean_scores[threshold],
                "selection_role": "MEAN_NESTED_VALIDATION",
                "selected": threshold == chosen
            })


# Freeze selected thresholds before evaluating the holdout.

save_json(
    V / "03C_nested_selected_thresholds.json",
    {
        "outer_fold": OUTER,
        "crossfit_fold": CROSSFIT,
        "selected_C": SELECTED_C,
        "selected_thresholds": selected_thresholds,
        "selection_scope": "NESTED_VALIDATION_ONLY",
        "crossfit_holdout_used_for_selection": False
    }
)

save_csv(
    T / "03C_nested_threshold_selection.csv",
    threshold_rows
)


# ============================================================
# 8. FINAL CROSSFIT TRAINING
# ============================================================

final_models = {}
final_probabilities = {}

with threadpool_limits(limits=1):

    for condition, weight in weighting_conditions.items():

        model, probabilities = fit_predict(
            training,
            holdout,
            weight
        )

        final_models[condition] = model

        final_probabilities[condition] = probabilities

check(
    "Exact planned binary fit count",
    FIT_COUNT == planned_fits
)

check(
    "Binary fit ceiling preserved",
    FIT_COUNT <= MAX_FITS
)


# ============================================================
# 9. STRICT ORIGINAL B02 REPRODUCTION
# ============================================================

reference_path = verified_file(
    BASE / "outputs/predictions/integrated"
    / "fold_1"
    / "06_traditional_operational_predictions.csv"
)

reference = pd.read_csv(
    reference_path,
    dtype={
        "requirementID": str,
        "projectID": str,
        "leakage_group": str
    },
    keep_default_na=False
)

reference = reference.loc[
    reference["crossfit_fold"].eq(CROSSFIT)
].copy()

check(
    "Original B02 holdout population",
    len(reference) == holdout.size
    and reference["requirementID"].is_unique
    and set(reference["requirementID"])
        == holdout_ids
)

reference = (
    reference.set_index("requirementID")
    .loc[holdout.metadata["requirementID"]]
    .reset_index()
)

for column in [
    "requirementID",
    "projectID",
    "leakage_group"
]:

    check(
        f"Original B02 metadata: {column}",
        reference[column].astype(str).tolist()
        == holdout.metadata[column].astype(str).tolist()
    )

old_probability = reference[
    [
        f"B02__prob__{target}"
        for target in TARGETS
    ]
].to_numpy(dtype=float)

old_prediction = reference[
    [
        f"B02__pred__{target}"
        for target in TARGETS
    ]
].to_numpy(dtype=int)

new_probability = final_probabilities[
    "UNWEIGHTED"
]

new_prediction = (
    new_probability >= 0.5
).astype(int)

max_probability_difference = float(
    np.abs(
        old_probability - new_probability
    ).max()
)

check(
    "Original B02 probabilities reproduced",
    max_probability_difference <= 1e-10
)

check(
    "Original B02 decisions reproduced",
    np.array_equal(
        old_prediction,
        new_prediction
    )
)

reference_model = final_models["UNWEIGHTED"]

for j, target in enumerate(TARGETS):

    old_trainable = reference[
        f"B02__trainable__{target}"
    ].to_numpy(dtype=int)

    old_prevalence = reference[
        f"B02__prevalence__{target}"
    ].to_numpy(dtype=float)

    check(
        f"Original training support: {target}",
        (
            old_trainable
            == int(reference_model.trainable[j])
        ).all()
    )

    check(
        f"Original training prevalence: {target}",
        np.allclose(
            old_prevalence,
            reference_model.profile.iloc[j][
                "training_prevalence"
            ],
            atol=1e-12,
            rtol=0
        )
    )


# ============================================================
# 10. DESCRIPTIVE ROBUSTNESS EVALUATION
# ============================================================

configurations = {
    "B02": ("UNWEIGHTED", 0.5),

    "R-B01": ("BALANCED", 0.5),

    "R-B02": (
        "UNWEIGHTED",
        selected_thresholds["UNWEIGHTED"]
    ),

    "R-B03": (
        "BALANCED",
        selected_thresholds["BALANCED"]
    )
}

gold = holdout.targets.to_numpy(dtype=int)

results = []
prediction_frames = []
prevalence_rows = []

for identifier, (condition, threshold) in (
    configurations.items()
):

    probabilities = final_probabilities[condition]

    prediction = (
        probabilities >= threshold
    ).astype(int)

    yc = gold[:, 9:]
    pc = prediction[:, 9:]

    yp = gold[:, :9]
    pp = prediction[:, :9]

    fine = pc.any(axis=1)

    # Any emitted parent or child enables a PARENT
    # candidate after the frozen ancestor closure.

    automated = fine | pp.any(axis=1)

    parent_only = automated & ~fine

    review = ~automated

    check(
        f"{identifier}: candidate partition",
        int(fine.sum())
        + int(parent_only.sum())
        + int(review.sum())
        == holdout.size
    )

    exact_error = (
        yc != pc
    ).any(axis=1)

    row = {
        "configuration": identifier,
        "weighting": condition,
        "threshold": threshold,
        "records": holdout.size,
        "selected_C": SELECTED_C,

        "parent_micro_f1": float(
            f1_score(
                yp, pp,
                average="micro",
                zero_division=0
            )
        ),

        "child_micro_f1": float(
            f1_score(
                yc, pc,
                average="micro",
                zero_division=0
            )
        ),

        "child_macro_f1": float(
            f1_score(
                yc, pc,
                average="macro",
                zero_division=0
            )
        ),

        "child_precision": float(
            precision_score(
                yc, pc,
                average="micro",
                zero_division=0
            )
        ),

        "child_recall": float(
            recall_score(
                yc, pc,
                average="micro",
                zero_division=0
            )
        ),

        "child_exact_set_error_rate": float(
            exact_error.mean()
        ),

        "empty_child_prediction_rate": float(
            (~fine).mean()
        ),

        "emitted_child_categories": int(
            pc.any(axis=0).sum()
        ),

        "gold_child_assignments": int(yc.sum()),

        "predicted_child_assignments": int(pc.sum()),

        "fine_eligible_records": int(fine.sum()),

        "parent_only_records": int(parent_only.sum()),

        "review_only_records": int(review.sum()),

        "maximum_fine_coverage": float(fine.mean()),

        "maximum_automated_coverage": float(
            automated.mean()
        ),

        "coverage_80_feasible": (
            int(automated.sum())
            >= int(np.ceil(0.8 * holdout.size))
        ),

        "diagnostic_scope":
            "SINGLE_DEVELOPMENT_CROSSFIT_PILOT"
    }

    results.append(row)

    prevalence = final_models[condition].profile[
        "training_prevalence"
    ].to_numpy(dtype=float)[9:]

    band_definitions = [
        ("ABSENT", prevalence == 0),

        (
            "GT_0_TO_1_PERCENT",
            (prevalence > 0)
            & (prevalence <= 0.01)
        ),

        (
            "GT_1_TO_5_PERCENT",
            (prevalence > 0.01)
            & (prevalence <= 0.05)
        ),

        (
            "GT_5_TO_10_PERCENT",
            (prevalence > 0.05)
            & (prevalence <= 0.10)
        ),

        (
            "GT_10_PERCENT",
            prevalence > 0.10
        )
    ]

    for band, mask in band_definitions:

        gold_count = int(
            yc[:, mask].sum()
        )

        tp = int(
            (
                yc[:, mask]
                & pc[:, mask]
            ).sum()
        )

        prevalence_rows.append({
            "configuration": identifier,
            "prevalence_band": band,
            "gold_assignments": gold_count,
            "true_positives": tp,
            "omissions": gold_count - tp,
            "recall": (
                tp / gold_count
                if gold_count else np.nan
            )
        })

    # Store pilot outputs separately from primary predictions.

    frame = holdout.metadata.copy()

    frame["outer_fold"] = OUTER
    frame["crossfit_fold"] = CROSSFIT
    frame["configuration"] = identifier
    frame["threshold"] = threshold

    probability_frame = pd.DataFrame(
        probabilities,
        columns=[
            f"prob__{target}"
            for target in TARGETS
        ]
    )

    prediction_frame = pd.DataFrame(
        prediction,
        columns=[
            f"pred__{target}"
            for target in TARGETS
        ]
    )

    frame = pd.concat(
        [
            frame.reset_index(drop=True),
            probability_frame,
            prediction_frame
        ],
        axis=1
    )

    frame["prediction_role"] = (
        "DEVELOPMENT_ROBUSTNESS_PILOT"
    )

    frame["primary_integration_eligible"] = False
    frame["confirmatory_evaluation_eligible"] = False

    prediction_frames.append(frame)


results = pd.DataFrame(results)

prevalence_results = pd.DataFrame(
    prevalence_rows
)

predictions = pd.concat(
    prediction_frames,
    ignore_index=True
)

check(
    "Four matched pilot configurations",
    len(results) == 4
    and results["records"].eq(260).all()
)

check(
    "Complete pilot prediction outputs",
    len(predictions) == 1040
    and not predictions.duplicated(
        ["configuration", "requirementID"]
    ).any()
)

check(
    "Pilot predictions excluded from primary integration",
    not predictions[
        "primary_integration_eligible"
    ].any()
)

save_csv(
    T / "03C_pilot_classification_profiles.csv",
    results
)

save_csv(
    T / "03C_pilot_prevalence_band_profiles.csv",
    prevalence_results
)

save_csv(
    P / "03C_traditional_pilot_predictions.csv",
    predictions
)

save_csv(
    T / "03C_convergence_warnings.csv",
    pd.DataFrame(
        CONVERGENCE_WARNINGS,
        columns=[
            "stage",
            "tuning_fold",
            "class_weight",
            "target"
        ]
    )
)


# ============================================================
# 11. MATCHED FACTORIAL COMPARISONS
# ============================================================

comparisons = [
    ("RC01", "B02", "R-B01"),
    ("RC02", "B02", "R-B02"),
    ("RC03", "R-B01", "R-B03"),
    ("RC04", "R-B02", "R-B03"),
    ("RC05", "B02", "R-B03")
]

indexed = results.set_index("configuration")

comparison_rows = []

for identifier, reference_id, alternative_id in (
    comparisons
):

    ref = indexed.loc[reference_id]
    alt = indexed.loc[alternative_id]

    comparison_rows.append({
        "comparison": identifier,
        "reference": reference_id,
        "alternative": alternative_id,

        "child_micro_f1_difference":
            alt["child_micro_f1"]
            - ref["child_micro_f1"],

        "child_macro_f1_difference":
            alt["child_macro_f1"]
            - ref["child_macro_f1"],

        "child_precision_difference":
            alt["child_precision"]
            - ref["child_precision"],

        "child_recall_difference":
            alt["child_recall"]
            - ref["child_recall"],

        "automated_coverage_difference":
            alt["maximum_automated_coverage"]
            - ref["maximum_automated_coverage"],

        "exact_error_reduction":
            ref["child_exact_set_error_rate"]
            - alt["child_exact_set_error_rate"],

        "descriptive_only": True,

        "formal_inference_performed": False
    })

save_csv(
    T / "03C_matched_factorial_comparisons.csv",
    comparison_rows
)


# ============================================================
# 12. DIAGNOSTIC FIGURES
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

# Figure 1: Nested threshold selection.

threshold_table = pd.DataFrame(
    threshold_rows
)

mean_thresholds = threshold_table.loc[
    threshold_table["selection_role"].eq(
        "MEAN_NESTED_VALIDATION"
    )
]

plt.figure(figsize=(9, 5))

for condition in weighting_conditions:

    part = mean_thresholds.loc[
        mean_thresholds["weighting"].eq(condition)
    ].sort_values("threshold")

    plt.plot(
        part["threshold"],
        part["child_micro_f1"],
        marker="o",
        label=condition
    )

    chosen = selected_thresholds[condition]

    chosen_score = part.loc[
        part["threshold"].eq(chosen),
        "child_micro_f1"
    ].iloc[0]

    plt.scatter(
        chosen,
        chosen_score,
        s=90
    )

plt.axvline(
    0.5,
    linestyle="--",
    color="black",
    label="Original threshold"
)

plt.xlabel("Classification threshold")
plt.ylabel("Mean nested child micro-F1")
plt.title("Training-Only Threshold Selection")
plt.legend()

save_figure(
    "03C_nested_threshold_selection.png"
)


# Figure 2: Classification performance.

ax = results.set_index(
    "configuration"
)[[
    "child_micro_f1",
    "child_macro_f1",
    "child_precision",
    "child_recall"
]].plot(
    kind="bar",
    figsize=(10, 5)
)

ax.set_ylim(0, 1)
ax.set_ylabel("Score")
ax.set_xlabel("Configuration")
ax.set_title("Traditional Classifier Pilot Performance")
ax.tick_params(axis="x", rotation=0)

save_figure(
    "03C_pilot_classification_performance.png"
)


# Figure 3: Candidate availability.

coverage_plot = results.set_index(
    "configuration"
)[[
    "fine_eligible_records",
    "parent_only_records",
    "review_only_records"
]]

coverage_plot = coverage_plot / 260 * 100

ax = coverage_plot.plot(
    kind="bar",
    stacked=True,
    figsize=(9, 5)
)

ax.axhline(
    80,
    color="black",
    linestyle="--",
    label="Primary coverage target"
)

ax.set_ylim(0, 100)
ax.set_ylabel("Development holdout (%)")
ax.set_title("Pilot Candidate Availability")
ax.tick_params(axis="x", rotation=0)
ax.legend()

save_figure(
    "03C_pilot_candidate_availability.png"
)


# Figure 4: Recall by training prevalence.

recall_plot = prevalence_results.pivot(
    index="prevalence_band",
    columns="configuration",
    values="recall"
).reindex([
    "ABSENT",
    "GT_0_TO_1_PERCENT",
    "GT_1_TO_5_PERCENT",
    "GT_5_TO_10_PERCENT",
    "GT_10_PERCENT"
])

recall_plot.index = [
    "Absent",
    "0-1%",
    "1-5%",
    "5-10%",
    ">10%"
]

ax = recall_plot.plot(
    kind="bar",
    figsize=(11, 5)
)

ax.set_ylim(0, 1)
ax.set_ylabel("Child recall")
ax.set_xlabel("Training prevalence")
ax.set_title("Pilot Recall by Label Prevalence")
ax.tick_params(axis="x", rotation=0)

save_figure(
    "03C_pilot_recall_by_prevalence.png"
)


# ============================================================
# 13. ARTIFACT PRESERVATION
# ============================================================

for relative, expected in VERIFIED.items():

    if sha256(ROOT / relative) != expected:

        raise RuntimeError(
            f"Inherited artifact modified: {relative}"
        )

for relative, expected in inventory.items():

    if sha256(FREEZE / relative) != expected:

        raise RuntimeError(
            f"Frozen artifact modified: {relative}"
        )

check(
    "Frozen release preserved",
    sha256(release_path) == release_hash
)

check("Inherited artifacts preserved", True)

check(
    "Four pilot figures generated",
    sum(path.suffix == ".png" for path in SAVED) == 4
)

runtime_guard()

elapsed = time.monotonic() - START

check(
    "Runtime budget preserved",
    elapsed <= MAX_RUNTIME
)

save_csv(
    T / "03C_pilot_validation_checks.csv",
    CHECKS
)


# ============================================================
# 14. COMPACT REPORT AND MANIFEST
# ============================================================

display_columns = [
    "configuration",
    "threshold",
    "child_micro_f1",
    "child_macro_f1",
    "child_precision",
    "child_recall",
    "maximum_automated_coverage",
    "coverage_80_feasible"
]

report = f"""
========================================================================
03C | FINAL TRADITIONAL CLASSIFIER PILOT SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Pilot outer/crossfit fold     : 1/1
Training requirements         : 600
Holdout requirements          : 260
Nested tuning folds           : 3
Selected C                    : {SELECTED_C}
Planned binary model fits     : {planned_fits}
Executed binary model fits    : {FIT_COUNT}
Approved fit ceiling          : 400
Runtime seconds               : {elapsed:.2f}
Approved runtime seconds      : 600
Convergence warnings          : {len(CONVERGENCE_WARNINGS)}
B02 probability difference    : {max_probability_difference:.3e}
Matched configurations        : 4
Matched comparisons           : 5
Figures generated             : 4
Validation checks             : {len(CHECKS)}
Failed validation checks      : 0

SELECTED THRESHOLDS
Unweighted                    : {selected_thresholds["UNWEIGHTED"]}
Balanced                      : {selected_thresholds["BALANCED"]}

PILOT CLASSIFICATION RESULTS
{results[display_columns].round(5).to_string(index=False)}

RESEARCH STATUS
Guarded training interface    : VALIDATED
Actual fit budget             : VALIDATED
Runtime enforcement           : ACTIVE
Original B02 reproduction     : PASS
Traditional classifier pilot  : COMPLETED
Full robustness training      : BLOCKED
Transformer training          : BLOCKED
Primary classifier            : B02 PRESERVED
Primary threshold             : 0.5 PRESERVED
Primary coverage target        : 80% PRESERVED
Primary hypotheses H1/H2/H3    : UNTESTED
Confirmatory evaluation        : NOT PERFORMED
Formal hypothesis testing      : BLOCKED
Reserved calibration access   : BLOCKED
Outer test access              : BLOCKED
Frozen artifacts modified      : NO
"""

report_path = (
    OUT / "reports/03C_traditional_classifier_pilot_report.txt"
)

report_path.write_text(report)
SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 8,
    "script": "03C",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,
    "frozen_release_manifest_sha256": release_hash,

    "outer_fold": OUTER,
    "crossfit_fold": CROSSFIT,

    "training_records": 600,
    "holdout_records": 260,

    "nested_tuning_folds": 3,
    "selected_C": SELECTED_C,
    "selected_thresholds": selected_thresholds,

    "planned_binary_fits": planned_fits,
    "executed_binary_fits": FIT_COUNT,
    "approved_binary_fit_ceiling": MAX_FITS,

    "runtime_seconds": elapsed,
    "approved_runtime_seconds": MAX_RUNTIME,

    "convergence_warnings": len(
        CONVERGENCE_WARNINGS
    ),

    "maximum_B02_probability_difference":
        max_probability_difference,

    "matched_configurations": 4,
    "matched_comparisons": 5,

    "prediction_rows": 1040,
    "figures_generated": 4,

    "guarded_training_interface_validated": True,
    "actual_fit_count_validated": True,
    "runtime_budget_satisfied": True,
    "B02_reference_reproduced": True,

    "pilot_preflight_completed": True,
    "traditional_classifier_pilot_completed": True,

    "empirical_robustness_training_performed": True,

    "full_robustness_training_authorized": False,
    "transformer_training_authorized": False,
    "joint_model_training_authorized": False,

    "primary_classifier_changed": False,
    "primary_threshold_changed": False,
    "primary_coverage_target_changed": False,
    "primary_hypotheses_changed": False,

    "pilot_results_confirmatory": False,
    "primary_prediction_integration_performed": False,

    "independent_outer_test_evaluation_performed": False,
    "empirical_hypotheses_tested": False,

    "formal_hypothesis_testing_authorized": False,
    "reserved_calibration_access_authorized": False,
    "outer_test_execution_authorized": False,

    "frozen_artifacts_modified": False,

    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,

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
    V / "03C_traditional_classifier_pilot_manifest.json",
    manifest
)

signal.setitimer(signal.ITIMER_REAL, 0)

print(report)
