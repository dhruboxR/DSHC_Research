from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import ast
import sys
import time
import signal
import warnings
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score
)

from threadpoolctl import threadpool_limits

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

BASE = ROOT / "experiments/baselines"
WORK = ROOT / "experiments/robustness"

OUT = WORK / "outputs"
V = OUT / "validated"
T = OUT / "tables"
F = OUT / "figures"
P = OUT / "predictions"
M = OUT / "metrics"
C = WORK / "configs"
R = OUT / "reports"

FREEZE = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

for directory in [V, T, F, P, M, C, R]:
    directory.mkdir(parents=True, exist_ok=True)

CHECKS = []
SAVED = []
VERIFIED = {}

FIT_COUNT = 0
CONVERGENCE_WARNINGS = []

MAX_FITS = 3528
MAX_RUNTIME = 600

START = time.monotonic()

OUTER = None
CROSSFIT = None
SELECTED_C = None

MANIFEST_PATH = (
    V / "03E_full_traditional_robustness_manifest.json"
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


def save_csv(path, data):

    pd.DataFrame(data).to_csv(
        path,
        index=False
    )

    SAVED.append(path)


def runtime_guard():

    if time.monotonic() - START >= MAX_RUNTIME:

        raise TimeoutError(
            "Approved full robustness runtime exceeded."
        )


def timeout_handler(signum, frame):

    raise TimeoutError(
        "Full robustness execution timed out."
    )


def register_file(relative, expected):

    path = (ROOT / relative).resolve()

    check(
        f"Safe inherited artifact: {relative}",
        path.is_relative_to(ROOT.resolve())
    )

    check(
        f"Artifact integrity: {relative}",
        path.is_file()
        and sha256(path) == expected
    )

    if relative in VERIFIED:

        check(
            f"Consistent checksum: {relative}",
            VERIFIED[relative] == expected
        )

    VERIFIED[relative] = expected


def verified_file(path):

    relative = str(path.relative_to(ROOT))

    check(
        f"Verified source: {relative}",
        relative in VERIFIED
        and sha256(path) == VERIFIED[relative]
    )

    return path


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


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 8 | ABLATION AND ROBUSTNESS EVALUATION")
print("03E | FULL TRADITIONAL ROBUSTNESS")
print("=" * 72)

check(
    "Full robustness has not previously completed",
    not MANIFEST_PATH.exists()
)

check(
    "No later robustness manifests",
    not any(
        p.name[:2].isdigit()
        and int(p.name[:2]) >= 4
        for p in V.glob("*manifest.json")
    )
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
    BASE / "outputs/validated",

    ROOT / (
        "experiments/defect_error_association/"
        "outputs/validated"
    ),

    ROOT / (
        "experiments/error_prediction/"
        "outputs/validated"
    ),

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

        status = manifest.get(
            "all_validation_checks_passed",
            manifest.get("validation_passed", False)
        )

        check(
            f"Inherited validation: {path.name}",
            status is True
        )

        exported = manifest["exported_artifacts"]

        if isinstance(exported, dict):

            entries = exported.items()

        else:

            entries = [
                (
                    item["path"],
                    item["sha256"]
                )
                for item in exported
            ]

        for relative, expected in entries:

            register_file(
                relative,
                expected
            )

release_path = (
    FREEZE / "DSHC_v1_release_manifest.json"
)

release = read_json(release_path)
release_hash = sha256(release_path)

pilot_manifest = read_json(
    V / "03C_traditional_classifier_pilot_manifest.json"
)

check(
    "Pilot completed successfully",
    pilot_manifest[
        "traditional_classifier_pilot_completed"
    ]
    and pilot_manifest[
        "B02_reference_reproduced"
    ]
    and pilot_manifest[
        "all_validation_checks_passed"
    ]
)

check(
    "Frozen manifest unchanged",
    release_hash
    == pilot_manifest[
        "frozen_release_manifest_sha256"
    ]
)

inventory = {
    item["path"]: item["sha256"]
    for item in release["artifacts"]
}

check(
    "Frozen artifact inventory",
    len(inventory) == 422
    and release["artifact_count"] == 422
)

for relative, expected in inventory.items():

    path = (FREEZE / relative).resolve()

    check(
        f"Frozen integrity: {relative}",
        path.is_relative_to(FREEZE.resolve())
        and path.is_file()
        and sha256(path) == expected
    )


def frozen_file(filename):

    matches = [
        relative
        for relative in inventory
        if Path(relative).name == filename
    ]

    check(
        f"Unique frozen artifact: {filename}",
        len(matches) == 1
    )

    return FREEZE / matches[0]


# ============================================================
# 2. FULL ROBUSTNESS AUTHORIZATION
# ============================================================

approval = read_json(
    verified_file(
        C / "03D_full_traditional_robustness_authorization.json"
    )
)

protocol_manifest = read_json(
    V / "03D_full_traditional_robustness_protocol_manifest.json"
)

check(
    "Full robustness researcher approval",
    approval["researcher_explicit_approval"]
    and approval["full_robustness_training_authorized"]
    and protocol_manifest[
        "full_robustness_training_authorized"
    ]
)

check(
    "Development-only execution",
    approval["execution_scope"]
    == "PRIMARY_DEVELOPMENT_CROSSFIT_ONLY"
)

check(
    "Original scientific configuration preserved",
    approval["primary_classifier"] == "B02"
    and approval["primary_defect_predictor"] == "D02"
    and approval["primary_threshold"] == 0.5
    and approval["primary_coverage_target"] == 0.8
)

for permission in [
    "outer_final_refit_authorized",
    "transformer_training_authorized",
    "joint_model_training_authorized",
    "downstream_error_estimator_training_authorized",
    "reserved_calibration_access_authorized",
    "outer_test_access_authorized",
    "formal_hypothesis_testing_authorized"
]:

    check(
        f"Unauthorized scope blocked: {permission}",
        approval[permission] is False
    )

budget = approval["computational_budget"]

check(
    "Approved computational limits",
    budget["maximum_binary_model_fits"] == MAX_FITS
    and budget["maximum_runtime_seconds"] == MAX_RUNTIME
    and budget["cpu_threads"] == 1
    and not budget["gpu_training"]
)

for relative, expected in (
    approval["source_fingerprints"].items()
):

    register_file(
        relative,
        expected
    )

policy = read_json(
    verified_file(
        C / "02A_threshold_selection_contract.json"
    )
)

THRESHOLDS = policy["threshold_grid"]
PRIORITY = policy["threshold_priority"]
TIE_TOLERANCE = policy["metric_tie_tolerance"]

check(
    "Original threshold selection contract",
    len(THRESHOLDS) == 17
    and set(THRESHOLDS) == set(PRIORITY)
    and PRIORITY[0] == 0.5
    and THRESHOLDS
    == approval["threshold_selection"]["grid"]
)

profiles = pd.read_csv(
    verified_file(
        T / "03D_full_crossfit_training_budget.csv"
    )
)

nested_profiles = pd.read_csv(
    verified_file(
        T / "03D_nested_partition_profiles.csv"
    )
)

check(
    "Approved partition design",
    len(profiles) == 9
    and len(nested_profiles) == 27
    and not profiles.duplicated(
        ["outer_fold", "crossfit_fold"]
    ).any()
    and not nested_profiles.duplicated(
        ["outer_fold", "crossfit_fold", "tuning_fold"]
    ).any()
)

check(
    "All nine crossfit combinations registered",
    set(
        zip(
            profiles["outer_fold"],
            profiles["crossfit_fold"]
        )
    )
    == {
        (outer, crossfit)
        for outer in [1, 2, 3]
        for crossfit in [1, 2, 3]
    }
)


# ============================================================
# 3. REUSE VALIDATED PILOT TRAINING FUNCTIONS
# ============================================================

for filename in [
    "dshc_dataset_loader.py",
    "dshc_training_preprocessing.py",
    "dshc_logistic_baseline.py"
]:

    verified_file(
        BASE / "scripts" / filename
    )

sys.path.insert(
    0,
    str(BASE / "scripts")
)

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

from sklearn.feature_extraction.text import TfidfVectorizer

pilot_auth = read_json(
    verified_file(
        C / "02A_robustness_protocol_authorization.json"
    )
)

frozen_tfidf = pilot_auth[
    "frozen_tfidf_configuration"
]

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
        f"Frozen TF-IDF parameter: {key}",
        effective_tfidf[key] == frozen_tfidf[key]
    )

check(
    "Frozen TF-IDF ngram configuration",
    list(effective_tfidf["ngram_range"])
    == frozen_tfidf["ngram_range"]
)

taxonomy = read_json(
    frozen_file(
        "03_hierarchical_taxonomy.json"
    )
)

TARGETS = (
    taxonomy["parent_target_columns"]
    + taxonomy["child_target_columns"]
)

PARENTS = taxonomy["parent_labels"]
CHILDREN = taxonomy["child_labels"]

check(
    "Frozen classification dimensions",
    len(TARGETS) == 49
    and len(PARENTS) == 9
    and len(CHILDREN) == 40
)

loader = FrozenDatasetLoader()

pilot_source = verified_file(
    WORK / "scripts/03C_traditional_classifier_pilot.py"
)

pilot_tree = ast.parse(
    pilot_source.read_text()
)

required_definitions = [
    "validate_pair",
    "RobustnessLogisticBaseline",
    "fit_predict"
]

recovered = []

for name in required_definitions:

    matches = [
        node
        for node in pilot_tree.body
        if isinstance(
            node,
            (ast.FunctionDef, ast.ClassDef)
        )
        and node.name == name
    ]

    check(
        f"Exact pilot definition recovered: {name}",
        len(matches) == 1
    )

    recovered.append(matches[0])

# Execute only the three verified definitions.
# Do not execute the pilot's top-level training code.

module = ast.Module(
    body=recovered,
    type_ignores=[]
)

exec(
    compile(
        module,
        str(pilot_source),
        "exec"
    ),
    globals()
)

print("Verified pilot training interface: RECOVERED")


# ============================================================
# 4. LOAD AND VALIDATE ALL DEVELOPMENT PARTITIONS
# ============================================================

batches = {}
fit_budget_rows = []

slots = pd.read_csv(
    frozen_file(
        "06_primary_oof_prediction_slots.csv"
    ),
    dtype={"requirementID": str}
)

check(
    "Expected development OOF population",
    len(slots) == 2573
)

check(
    "Unique frozen OOF slots",
    not slots.duplicated(
        ["outer_fold", "requirementID"]
    ).any()
)

for row in profiles.sort_values(
    ["outer_fold", "crossfit_fold"]
).itertuples(index=False):

    OUTER = int(row.outer_fold)
    CROSSFIT = int(row.crossfit_fold)
    SELECTED_C = float(row.selected_C)

    check(
        "Matched registered regularization",
        SELECTED_C in [0.1, 1.0, 10.0]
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

    validate_pair(
        training,
        holdout
    )

    check(
        f"Fold {OUTER}/{CROSSFIT}: approved sizes",
        training.size == int(row.fit_records)
        and holdout.size == int(row.holdout_records)
    )

    training_ids = set(
        training.metadata["requirementID"].astype(str)
    )

    holdout_ids = set(
        holdout.metadata["requirementID"].astype(str)
    )

    expected_slots = slots[
        slots["outer_fold"].eq(OUTER)
        & slots["crossfit_fold"].eq(CROSSFIT)
    ]

    check(
        "Crossfit holdout matches frozen slots",
        holdout_ids == set(
            expected_slots["requirementID"]
        )
        and len(holdout_ids) == holdout.size
    )

    nested_batches = []
    validation_ids = []

    for tuning_fold in [1, 2, 3]:

        fit_batch = loader.load(
            outer_fold=OUTER,
            stage="nested_tuning",
            role="tuning_fit",
            population="primary",
            task="classification",
            crossfit_fold=CROSSFIT,
            tuning_fold=tuning_fold
        )

        val_batch = loader.load(
            outer_fold=OUTER,
            stage="nested_tuning",
            role="tuning_validation",
            population="primary",
            task="classification",
            crossfit_fold=CROSSFIT,
            tuning_fold=tuning_fold
        )

        validate_pair(
            fit_batch,
            val_batch
        )

        approved = nested_profiles.loc[
            nested_profiles["outer_fold"].eq(OUTER)
            & nested_profiles["crossfit_fold"].eq(CROSSFIT)
            & nested_profiles["tuning_fold"].eq(tuning_fold)
        ]

        check(
            "Unique approved nested partition",
            len(approved) == 1
        )

        approved = approved.iloc[0]

        check(
            "Nested partition sizes preserved",
            fit_batch.size == approved["fit_records"]
            and val_batch.size
            == approved["validation_records"]
        )

        check(
            "Nested C preserved",
            float(approved["selected_C"])
            == SELECTED_C
        )

        fit_ids = set(
            fit_batch.metadata["requirementID"].astype(str)
        )

        val_ids = set(
            val_batch.metadata["requirementID"].astype(str)
        )

        check(
            "Exact nested training population",
            fit_ids | val_ids == training_ids
            and not (fit_ids | val_ids) & holdout_ids
        )

        validation_ids.extend(
            val_batch.metadata[
                "requirementID"
            ].astype(str).tolist()
        )

        nested_batches.append(
            (
                tuning_fold,
                fit_batch,
                val_batch
            )
        )

    check(
        "Complete nested validation population",
        len(validation_ids) == len(training_ids)
        and set(validation_ids) == training_ids
    )

    batches[(OUTER, CROSSFIT)] = {
        "training": training,
        "holdout": holdout,
        "nested": nested_batches,
        "selected_C": SELECTED_C
    }

    fit_partitions = [
        (
            "nested_tuning",
            tuning,
            fit_batch
        )

        for tuning, fit_batch, _ in nested_batches

    ] + [
        (
            "crossfit_refit",
            0,
            training
        )
    ]

    for stage, tuning, batch in fit_partitions:

        profile = training_target_profile(batch)

        trainable = int(
            profile["trainable"].sum()
        )

        fit_budget_rows.append({
            "outer_fold": OUTER,
            "crossfit_fold": CROSSFIT,
            "stage": stage,
            "tuning_fold": tuning,
            "training_records": batch.size,
            "trainable_outputs": trainable,
            "constant_outputs": 49 - trainable,
            "planned_binary_fits": 2 * trainable
        })

fit_budget = pd.DataFrame(
    fit_budget_rows
)

planned_fits = int(
    fit_budget["planned_binary_fits"].sum()
)

check(
    "All nine training batches prepared",
    len(batches) == 9
)

check(
    "All 36 fitting partitions prepared",
    len(fit_budget) == 36
)

check(
    "Exact fit budget within authorization",
    0 < planned_fits <= MAX_FITS
)

split_budgets = (
    fit_budget.groupby(
        ["outer_fold", "crossfit_fold"]
    )["planned_binary_fits"].sum()
)

check(
    "Per-crossfit fit ceilings preserved",
    split_budgets.le(
        budget["maximum_binary_fits_per_crossfit"]
    ).all()
)

print("PREFLIGHT PASSED")
print("Planned binary fits:", planned_fits)
print("Approved ceiling   :", MAX_FITS)


# ============================================================
# 5. METRIC UTILITIES
# ============================================================

WEIGHTS = {
    "UNWEIGHTED": None,
    "BALANCED": "balanced"
}

COMPARISONS = [
    ("RC01", "B02", "R-B01"),
    ("RC02", "B02", "R-B02"),
    ("RC03", "R-B01", "R-B03"),
    ("RC04", "R-B02", "R-B03"),
    ("RC05", "B02", "R-B03")
]


def evaluate(gold, prediction):

    yp = gold[:, :9]
    pp = prediction[:, :9]

    yc = gold[:, 9:]
    pc = prediction[:, 9:]

    fine = pc.any(axis=1)

    automated = (
        fine | pp.any(axis=1)
    )

    parent_only = automated & ~fine
    review = ~automated

    check(
        "Candidate eligibility partition",
        int(fine.sum())
        + int(parent_only.sum())
        + int(review.sum())
        == len(gold)
    )

    return {
        "records": len(gold),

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
            (yc != pc).any(axis=1).mean()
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

        "parent_only_records": int(
            parent_only.sum()
        ),

        "review_only_records": int(
            review.sum()
        ),

        "automated_eligible_records": int(
            automated.sum()
        ),

        "maximum_fine_coverage": float(
            fine.mean()
        ),

        "maximum_automated_coverage": float(
            automated.mean()
        ),

        "coverage_80_feasible": bool(
            automated.sum()
            >= np.ceil(0.8 * len(gold))
        )
    }


def prevalence_bands(prevalence):

    return [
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


# ============================================================
# 6. FULL NESTED DEVELOPMENT TRAINING
# ============================================================

threshold_rows = []
threshold_choices = []
split_results = []
prediction_frames = []
gold_frames = []
prevalence_rows = []
reproduction_rows = []

for (OUTER, CROSSFIT), batch in sorted(
    batches.items()
):

    SELECTED_C = batch["selected_C"]

    training = batch["training"]
    holdout = batch["holdout"]

    nested_batches = batch["nested"]

    split_start_count = FIT_COUNT
    split_warning_start = len(
        CONVERGENCE_WARNINGS
    )

    selected_thresholds = {}

    with threadpool_limits(limits=1):

        # Thresholds selected independently within
        # the current crossfit training population.

        for condition, weight in WEIGHTS.items():

            nested_predictions = []

            for tuning, fit_batch, val_batch in (
                nested_batches
            ):

                _, probabilities = fit_predict(
                    fit_batch,
                    val_batch,
                    weight
                )

                gold = val_batch.targets.to_numpy(
                    dtype=int
                )

                check(
                    "Nested positive child targets",
                    gold[:, 9:].sum() > 0
                )

                nested_predictions.append(
                    (
                        tuning,
                        gold,
                        probabilities
                    )
                )

            mean_scores = {}

            for threshold in THRESHOLDS:

                scores = []

                for tuning, gold, probabilities in (
                    nested_predictions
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
                        "outer_fold": OUTER,
                        "crossfit_fold": CROSSFIT,
                        "tuning_fold": tuning,
                        "weighting": condition,
                        "threshold": threshold,
                        "child_micro_f1": score
                    })

                mean_scores[threshold] = float(
                    np.mean(scores)
                )

            best = max(
                mean_scores.values()
            )

            chosen = next(
                threshold
                for threshold in PRIORITY
                if best - mean_scores[threshold]
                <= TIE_TOLERANCE
            )

            selected_thresholds[
                condition
            ] = chosen

            threshold_choices.append({
                "outer_fold": OUTER,
                "crossfit_fold": CROSSFIT,
                "weighting": condition,
                "selected_C": SELECTED_C,
                "selected_threshold": chosen,
                "mean_nested_child_micro_f1":
                    mean_scores[chosen]
            })

        check(
            "Threshold selection complete before holdout inference",
            len(selected_thresholds) == 2
            and all(
                threshold in THRESHOLDS
                for threshold in (
                    selected_thresholds.values()
                )
            )
        )

        final_models = {}
        final_probabilities = {}

        # Refit each weighting condition once.

        for condition, weight in WEIGHTS.items():

            model, probabilities = fit_predict(
                training,
                holdout,
                weight
            )

            final_models[condition] = model

            final_probabilities[
                condition
            ] = probabilities

    split_fit_count = (
        FIT_COUNT - split_start_count
    )

    check(
        "Exact crossfit binary fit count",
        split_fit_count
        == int(
            split_budgets.loc[
                (OUTER, CROSSFIT)
            ]
        )
    )

    for warning in CONVERGENCE_WARNINGS[
        split_warning_start:
    ]:

        warning["outer_fold"] = OUTER
        warning["crossfit_fold"] = CROSSFIT


    # ========================================================
    # 7. STRICT B02 REPRODUCTION
    # ========================================================

    reference_path = verified_file(
        BASE
        / "outputs/predictions/integrated"
        / f"fold_{OUTER}"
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

    reference = reference[
        reference["crossfit_fold"].eq(CROSSFIT)
    ].copy()

    check(
        "Original B02 matched holdout identifiers",
        len(reference) == holdout.size
        and reference["requirementID"].is_unique
        and set(reference["requirementID"])
        == set(
            holdout.metadata[
                "requirementID"
            ].astype(str)
        )
    )

    reference = (
        reference.set_index("requirementID")
        .loc[
            holdout.metadata[
                "requirementID"
            ].astype(str)
        ]
        .reset_index()
    )

    for column in [
        "requirementID",
        "projectID",
        "leakage_group"
    ]:

        check(
            f"B02 metadata aligned: {column}",
            reference[column].astype(str).tolist()
            == holdout.metadata[
                column
            ].astype(str).tolist()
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

    difference = float(
        np.abs(
            old_probability
            - new_probability
        ).max()
    )

    check(
        "Original B02 probabilities reproduced",
        difference <= 1e-10
    )

    check(
        "Original B02 predictions reproduced",
        np.array_equal(
            old_prediction,
            (new_probability >= 0.5).astype(int)
        )
    )

    reference_model = final_models[
        "UNWEIGHTED"
    ]

    for j, target in enumerate(TARGETS):

        check(
            f"B02 training support: {target}",
            (
                reference[
                    f"B02__trainable__{target}"
                ].to_numpy(dtype=int)
                == int(reference_model.trainable[j])
            ).all()
        )

        check(
            f"B02 training prevalence: {target}",
            np.allclose(
                reference[
                    f"B02__prevalence__{target}"
                ].to_numpy(dtype=float),

                reference_model.profile.iloc[j][
                    "training_prevalence"
                ],

                atol=1e-12,
                rtol=0
            )
        )

    reproduction_rows.append({
        "outer_fold": OUTER,
        "crossfit_fold": CROSSFIT,
        "records": holdout.size,
        "maximum_probability_difference":
            difference,
        "binary_fits": split_fit_count,
        "reproduced": True
    })


    # ========================================================
    # 8. FOUR MATCHED CONFIGURATIONS
    # ========================================================

    configurations = {
        "B02": (
            "UNWEIGHTED",
            0.5
        ),

        "R-B01": (
            "BALANCED",
            0.5
        ),

        "R-B02": (
            "UNWEIGHTED",
            selected_thresholds["UNWEIGHTED"]
        ),

        "R-B03": (
            "BALANCED",
            selected_thresholds["BALANCED"]
        )
    }

    gold = holdout.targets.to_numpy(
        dtype=int
    )

    metadata = holdout.metadata[
        [
            "requirementID",
            "projectID",
            "leakage_group"
        ]
    ].copy().reset_index(drop=True)

    metadata["outer_fold"] = OUTER
    metadata["crossfit_fold"] = CROSSFIT

    gold_frames.append(
        pd.concat(
            [
                metadata.copy(),

                pd.DataFrame(
                    gold,
                    columns=[
                        f"gold__{target}"
                        for target in TARGETS
                    ]
                )
            ],
            axis=1
        )
    )

    for config, (condition, threshold) in (
        configurations.items()
    ):

        probabilities = final_probabilities[
            condition
        ]

        prediction = (
            probabilities >= threshold
        ).astype(int)

        row = evaluate(
            gold,
            prediction
        )

        row.update({
            "outer_fold": OUTER,
            "crossfit_fold": CROSSFIT,
            "configuration": config,
            "weighting": condition,
            "selected_C": SELECTED_C,
            "threshold": threshold
        })

        split_results.append(row)

        model = final_models[condition]

        prevalence = model.profile[
            "training_prevalence"
        ].to_numpy(dtype=float)

        trainable = model.trainable.astype(int)

        yc = gold[:, 9:]
        pc = prediction[:, 9:]

        for band, mask in prevalence_bands(
            prevalence[9:]
        ):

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
                "outer_fold": OUTER,
                "crossfit_fold": CROSSFIT,
                "configuration": config,
                "prevalence_band": band,
                "gold_assignments": gold_count,
                "true_positives": tp,
                "omissions": gold_count - tp,
                "recall": (
                    tp / gold_count
                    if gold_count else np.nan
                )
            })

        frame = metadata.copy()

        frame["configuration"] = config
        frame["weighting"] = condition
        frame["threshold"] = threshold
        frame["selected_C"] = SELECTED_C

        support_matrix = np.tile(
            trainable,
            (holdout.size, 1)
        )

        prevalence_matrix = np.tile(
            prevalence,
            (holdout.size, 1)
        )

        frame = pd.concat(
            [
                frame,

                pd.DataFrame(
                    probabilities,
                    columns=[
                        f"prob__{target}"
                        for target in TARGETS
                    ]
                ),

                pd.DataFrame(
                    prediction,
                    columns=[
                        f"pred__{target}"
                        for target in TARGETS
                    ]
                ),

                pd.DataFrame(
                    support_matrix,
                    columns=[
                        f"trainable__{target}"
                        for target in TARGETS
                    ]
                ),

                pd.DataFrame(
                    prevalence_matrix,
                    columns=[
                        f"prevalence__{target}"
                        for target in TARGETS
                    ]
                )
            ],

            axis=1
        )

        frame["prediction_role"] = (
            "DEVELOPMENT_ROBUSTNESS_OOF"
        )

        frame[
            "primary_integration_eligible"
        ] = False

        frame[
            "confirmatory_evaluation_eligible"
        ] = False

        prediction_frames.append(frame)

    print(
        f"Outer {OUTER} / Crossfit {CROSSFIT}"
        f" | Fits={split_fit_count}"
        f" | B02 diff={difference:.2e}"
        f" | Thresholds="
        f"{selected_thresholds['UNWEIGHTED']}/"
        f"{selected_thresholds['BALANCED']}"
    )

    runtime_guard()

    # Crossfit models are temporary.
    # This phase retains prediction and training profiles.

    del final_models
    del final_probabilities


# ============================================================
# 9. COMPLETE OOF VALIDATION
# ============================================================

predictions = pd.concat(
    prediction_frames,
    ignore_index=True
)

gold = pd.concat(
    gold_frames,
    ignore_index=True
)

split_results = pd.DataFrame(
    split_results
)

reproduction = pd.DataFrame(
    reproduction_rows
)

threshold_choices = pd.DataFrame(
    threshold_choices
)

prevalence_results = pd.DataFrame(
    prevalence_rows
)

check(
    "Exact full training fit count",
    FIT_COUNT == planned_fits
    and FIT_COUNT <= MAX_FITS
)

check(
    "Every B02 crossfit reproduced",
    len(reproduction) == 9
    and reproduction["reproduced"].all()
)

check(
    "Complete robustness prediction population",
    len(predictions) == 10292
)

check(
    "Unique robustness OOF slots",
    not predictions.duplicated(
        [
            "outer_fold",
            "configuration",
            "requirementID"
        ]
    ).any()
)

check(
    "Complete separate gold supervision",
    len(gold) == 2573
    and not gold.duplicated(
        ["outer_fold", "requirementID"]
    ).any()
)

check(
    "No gold target fields in operational predictions",
    not any(
        column.startswith("gold__")
        for column in predictions.columns
    )
)

check(
    "Robustness predictions remain isolated",
    not predictions[
        "primary_integration_eligible"
    ].any()
    and not predictions[
        "confirmatory_evaluation_eligible"
    ].any()
)

check(
    "36 matched crossfit profiles",
    len(split_results) == 36
)

check(
    "18 independently selected thresholds",
    len(threshold_choices) == 18
)

slot_keys = [
    "outer_fold",
    "crossfit_fold",
    "requirementID"
]

expected_slots = set(
    slots[slot_keys].itertuples(
        index=False,
        name=None
    )
)

for config in [
    "B02", "R-B01", "R-B02", "R-B03"
]:

    subset = predictions[
        predictions["configuration"].eq(config)
    ]

    check(
        f"{config}: complete frozen-slot alignment",
        len(subset) == 2573
        and set(
            subset[slot_keys].itertuples(
                index=False,
                name=None
            )
        ) == expected_slots
    )


# ============================================================
# 10. REPRODUCE HISTORICAL PILOT
# ============================================================

old_pilot = pd.read_csv(
    verified_file(
        P / "03C_traditional_pilot_predictions.csv"
    ),
    dtype={"requirementID": str}
)

new_pilot = predictions.loc[
    predictions["outer_fold"].eq(1)
    & predictions["crossfit_fold"].eq(1)
].copy()

pilot_keys = [
    "configuration",
    "requirementID"
]

old_pilot = old_pilot.set_index(
    pilot_keys
).sort_index()

new_pilot = new_pilot.set_index(
    pilot_keys
).sort_index()

check(
    "Historical pilot population reproduced",
    old_pilot.index.equals(new_pilot.index)
    and len(new_pilot) == 1040
)

probability_columns = [
    f"prob__{target}"
    for target in TARGETS
]

prediction_columns = [
    f"pred__{target}"
    for target in TARGETS
]

pilot_difference = float(
    np.abs(
        old_pilot[
            probability_columns
        ].to_numpy(dtype=float)

        - new_pilot[
            probability_columns
        ].to_numpy(dtype=float)

    ).max()
)

check(
    "Historical pilot probabilities reproduced",
    pilot_difference <= 1e-10
)

check(
    "Historical pilot predictions reproduced",
    np.array_equal(
        old_pilot[
            prediction_columns
        ].to_numpy(dtype=int),

        new_pilot[
            prediction_columns
        ].to_numpy(dtype=int)
    )
)

check(
    "Historical pilot thresholds reproduced",
    np.allclose(
        old_pilot["threshold"],
        new_pilot["threshold"],
        atol=1e-12,
        rtol=0
    )
)


# ============================================================
# 11. OUTER DEVELOPMENT FOLD EVALUATION
# ============================================================

gold_columns = [
    f"gold__{target}"
    for target in TARGETS
]

aligned = predictions.merge(
    gold[
        slot_keys + gold_columns
    ],
    on=slot_keys,
    how="left",
    validate="many_to_one"
)

check(
    "Evaluation supervision correctly aligned",
    len(aligned) == 10292
    and not aligned[
        gold_columns
    ].isna().any().any()
)

fold_results = []
pooled_results = []

for (outer, config), frame in aligned.groupby(
    ["outer_fold", "configuration"],
    sort=True
):

    metrics = evaluate(
        frame[gold_columns].to_numpy(dtype=int),

        frame[prediction_columns].to_numpy(dtype=int)
    )

    metrics.update({
        "outer_fold": int(outer),
        "configuration": config
    })

    fold_results.append(metrics)

for config, frame in aligned.groupby(
    "configuration",
    sort=True
):

    metrics = evaluate(
        frame[gold_columns].to_numpy(dtype=int),

        frame[prediction_columns].to_numpy(dtype=int)
    )

    metrics["configuration"] = config

    pooled_results.append(metrics)

fold_results = pd.DataFrame(
    fold_results
)

pooled_results = pd.DataFrame(
    pooled_results
)

check(
    "Twelve outer development profiles",
    len(fold_results) == 12
)

mean_results = (
    fold_results.groupby("configuration")
    .agg(
        mean_parent_micro_f1=(
            "parent_micro_f1", "mean"
        ),

        mean_child_micro_f1=(
            "child_micro_f1", "mean"
        ),

        mean_child_macro_f1=(
            "child_macro_f1", "mean"
        ),

        mean_child_precision=(
            "child_precision", "mean"
        ),

        mean_child_recall=(
            "child_recall", "mean"
        ),

        mean_exact_set_error=(
            "child_exact_set_error_rate", "mean"
        ),

        mean_empty_child_rate=(
            "empty_child_prediction_rate", "mean"
        ),

        mean_automated_coverage=(
            "maximum_automated_coverage", "mean"
        ),

        common_automated_ceiling=(
            "maximum_automated_coverage", "min"
        ),

        feasible_80_folds=(
            "coverage_80_feasible", "sum"
        )
    )
    .reset_index()
)

mean_results = mean_results.merge(
    pooled_results[
        [
            "configuration",
            "maximum_automated_coverage"
        ]
    ].rename(
        columns={
            "maximum_automated_coverage":
                "pooled_automated_coverage"
        }
    ),
    on="configuration",
    validate="one_to_one"
)


# Reconcile inherited B02 development performance.

b02 = mean_results.loc[
    mean_results["configuration"].eq("B02")
].iloc[0]

check(
    "Original B02 child micro-F1 reproduced",
    abs(
        b02["mean_child_micro_f1"]
        - 0.22631487123469765
    ) <= 1e-10
)

check(
    "Original B02 child macro-F1 reproduced",
    abs(
        b02["mean_child_macro_f1"]
        - 0.030059006496235764
    ) <= 1e-10
)

check(
    "Original B02 automated coverage reproduced",
    abs(
        b02["pooled_automated_coverage"]
        - (976 / 2573)
    ) <= 1e-12
)


# ============================================================
# 12. MATCHED ROBUSTNESS COMPARISONS
# ============================================================

comparison_rows = []

for outer in [1, 2, 3]:

    indexed = fold_results[
        fold_results["outer_fold"].eq(outer)
    ].set_index("configuration")

    for identifier, ref_id, alt_id in COMPARISONS:

        ref = indexed.loc[ref_id]
        alt = indexed.loc[alt_id]

        comparison_rows.append({
            "outer_fold": outer,
            "comparison": identifier,
            "reference": ref_id,
            "alternative": alt_id,

            "child_micro_f1_difference":
                alt["child_micro_f1"]
                - ref["child_micro_f1"],

            "child_macro_f1_difference":
                alt["child_macro_f1"]
                - ref["child_macro_f1"],

            "recall_difference":
                alt["child_recall"]
                - ref["child_recall"],

            "precision_difference":
                alt["child_precision"]
                - ref["child_precision"],

            "automated_coverage_difference":
                alt["maximum_automated_coverage"]
                - ref["maximum_automated_coverage"],

            "exact_error_reduction":
                ref["child_exact_set_error_rate"]
                - alt["child_exact_set_error_rate"],

            "descriptive_only": True,
            "formal_inference_performed": False
        })

comparisons = pd.DataFrame(
    comparison_rows
)

check(
    "Five comparisons across three folds",
    len(comparisons) == 15
)

prevalence_pooled = (
    prevalence_results.groupby(
        [
            "configuration",
            "prevalence_band"
        ],
        as_index=False
    )[
        [
            "gold_assignments",
            "true_positives",
            "omissions"
        ]
    ].sum()
)

prevalence_pooled["recall"] = (
    prevalence_pooled["true_positives"]
    / prevalence_pooled[
        "gold_assignments"
    ].replace(0, np.nan)
)

reference_rare = prevalence_pooled[
    prevalence_pooled[
        "configuration"
    ].eq("B02")
    &
    prevalence_pooled[
        "prevalence_band"
    ].eq("GT_0_TO_1_PERCENT")
].iloc[0]

check(
    "Original rare supported omissions reproduced",
    reference_rare["omissions"] == 284
)


# ============================================================
# 13. SAVE EXPERIMENTAL OUTPUTS
# ============================================================

save_csv(
    T / "03E_actual_binary_fit_budget.csv",
    fit_budget
)

save_csv(
    T / "03E_B02_reproduction_profiles.csv",
    reproduction
)

save_csv(
    T / "03E_nested_threshold_selection.csv",
    threshold_rows
)

save_csv(
    T / "03E_selected_thresholds.csv",
    threshold_choices
)

save_csv(
    T / "03E_crossfit_classification_profiles.csv",
    split_results
)

save_csv(
    T / "03E_outer_development_profiles.csv",
    fold_results
)

save_csv(
    T / "03E_mean_fold_classification_results.csv",
    mean_results
)

save_csv(
    T / "03E_pooled_development_results.csv",
    pooled_results
)

save_csv(
    T / "03E_matched_robustness_comparisons.csv",
    comparisons
)

save_csv(
    T / "03E_prevalence_band_profiles.csv",
    prevalence_results
)

save_csv(
    T / "03E_pooled_prevalence_band_profiles.csv",
    prevalence_pooled
)

save_csv(
    T / "03E_convergence_warnings.csv",
    pd.DataFrame(
        CONVERGENCE_WARNINGS,
        columns=[
            "outer_fold",
            "crossfit_fold",
            "stage",
            "tuning_fold",
            "class_weight",
            "target"
        ]
    )
)

save_csv(
    P / "03E_traditional_robustness_oof_predictions.csv",
    predictions
)

save_csv(
    M / "03E_traditional_robustness_oof_gold.csv",
    gold
)


# ============================================================
# 14. GENERATE FIGURES
# ============================================================

order = [
    "B02", "R-B01", "R-B02", "R-B03"
]

plot_data = mean_results.set_index(
    "configuration"
).loc[order]

colors = [
    "#64748b",
    "#2563eb",
    "#0d9488",
    "#ea580c"
]

# Figure 1: Classification performance

ax = plot_data[
    [
        "mean_child_micro_f1",
        "mean_child_macro_f1"
    ]
].plot(
    kind="bar",
    figsize=(9, 5),
    color=["#2563eb", "#0d9488"],
    rot=0
)

ax.set_title(
    "Development Classification Performance"
)

ax.set_xlabel("Configuration")
ax.set_ylabel("F1 score")

ax.legend(
    ["Child micro-F1", "Child macro-F1"]
)

ax.grid(
    axis="y",
    alpha=0.25
)

save_figure(
    "03E_classification_performance.png"
)


# Figure 2: Coverage feasibility

coverage = fold_results.pivot(
    index="outer_fold",
    columns="configuration",
    values="maximum_automated_coverage"
)[order] * 100

ax = coverage.plot(
    kind="bar",
    figsize=(10, 5),
    color=colors,
    rot=0
)

ax.axhline(
    80,
    color="#b91c1c",
    linestyle="--",
    label="80% target"
)

ax.set_title(
    "Maximum Automated Coverage by Development Fold"
)

ax.set_xlabel("Outer fold")
ax.set_ylabel("Eligible requirements (%)")
ax.set_ylim(0, 105)

ax.legend()
ax.grid(axis="y", alpha=0.25)

save_figure(
    "03E_automated_coverage_feasibility.png"
)


# Figure 3: Rare-label recall

bands = [
    "ABSENT",
    "GT_0_TO_1_PERCENT",
    "GT_1_TO_5_PERCENT",
    "GT_5_TO_10_PERCENT",
    "GT_10_PERCENT"
]

rare_plot = prevalence_pooled.pivot(
    index="prevalence_band",
    columns="configuration",
    values="recall"
).reindex(bands)[order]

rare_plot.index = [
    "Absent",
    "0-1%",
    "1-5%",
    "5-10%",
    ">10%"
]

ax = rare_plot.plot(
    kind="bar",
    figsize=(10, 5),
    color=colors,
    rot=0
)

ax.set_title(
    "Child Recall by Training Label Prevalence"
)

ax.set_xlabel("Training prevalence")
ax.set_ylabel("Recall")
ax.set_ylim(0, 1)

ax.grid(axis="y", alpha=0.25)

save_figure(
    "03E_rare_label_recall.png"
)


# Figure 4: Selected thresholds across splits

threshold_plot = threshold_choices.copy()

threshold_plot["partition"] = (
    threshold_plot["outer_fold"].astype(str)
    + "/"
    + threshold_plot["crossfit_fold"].astype(str)
)

threshold_plot = threshold_plot.pivot(
    index="partition",
    columns="weighting",
    values="selected_threshold"
)

ax = threshold_plot[
    ["UNWEIGHTED", "BALANCED"]
].plot(
    kind="bar",
    figsize=(10, 5),
    color=["#2563eb", "#ea580c"],
    rot=0
)

ax.axhline(
    0.5,
    color="#64748b",
    linestyle="--",
    label="Original threshold"
)

ax.set_title(
    "Nested Threshold Selection Across Crossfit Splits"
)

ax.set_xlabel("Outer fold / Crossfit fold")
ax.set_ylabel("Selected threshold")
ax.set_ylim(0, 1)

ax.legend()
ax.grid(axis="y", alpha=0.25)

save_figure(
    "03E_nested_selected_thresholds.png"
)


# ============================================================
# 15. FINAL ARTIFACT PRESERVATION
# ============================================================

for relative, expected in VERIFIED.items():

    check(
        f"Inherited artifact preserved: {relative}",
        sha256(ROOT / relative) == expected
    )

for relative, expected in inventory.items():

    check(
        f"Frozen artifact preserved: {relative}",
        sha256(FREEZE / relative) == expected
    )

check(
    "Frozen release manifest preserved",
    sha256(release_path) == release_hash
)

check(
    "Four robustness figures generated",
    sum(
        path.suffix == ".png"
        for path in SAVED
    ) == 4
)

runtime_guard()

save_csv(
    T / "03E_validation_checks.csv",
    CHECKS
)

elapsed = time.monotonic() - START

maximum_difference = float(
    reproduction[
        "maximum_probability_difference"
    ].max()
)


# ============================================================
# 16. FINAL REPORT
# ============================================================

display = mean_results[
    [
        "configuration",
        "mean_child_micro_f1",
        "mean_child_macro_f1",
        "mean_child_recall",
        "mean_empty_child_rate",
        "pooled_automated_coverage",
        "common_automated_ceiling",
        "feasible_80_folds"
    ]
].copy()

report = f"""
========================================================================
03E | FINAL FULL TRADITIONAL ROBUSTNESS SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Crossfit partitions          : 9
Nested tuning partitions     : 27
Classifier configurations    : 4
Planned binary model fits    : {planned_fits}
Executed binary model fits   : {FIT_COUNT}
Approved fit ceiling         : {MAX_FITS}
Prediction rows              : {len(predictions)}
Original B02 reproductions   : 9/9
Maximum B02 difference       : {maximum_difference:.3e}
Historical pilot difference  : {pilot_difference:.3e}
Selected thresholds          : {len(threshold_choices)}
Matched fold comparisons     : {len(comparisons)}
Convergence warnings         : {len(CONVERGENCE_WARNINGS)}
Figures generated            : 4
Runtime seconds              : {elapsed:.2f}
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

DEVELOPMENT ROBUSTNESS RESULTS
{display.round(5).to_string(index=False)}

RESEARCH STATUS
Full traditional robustness   : COMPLETED
B02 reproduction              : PASS
Historical pilot reproduction : PASS
Nested threshold selection    : COMPLETED
Primary classifier            : B02 PRESERVED
Primary threshold             : 0.5 PRESERVED
Primary coverage target       : 80% PRESERVED
Downstream integration        : PENDING
Transformer training          : BLOCKED
Primary hypotheses H1/H2/H3    : UNTESTED
Independent evaluation        : NOT PERFORMED
Formal hypothesis testing     : BLOCKED
Reserved calibration access   : BLOCKED
Outer test access              : BLOCKED
Frozen artifacts modified      : NO
"""

report_path = (
    R / "03E_full_traditional_robustness_report.txt"
)

report_path.write_text(report)

SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 8,
    "script": "03E",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "research_role": "EXPLORATORY_ROBUSTNESS",

    "full_traditional_robustness_completed": True,
    "all_validation_checks_passed": True,

    "frozen_release_manifest_sha256": release_hash,
    "frozen_artifacts_verified": 422,

    "verified_inherited_artifacts": len(VERIFIED),

    "crossfit_partitions": 9,
    "nested_tuning_partitions": 27,

    "classifier_configurations": order,
    "prediction_rows": len(predictions),

    "planned_binary_fits": planned_fits,
    "executed_binary_fits": FIT_COUNT,

    "approved_binary_fit_ceiling": MAX_FITS,

    "B02_reference_reproduced": True,

    "maximum_B02_probability_difference":
        maximum_difference,

    "historical_pilot_reproduced": True,
    "historical_pilot_probability_difference":
        pilot_difference,

    "threshold_selection_completed": True,
    "crossfit_holdout_used_for_threshold_selection": False,

    "convergence_warnings": len(
        CONVERGENCE_WARNINGS
    ),

    "runtime_seconds": elapsed,
    "approved_runtime_seconds": MAX_RUNTIME,

    "figures_generated": 4,

    "primary_classifier_changed": False,
    "primary_threshold_changed": False,
    "primary_coverage_target_changed": False,

    "primary_prediction_integration_performed": False,
    "downstream_estimator_training_performed": False,

    "transformer_training_performed": False,

    "independent_outer_test_evaluation_performed": False,
    "reserved_calibration_accessed": False,
    "outer_test_accessed": False,

    "empirical_hypotheses_tested": False,
    "frozen_artifacts_modified": False,

    "validation_checks": len(CHECKS),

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
    MANIFEST_PATH,
    manifest
)

signal.setitimer(
    signal.ITIMER_REAL,
    0
)

print(report)

print("=" * 72)
print("03E | FULL TRADITIONAL ROBUSTNESS COMPLETED")
print("=" * 72)
