from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter
from math import ceil

import hashlib
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# 05C | COVERAGE-AWARE CLASSIFICATION EVALUATION
# ============================================================

ROOT = Path.cwd()

WORK = ROOT / "experiments/research_extension"
IND = ROOT / "experiments/independent_evaluation"

T = WORK / "outputs/tables"
V = WORK / "outputs/validated"
F = WORK / "outputs/figures"
R = WORK / "outputs/reports"

for directory in [T, V, F, R]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

CONFIGURATIONS = [
    "B02",
    "R-B01",
    "R-B02",
    "R-B03"
]

FOLDS = {
    1: 562,
    2: 507,
    3: 657
}

META = [
    "outer_fold",
    "requirementID",
    "projectID",
    "leakage_group"
]

PRIMARY_COVERAGE = 0.8

REPLICATES = 10000
SEED = 2026

CHECKS = []
SOURCES = {}
SAVED = []

START = perf_counter()

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("05C | COVERAGE-AWARE CLASSIFICATION EVALUATION")
print("=" * 72)


# ============================================================
# 1. Integrity utilities
# ============================================================

def sha256(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


def resolve(path):

    path = Path(path)

    if not path.is_absolute():
        path = ROOT / path

    return path.resolve()


def relative(path):

    return str(
        Path(path).resolve().relative_to(ROOT.resolve())
    )


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed
    })

    if not passed:
        raise RuntimeError(name)


def read_json(path):

    return json.loads(
        Path(path).read_text()
    )


def read_csv(path, **kwargs):

    return pd.read_csv(
        path,
        dtype={
            "requirementID": str,
            "projectID": str,
            "leakage_group": str
        },
        **kwargs
    )


def register(path):

    path = resolve(path)

    check(
        f"Source exists: {relative(path)}",
        path.is_file()
    )

    SOURCES[relative(path)] = sha256(path)

    return path


def save_csv(path, frame):

    frame.to_csv(
        path,
        index=False
    )

    SAVED.append(path)


def save_json(path, document):

    path.write_text(
        json.dumps(document, indent=2) + "\n"
    )

    SAVED.append(path)


def save_figure(fig, name):

    for extension in ["png", "pdf"]:

        path = F / f"{name}.{extension}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight"
        )

        SAVED.append(path)

    plt.close(fig)


def inventory_from(document):

    inventory = {}

    def walk(value):

        if isinstance(value, dict):

            if (
                isinstance(value.get("path"), str)
                and isinstance(value.get("sha256"), str)
            ):

                inventory[
                    resolve(value["path"])
                ] = value["sha256"]

            for key, item in value.items():

                if (
                    isinstance(item, str)
                    and len(item) == 64
                    and key.startswith(
                        ("experiments/", "dataset/", "/")
                    )
                ):

                    inventory[resolve(key)] = item

                elif isinstance(item, (dict, list)):

                    walk(item)

        elif isinstance(value, list):

            for item in value:
                walk(item)

    walk(document)

    return inventory


def verify_manifest(path, expected):

    register(path)

    check(
        f"Manifest checksum: {path.name}",
        sha256(path) == expected
    )

    document = read_json(path)

    inventory = inventory_from(
        document
    )

    check(
        f"Manifest inventory: {path.name}",
        len(inventory) > 0
    )

    for artifact, digest in inventory.items():

        check(
            f"Artifact verified: {relative(artifact)}",
            artifact.is_file()
            and sha256(artifact) == digest
        )

    return document, inventory


def verified_source(path, inventories):

    path = resolve(path)

    expected = {
        inventory[path]
        for inventory in inventories
        if path in inventory
    }

    check(
        f"Registered artifact: {relative(path)}",
        len(expected) == 1
    )

    check(
        f"Registered checksum: {relative(path)}",
        path.is_file()
        and sha256(path) == next(iter(expected))
    )

    return register(path)


def binary_values(frame, columns, name):

    values = frame[
        columns
    ].to_numpy(dtype=float)

    check(
        f"{name}: binary values",
        np.isin(values, [0, 1]).all()
    )

    return values.astype(int)


def ratio(numerator, denominator):

    if denominator == 0:
        return np.nan

    return float(
        numerator / denominator
    )


# ============================================================
# 2. Verify original research and new prediction locks
# ============================================================

closure, closure_inventory = verify_manifest(
    IND / "outputs/validated/"
    "phase10_06_scientific_closure_manifest.json",
    "2968afebc1fc318c4548d101d42b08ccb"
    "3bdffc7a6bae5338d262a3a16699e12"
)

previous, previous_inventory = verify_manifest(
    V / "05B_final_classifier_refit_manifest.json",
    "999acf31a634db1c40aa06037bbab6b563"
    "47c9144513d675db6c23dd952f43b4"
)

lock, lock_inventory = verify_manifest(
    V / "05B_classifier_prediction_lock.json",
    "bb19fdb9d578b15f7baf0ea2959264f312"
    "f9bb774763958c5148eebd98e08188"
)

outcome_manifest, outcome_inventory = verify_manifest(
    IND / "outputs/validated/"
    "phase10_outer_test_outcome_manifest.json",
    "8d3c22852df6bc20e9a4c7aa4f54bd84c"
    "3a67024c0df1364170f166d4a557f61"
)

inventories = [
    closure_inventory,
    previous_inventory,
    lock_inventory,
    outcome_inventory
]

check(
    "New classification predictions locked",
    lock["status"] == "PREDICTIONS_LOCKED"
    and lock["gold_outcomes_loaded"] is False
)

check(
    "Original prediction lock population",
    lock["prediction_records"] == 6904
    and lock["heldout_requirements"] == 1726
    and lock["classifier_configurations"] == 4
)

check(
    "All three original B02 models reproduced",
    previous["original_B02_reproductions"] == 3
    and previous["maximum_B02_probability_difference"]
    <= 1e-10
)

check(
    "Prediction stage excluded outcome evaluation",
    previous["heldout_performance_evaluated"] is False
    and previous["gold_outcomes_loaded"] is False
)

configuration_path = (
    T / "05A_final_classifier_configuration_register.csv"
)

verified_source(
    configuration_path,
    inventories
)

configuration_register = read_csv(
    configuration_path
)

check(
    "Locked threshold register unchanged",
    sha256(configuration_path)
    == lock["threshold_register_sha256"]
)

print("Original research integrity: PASS")
print("Alternative prediction lock integrity: PASS")


# ============================================================
# 3. Recover matched held-out predictions and gold outcomes
# ============================================================

frames = []

parent_names = None
child_names = None

for fold, expected in FOLDS.items():

    prediction_path = (
        WORK
        / "outputs/predictions/coverage_aware"
        / f"05B_classifier_predictions_outer_{fold:02d}.csv"
    )

    outcome_path = (
        IND
        / "outputs/validated/outer_test"
        / f"test_outer_{fold:02d}_evaluation_supervision.csv"
    )

    verified_source(
        prediction_path,
        [lock_inventory]
    )

    verified_source(
        outcome_path,
        [outcome_inventory]
    )

    predictions = read_csv(
        prediction_path
    )

    outcomes = read_csv(
        outcome_path
    )

    check(
        f"Fold {fold}: complete prediction population",
        len(predictions) == expected * 4
        and len(outcomes) == expected
    )

    check(
        f"Fold {fold}: held-out role",
        predictions["role"].eq("test").all()
        and outcomes["role"].eq("test").all()
    )

    check(
        f"Fold {fold}: correct fold identity",
        predictions["outer_fold"].eq(fold).all()
        and outcomes["outer_fold"].eq(fold).all()
    )

    check(
        f"Fold {fold}: unique prediction identities",
        not predictions.duplicated(
            [
                "configuration",
                "requirementID"
            ]
        ).any()
        and outcomes["requirementID"].is_unique
    )

    current_parent_names = [
        column.removeprefix("pred__")
        for column in predictions.columns
        if column.startswith("pred__parent__")
    ]

    current_child_names = [
        column.removeprefix("pred__")
        for column in predictions.columns
        if column.startswith("pred__child__")
    ]

    check(
        f"Fold {fold}: hierarchical dimensions",
        len(current_parent_names) == 9
        and len(current_child_names) == 40
    )

    if parent_names is None:

        parent_names = current_parent_names
        child_names = current_child_names

    check(
        f"Fold {fold}: target order preserved",
        current_parent_names == parent_names
        and current_child_names == child_names
    )

    target_names = parent_names + child_names

    pred_columns = [
        f"pred__{name}"
        for name in target_names
    ]

    gold_columns = [
        f"gold__{name}"
        for name in target_names
    ]

    prevalence_columns = [
        f"prevalence__{name}"
        for name in target_names
    ]

    trainable_columns = [
        f"trainable__{name}"
        for name in target_names
    ]

    reference = outcomes.set_index(
        "requirementID",
        drop=False
    )

    for configuration in CONFIGURATIONS:

        frame = predictions.loc[
            predictions["configuration"].eq(
                configuration
            )
        ].reset_index(drop=True)

        check(
            f"Fold {fold}/{configuration}: record count",
            len(frame) == expected
            and frame["requirementID"].is_unique
            and set(frame["requirementID"])
            == set(outcomes["requirementID"])
        )

        aligned = reference.loc[
            frame["requirementID"].tolist()
        ].reset_index(drop=True)

        check(
            f"Fold {fold}/{configuration}: exact metadata alignment",
            frame[META].equals(
                aligned[META]
            )
        )

        selected = configuration_register.loc[
            configuration_register[
                "outer_fold"
            ].eq(fold)
            & configuration_register[
                "configuration"
            ].eq(configuration)
        ]

        check(
            f"Fold {fold}/{configuration}: finalized threshold enforced",
            len(selected) == 1
            and frame[
                "classification_threshold"
            ].eq(
                selected[
                    "classification_threshold"
                ].iloc[0]
            ).all()
        )

        check(
            f"Fold {fold}/{configuration}: finalized weighting enforced",
            frame["weighting"].eq(
                selected["weighting"].iloc[0]
            ).all()
        )

        y = binary_values(
            aligned,
            gold_columns,
            f"{configuration}/fold {fold}/gold"
        )

        pred = binary_values(
            frame,
            pred_columns,
            f"{configuration}/fold {fold}/predictions"
        )

        check(
            f"Fold {fold}: every primary requirement has a gold child",
            (y[:, 9:].sum(axis=1) >= 1).all()
        )

        prevalence = frame[
            prevalence_columns
        ].to_numpy(dtype=float)

        trainable = binary_values(
            frame,
            trainable_columns,
            f"{configuration}/fold {fold}/trainability"
        )

        check(
            f"Fold {fold}/{configuration}: valid training support",
            np.isfinite(prevalence).all()
            and (
                (prevalence >= 0)
                & (prevalence <= 1)
            ).all()
            and np.array_equal(
                trainable.astype(bool),
                (prevalence > 0)
                & (prevalence < 1)
            )
        )

        child_prediction = pred[:, 9:]
        child_gold = y[:, 9:]

        fine_eligible = (
            child_prediction.sum(axis=1) > 0
        )

        # Original hierarchical candidate semantics:
        # a parent candidate exists when either a parent
        # or a child category is predicted.

        parent_eligible = (
            pred.sum(axis=1) > 0
        )

        automated_eligible = (
            fine_eligible | parent_eligible
        )

        exact = (
            child_prediction == child_gold
        ).all(axis=1)

        absent_gold = (
            (child_gold == 1)
            & (prevalence[:, 9:] == 0)
        ).any(axis=1)

        if configuration == "B02":

            check(
                f"Fold {fold}: original B02 binary predictions",
                np.array_equal(
                    pred,
                    aligned[pred_columns].to_numpy(dtype=int)
                )
            )

            check(
                f"Fold {fold}: original error target reproduction",
                np.array_equal(
                    (~exact).astype(int),
                    aligned[
                        "child_exact_set_error"
                    ].to_numpy(dtype=int)
                )
            )

            check(
                f"Fold {fold}: original fine eligibility",
                np.array_equal(
                    fine_eligible,
                    aligned[
                        "fine_eligible"
                    ].to_numpy(dtype=bool)
                )
            )

            check(
                f"Fold {fold}: original parent eligibility",
                np.array_equal(
                    parent_eligible,
                    aligned[
                        "parent_eligible"
                    ].to_numpy(dtype=bool)
                )
            )

            check(
                f"Fold {fold}: original automation eligibility",
                np.array_equal(
                    automated_eligible,
                    aligned[
                        "automated_eligible"
                    ].to_numpy(dtype=bool)
                )
            )

            check(
                f"Fold {fold}: original absent-label support",
                np.array_equal(
                    absent_gold.astype(int),
                    aligned[
                        "any_training_absent_gold_label"
                    ].to_numpy(dtype=int)
                )
            )

        derived = pd.DataFrame({
            "empty_child_prediction": ~fine_eligible,
            "child_exact_match": exact,
            "child_exact_set_error": (
                ~exact
            ).astype(int),
            "fine_eligible": fine_eligible,
            "parent_eligible": parent_eligible,
            "automated_eligible": automated_eligible,
            "any_training_absent_gold_label": absent_gold,
            "gold_child_cardinality": (
                child_gold.sum(axis=1)
            ),
            "predicted_child_cardinality": (
                child_prediction.sum(axis=1)
            )
        })

        frame = pd.concat(
            [
                frame,
                aligned[gold_columns],
                derived
            ],
            axis=1
        )

        frames.append(frame)

    print(
        f"Outer fold {fold} | "
        "Prediction lock=PASS | "
        "Gold alignment=PASS | "
        "Original eligibility reproduction=PASS"
    )

data = pd.concat(
    frames,
    ignore_index=True
)

check(
    "Complete evaluated prediction records",
    len(data) == 6904
)

check(
    "Unique configuration-requirement identities",
    not data.duplicated(
        ["configuration", "requirementID"]
    ).any()
)

B02 = data.loc[
    data["configuration"].eq("B02")
]

check(
    "Original child exact-set errors",
    B02["child_exact_set_error"].sum() == 1393
)

check(
    "Original empty-child predictions",
    B02["empty_child_prediction"].sum() == 1265
)

check(
    "Original automation eligibility",
    B02["automated_eligible"].sum() == 748
)

check(
    "Original fine eligibility",
    B02["fine_eligible"].sum() == 461
)

check(
    "Original leakage components",
    B02["leakage_group"].nunique() == 75
)


# ============================================================
# 4. Hierarchical classification metrics
# ============================================================

def evaluate_level(frame, names):

    y = frame[
        [f"gold__{name}" for name in names]
    ].to_numpy(dtype=int)

    p = frame[
        [f"pred__{name}" for name in names]
    ].to_numpy(dtype=int)

    return {
        "micro_precision": precision_score(
            y, p,
            average="micro",
            zero_division=0
        ),
        "micro_recall": recall_score(
            y, p,
            average="micro",
            zero_division=0
        ),
        "micro_f1": f1_score(
            y, p,
            average="micro",
            zero_division=0
        ),
        "macro_precision": precision_score(
            y, p,
            average="macro",
            zero_division=0
        ),
        "macro_recall": recall_score(
            y, p,
            average="macro",
            zero_division=0
        ),
        "macro_f1": f1_score(
            y, p,
            average="macro",
            zero_division=0
        ),
        "exact_set_accuracy": float(
            (y == p).all(axis=1).mean()
        ),
        "empty_prediction_rate": float(
            (p.sum(axis=1) == 0).mean()
        ),
        "mean_predicted_cardinality": float(
            p.sum(axis=1).mean()
        ),
        "mean_gold_cardinality": float(
            y.sum(axis=1).mean()
        )
    }


classification_rows = []
coverage_rows = []
support_rows = []

for configuration in CONFIGURATIONS:

    config_data = data.loc[
        data["configuration"].eq(configuration)
    ]

    scopes = {
        "POOLED": config_data
    }

    for fold in FOLDS:

        scopes[f"FOLD_{fold}"] = config_data.loc[
            config_data["outer_fold"].eq(fold)
        ]

    for scope, frame in scopes.items():

        for level, names in [
            ("PARENT", parent_names),
            ("CHILD", child_names)
        ]:

            classification_rows.append({
                "configuration": configuration,
                "scope": scope,
                "level": level,
                "records": len(frame),
                **evaluate_level(
                    frame,
                    names
                )
            })

        n = len(frame)

        required = ceil(
            n * PRIMARY_COVERAGE
        )

        fine_count = int(
            frame["fine_eligible"].sum()
        )

        parent_count = int(
            frame["parent_eligible"].sum()
        )

        automated_count = int(
            frame["automated_eligible"].sum()
        )

        coverage_rows.append({
            "configuration": configuration,
            "scope": scope,
            "records": n,
            "fine_eligible": fine_count,
            "parent_eligible": parent_count,
            "automated_eligible": automated_count,
            "fine_coverage_ceiling": fine_count / n,
            "automated_coverage_ceiling": (
                automated_count / n
            ),
            "required_80_percent_records": required,
            "coverage_80_feasible": (
                automated_count >= required
            ),
            "coverage_shortfall_records": max(
                0,
                required - automated_count
            )
        })

        for name, mask in [
            (
                "ALL_GOLD_LABELS_SUPPORTED",
                ~frame["any_training_absent_gold_label"]
            ),
            (
                "TRAINING_ABSENT_LABEL_PRESENT",
                frame["any_training_absent_gold_label"]
            )
        ]:

            subset = frame.loc[mask]

            support_rows.append({
                "configuration": configuration,
                "scope": scope,
                "support_group": name,
                "records": len(subset),
                "classification_errors": int(
                    subset["child_exact_set_error"].sum()
                ),
                "error_rate": (
                    float(
                        subset[
                            "child_exact_set_error"
                        ].mean()
                    )
                    if len(subset)
                    else np.nan
                ),
                "empty_prediction_rate": (
                    float(
                        subset[
                            "empty_child_prediction"
                        ].mean()
                    )
                    if len(subset)
                    else np.nan
                )
            })

classification = pd.DataFrame(
    classification_rows
)

coverage = pd.DataFrame(
    coverage_rows
)

support = pd.DataFrame(
    support_rows
)

pooled_child = classification.loc[
    classification["scope"].eq("POOLED")
    & classification["level"].eq("CHILD")
].set_index("configuration")

check(
    "Original pooled B02 child micro F1 reproduced",
    np.isclose(
        pooled_child.loc["B02", "micro_f1"],
        0.293677,
        atol=5e-7,
        rtol=0
    )
)

check(
    "Original pooled B02 child macro F1 reproduced",
    np.isclose(
        pooled_child.loc["B02", "macro_f1"],
        0.059220,
        atol=5e-7,
        rtol=0
    )
)


# ============================================================
# 5. Fold-common coverage feasibility
# ============================================================

coverage_summary = []

for configuration in CONFIGURATIONS:

    pooled = coverage.loc[
        coverage["configuration"].eq(configuration)
        & coverage["scope"].eq("POOLED")
    ].iloc[0]

    folds = coverage.loc[
        coverage["configuration"].eq(configuration)
        & coverage["scope"].str.startswith("FOLD_")
    ]

    check(
        f"{configuration}: three coverage fold profiles",
        len(folds) == 3
    )

    coverage_summary.append({
        "configuration": configuration,
        "records": int(pooled["records"]),
        "automated_eligible": int(
            pooled["automated_eligible"]
        ),
        "pooled_maximum_coverage": float(
            pooled["automated_coverage_ceiling"]
        ),
        "common_coverage_ceiling": float(
            folds[
                "automated_coverage_ceiling"
            ].min()
        ),
        "feasible_80_folds": int(
            folds["coverage_80_feasible"].sum()
        ),
        "coverage_80_feasible_all_folds": bool(
            folds["coverage_80_feasible"].all()
        )
    })

coverage_summary = pd.DataFrame(
    coverage_summary
)


# ============================================================
# 6. Rare-label and omission analysis
# ============================================================

label_profiles = []
rarity_profiles = []

bands = [
    "ABSENT",
    "0-1%",
    "1-5%",
    "5-10%",
    ">10%"
]

for configuration in CONFIGURATIONS:

    frame = data.loc[
        data["configuration"].eq(configuration)
    ]

    y = frame[
        [f"gold__{name}" for name in child_names]
    ].to_numpy(dtype=int)

    p = frame[
        [f"pred__{name}" for name in child_names]
    ].to_numpy(dtype=int)

    prevalence = frame[
        [f"prevalence__{name}" for name in child_names]
    ].to_numpy(dtype=float)

    for j, name in enumerate(child_names):

        tp = int(
            ((y[:, j] == 1) & (p[:, j] == 1)).sum()
        )

        fp = int(
            ((y[:, j] == 0) & (p[:, j] == 1)).sum()
        )

        fn = int(
            ((y[:, j] == 1) & (p[:, j] == 0)).sum()
        )

        label_profiles.append({
            "configuration": configuration,
            "child_label": name.removeprefix("child__"),
            "gold_support": tp + fn,
            "predicted_support": tp + fp,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn),
            "f1": ratio(
                2 * tp,
                2 * tp + fp + fn
            )
        })

    band_masks = {
        "ABSENT": prevalence == 0,
        "0-1%": (
            (prevalence > 0)
            & (prevalence <= 0.01)
        ),
        "1-5%": (
            (prevalence > 0.01)
            & (prevalence <= 0.05)
        ),
        "5-10%": (
            (prevalence > 0.05)
            & (prevalence <= 0.10)
        ),
        ">10%": prevalence > 0.10
    }

    for band, mask in band_masks.items():

        support_count = int(
            ((y == 1) & mask).sum()
        )

        tp = int(
            (
                (y == 1)
                & (p == 1)
                & mask
            ).sum()
        )

        rarity_profiles.append({
            "configuration": configuration,
            "training_prevalence_band": band,
            "gold_occurrences": support_count,
            "correctly_predicted": tp,
            "missed_occurrences": support_count - tp,
            "label_recall": ratio(
                tp,
                support_count
            )
        })

label_profiles = pd.DataFrame(
    label_profiles
)

rarity_profiles = pd.DataFrame(
    rarity_profiles
)

for configuration in CONFIGURATIONS:

    part = rarity_profiles.loc[
        rarity_profiles["configuration"].eq(
            configuration
        )
    ]

    check(
        f"{configuration}: all gold occurrences accounted for",
        part["gold_occurrences"].sum() == 1939
    )

    check(
        f"{configuration}: absent-training occurrences preserved",
        part.loc[
            part["training_prevalence_band"].eq(
                "ABSENT"
            ),
            "gold_occurrences"
        ].iloc[0] == 23
    )


# ============================================================
# 7. Pooled incremental classification comparisons
# ============================================================

baseline_metrics = pooled_child.loc["B02"]

baseline_coverage = coverage_summary.set_index(
    "configuration"
).loc["B02"]

comparison_rows = []

for configuration in CONFIGURATIONS[1:]:

    current = pooled_child.loc[
        configuration
    ]

    current_coverage = coverage_summary.set_index(
        "configuration"
    ).loc[configuration]

    comparison_rows.append({
        "reference": "B02",
        "comparison": configuration,
        "child_micro_f1_gain": (
            current["micro_f1"]
            - baseline_metrics["micro_f1"]
        ),
        "child_macro_f1_gain": (
            current["macro_f1"]
            - baseline_metrics["macro_f1"]
        ),
        "child_precision_change": (
            current["micro_precision"]
            - baseline_metrics["micro_precision"]
        ),
        "child_recall_gain": (
            current["micro_recall"]
            - baseline_metrics["micro_recall"]
        ),
        "exact_set_accuracy_gain": (
            current["exact_set_accuracy"]
            - baseline_metrics["exact_set_accuracy"]
        ),
        "empty_prediction_reduction": (
            baseline_metrics["empty_prediction_rate"]
            - current["empty_prediction_rate"]
        ),
        "automation_coverage_gain": (
            current_coverage["pooled_maximum_coverage"]
            - baseline_coverage["pooled_maximum_coverage"]
        ),
        "analysis_role": "EXPLORATORY"
    })

comparisons = pd.DataFrame(
    comparison_rows
)


# ============================================================
# 8. Paired fold-stratified component bootstrap
# ============================================================

print("\nRunning paired exploratory cluster bootstrap...")

reference = B02.sort_values(
    "requirementID"
).reset_index(drop=True)

group_codes, groups = pd.factorize(
    reference["leakage_group"],
    sort=True
)

group_count = len(groups)

check(
    "Bootstrap components isolated by fold",
    reference.groupby("leakage_group")[
        "outer_fold"
    ].nunique().eq(1).all()
)

group_folds = (
    reference[
        ["leakage_group", "outer_fold"]
    ]
    .drop_duplicates()
    .set_index("leakage_group")
    .loc[groups, "outer_fold"]
    .to_numpy()
)

fold_groups = {
    fold: np.flatnonzero(group_folds == fold)
    for fold in FOLDS
}

group_sizes = np.bincount(
    group_codes,
    minlength=group_count
).astype(float)

rng = np.random.default_rng(SEED)

bootstrap_weights = np.zeros(
    (REPLICATES, group_count),
    dtype=int
)

for fold, available in fold_groups.items():

    bootstrap_weights[:, available] = rng.multinomial(
        len(available),
        np.full(
            len(available),
            1 / len(available)
        ),
        size=REPLICATES
    )

bootstrap_n = bootstrap_weights @ group_sizes

check(
    "All bootstrap populations nonempty",
    (bootstrap_n > 0).all()
)


def grouped_sum(values):

    values = np.asarray(
        values,
        dtype=float
    )

    if values.ndim == 1:

        return np.bincount(
            group_codes,
            weights=values,
            minlength=group_count
        )

    result = np.zeros(
        (group_count, values.shape[1]),
        dtype=float
    )

    np.add.at(
        result,
        group_codes,
        values
    )

    return result


def divide_zero(numerator, denominator):

    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(
            numerator,
            dtype=float
        ),
        where=denominator > 0
    )


bootstrap_metrics = {}

for configuration in CONFIGURATIONS:

    frame = data.loc[
        data["configuration"].eq(configuration)
    ].sort_values(
        "requirementID"
    ).reset_index(drop=True)

    check(
        f"{configuration}: matched bootstrap identities",
        frame[META].equals(
            reference[META]
        )
    )

    y = frame[
        [f"gold__{name}" for name in child_names]
    ].to_numpy(dtype=int)

    p = frame[
        [f"pred__{name}" for name in child_names]
    ].to_numpy(dtype=int)

    check(
        f"{configuration}: matched gold classification targets",
        np.array_equal(
            y,
            reference[
                [f"gold__{name}" for name in child_names]
            ].to_numpy(dtype=int)
        )
    )

    tp = grouped_sum(
        (y == 1) & (p == 1)
    )

    fp = grouped_sum(
        (y == 0) & (p == 1)
    )

    fn = grouped_sum(
        (y == 1) & (p == 0)
    )

    tp_boot = bootstrap_weights @ tp
    fp_boot = bootstrap_weights @ fp
    fn_boot = bootstrap_weights @ fn

    total_tp = tp_boot.sum(axis=1)
    total_fp = fp_boot.sum(axis=1)
    total_fn = fn_boot.sum(axis=1)

    micro_f1 = divide_zero(
        2 * total_tp,
        2 * total_tp + total_fp + total_fn
    )

    macro_f1 = divide_zero(
        2 * tp_boot,
        2 * tp_boot + fp_boot + fn_boot
    ).mean(axis=1)

    recall = divide_zero(
        total_tp,
        total_tp + total_fn
    )

    exact = (
        bootstrap_weights
        @ grouped_sum(
            frame["child_exact_match"]
        )
    ) / bootstrap_n

    empty_reduction = (
        bootstrap_weights
        @ grouped_sum(
            ~frame["empty_child_prediction"]
        )
    ) / bootstrap_n

    automated = (
        bootstrap_weights
        @ grouped_sum(
            frame["automated_eligible"]
        )
    ) / bootstrap_n

    bootstrap_metrics[configuration] = {
        "child_micro_f1_gain": micro_f1,
        "child_macro_f1_gain": macro_f1,
        "child_recall_gain": recall,
        "exact_set_accuracy_gain": exact,
        "empty_prediction_reduction": empty_reduction,
        "automation_coverage_gain": automated
    }

    # Check grouped calculations against ordinary metrics.

    check(
        f"{configuration}: grouped micro F1 reproduced",
        np.isclose(
            2 * tp.sum()
            / (
                2 * tp.sum()
                + fp.sum()
                + fn.sum()
            ),
            pooled_child.loc[
                configuration,
                "micro_f1"
            ],
            atol=1e-12,
            rtol=0
        )
    )

    check(
        f"{configuration}: grouped macro F1 reproduced",
        np.isclose(
            divide_zero(
                2 * tp.sum(axis=0),
                2 * tp.sum(axis=0)
                + fp.sum(axis=0)
                + fn.sum(axis=0)
            ).mean(),
            pooled_child.loc[
                configuration,
                "macro_f1"
            ],
            atol=1e-12,
            rtol=0
        )
    )

    print(
        f"{configuration}: cluster bootstrap metrics completed"
    )

bootstrap_rows = []

for configuration in CONFIGURATIONS[1:]:

    point = comparisons.loc[
        comparisons["comparison"].eq(
            configuration
        )
    ].iloc[0]

    for metric in bootstrap_metrics[configuration]:

        values = (
            bootstrap_metrics[
                configuration
            ][metric]
            - bootstrap_metrics[
                "B02"
            ][metric]
        )

        valid = values[
            np.isfinite(values)
        ]

        fraction = len(valid) / REPLICATES

        available = fraction >= 0.95

        bootstrap_rows.append({
            "reference": "B02",
            "comparison": configuration,
            "metric": metric,
            "point_estimate": float(
                point[metric]
            ),
            "ci95_lower": (
                float(np.quantile(valid, 0.025))
                if available else np.nan
            ),
            "ci95_upper": (
                float(np.quantile(valid, 0.975))
                if available else np.nan
            ),
            "valid_replicates": len(valid),
            "requested_replicates": REPLICATES,
            "interval_available": available,
            "multiplicity_adjusted": False,
            "analysis_role": "EXPLORATORY"
        })

bootstrap = pd.DataFrame(
    bootstrap_rows
)


# ============================================================
# 9. Publication figures
# ============================================================

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white"
})

colors = {
    "B02": "#64748b",
    "R-B01": "#2563eb",
    "R-B02": "#059669",
    "R-B03": "#d97706"
}


# Figure 1: Child classification performance

fig, ax = plt.subplots(
    figsize=(10, 5)
)

positions = np.arange(
    len(CONFIGURATIONS)
)

width = 0.23

for offset, metric, label, color in [
    (
        -width,
        "micro_f1",
        "Micro F1",
        "#2563eb"
    ),
    (
        0,
        "macro_f1",
        "Macro F1",
        "#0f766e"
    ),
    (
        width,
        "micro_recall",
        "Micro recall",
        "#d97706"
    )
]:

    ax.bar(
        positions + offset,
        pooled_child.loc[
            CONFIGURATIONS,
            metric
        ],
        width,
        label=label,
        color=color
    )

ax.set_xticks(
    positions,
    CONFIGURATIONS
)

ax.set_ylim(0, 1.0)

ax.set_ylabel("Performance")

ax.set_title(
    "Held-out hierarchical child classification"
)

ax.legend(frameon=False)

fig.tight_layout()

save_figure(
    fig,
    "05C_01_child_classification_performance"
)


# Figure 2: Automation coverage

fig, ax = plt.subplots(
    figsize=(9, 4.8)
)

part = coverage_summary.set_index(
    "configuration"
).loc[CONFIGURATIONS]

ax.bar(
    positions - 0.17,
    part["pooled_maximum_coverage"],
    0.34,
    label="Pooled coverage ceiling",
    color="#2563eb"
)

ax.bar(
    positions + 0.17,
    part["common_coverage_ceiling"],
    0.34,
    label="Common fold coverage ceiling",
    color="#0f766e"
)

ax.axhline(
    PRIMARY_COVERAGE,
    color="#b91c1c",
    linestyle="--",
    label="80% target"
)

ax.set_xticks(
    positions,
    CONFIGURATIONS
)

ax.set_ylim(0, 1.10)

ax.set_ylabel("Maximum automated coverage")

ax.set_title(
    "Classifier-specific automation feasibility"
)

ax.legend(
    frameon=False,
    loc="upper left"
)

fig.tight_layout()

save_figure(
    fig,
    "05C_02_automation_coverage"
)


# Figure 3: Empty child predictions

fig, ax = plt.subplots(
    figsize=(8, 4.5)
)

values = pooled_child.loc[
    CONFIGURATIONS,
    "empty_prediction_rate"
].to_numpy()

bars = ax.bar(
    CONFIGURATIONS,
    values,
    color=[
        colors[name]
        for name in CONFIGURATIONS
    ]
)

for bar, value in zip(bars, values):

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.02,
        f"{value * 100:.1f}%",
        ha="center"
    )

ax.set_ylim(0, 1.05)

ax.set_ylabel("Empty child prediction rate")

ax.set_title(
    "Effect of weighting and threshold tuning"
)

fig.tight_layout()

save_figure(
    fig,
    "05C_03_empty_prediction_reduction"
)


# Figure 4: Label rarity and recall

fig, ax = plt.subplots(
    figsize=(10, 5)
)

x = np.arange(len(bands))

width = 0.19

for i, configuration in enumerate(CONFIGURATIONS):

    part = rarity_profiles.loc[
        rarity_profiles[
            "configuration"
        ].eq(configuration)
    ].set_index(
        "training_prevalence_band"
    ).loc[bands]

    ax.bar(
        x + (i - 1.5) * width,
        part["label_recall"],
        width,
        label=configuration,
        color=colors[configuration]
    )

ax.set_xticks(x, bands)

ax.set_ylim(0, 1.05)

ax.set_xlabel(
    "Gold label prevalence in outer development data"
)

ax.set_ylabel("Label occurrence recall")

ax.set_title(
    "Classification performance by training-label rarity"
)

ax.legend(frameon=False)

fig.tight_layout()

save_figure(
    fig,
    "05C_04_rare_label_recognition"
)


# ============================================================
# 10. Export evaluation results
# ============================================================

save_csv(
    T / "05C_classification_performance.csv",
    classification
)

save_csv(
    T / "05C_coverage_profiles.csv",
    coverage
)

save_csv(
    T / "05C_coverage_summary.csv",
    coverage_summary
)

save_csv(
    T / "05C_training_support_profiles.csv",
    support
)

save_csv(
    T / "05C_child_label_profiles.csv",
    label_profiles
)

save_csv(
    T / "05C_label_rarity_profiles.csv",
    rarity_profiles
)

save_csv(
    T / "05C_matched_classifier_comparisons.csv",
    comparisons
)

save_csv(
    T / "05C_classifier_bootstrap_intervals.csv",
    bootstrap
)

save_csv(
    V / "05C_evaluated_classifier_predictions.csv",
    data
)

check(
    "Expected classification profiles",
    len(classification) == 32
)

check(
    "Expected child label profiles",
    len(label_profiles) == 160
)

check(
    "Expected matched bootstrap profiles",
    len(bootstrap) == 18
)

for path, digest in SOURCES.items():

    check(
        f"Inherited source preserved: {path}",
        sha256(ROOT / path) == digest
    )

for path, digest in closure_inventory.items():

    check(
        f"Original research preserved: {relative(path)}",
        sha256(path) == digest
    )

save_csv(
    V / "05C_classification_validation_checks.csv",
    pd.DataFrame(CHECKS)
)

integrated = (
    pooled_child[
        [
            "micro_precision",
            "micro_recall",
            "micro_f1",
            "macro_f1",
            "exact_set_accuracy",
            "empty_prediction_rate"
        ]
    ].reset_index()
    .merge(
        coverage_summary,
        on="configuration",
        validate="one_to_one"
    )
)

report_path = (
    R / "05C_coverage_aware_classification_evaluation.md"
)

report_path.write_text(
    "# Phase 11.05C | Coverage-Aware Classification\n\n"
    "Exploratory held-out evaluation of four registered "
    "classifier configurations. All alternative thresholds "
    "were selected using development-only tuning partitions.\n\n"
    "## Integrated classification and coverage results\n\n"
    "```\n"
    + integrated.to_string(index=False)
    + "\n```\n\n"
    "## Matched exploratory comparisons\n\n"
    "```\n"
    + comparisons.to_string(index=False)
    + "\n```\n\n"
    "## Conditional bootstrap intervals\n\n"
    "```\n"
    + bootstrap.to_string(index=False)
    + "\n```\n\n"
    "Coverage feasibility refers to eligible candidate "
    "availability, not demonstrated low selective risk. "
    "No alternative configuration replaces the original "
    "primary classifier. Fresh independent validation is "
    "required for renewed confirmatory claims.\n"
)

SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 11,
    "script": "05C",
    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),
    "analysis_role": "EXPLORATORY",
    "heldout_requirements": 1726,
    "evaluated_prediction_records": len(data),
    "classifier_configurations": 4,
    "classification_profiles": len(classification),
    "coverage_profiles": len(coverage),
    "child_label_profiles": len(label_profiles),
    "rarity_profiles": len(rarity_profiles),
    "bootstrap_profiles": len(bootstrap),
    "bootstrap_replicates": REPLICATES,
    "bootstrap_seed": SEED,
    "leakage_components": group_count,
    "figures_generated": 4,
    "thresholds_changed_after_prediction": False,
    "additional_model_training": False,
    "original_primary_classifier_preserved": True,
    "alternative_primary_classifier_selected": False,
    "original_phase10_preserved": True,
    "frozen_artifacts_modified": False,
    "validation_checks": len(CHECKS),
    "failed_validation_checks": sum(
        not item["passed"]
        for item in CHECKS
    ),
    "execution_seconds": perf_counter() - START,
    "source_artifacts": SOURCES,
    "exported_artifacts": [
        {
            "path": relative(path),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]
}

manifest_path = (
    V / "05C_coverage_aware_evaluation_manifest.json"
)

manifest_path.write_text(
    json.dumps(
        manifest,
        indent=2
    ) + "\n"
)


# ============================================================
# 11. Final summary
# ============================================================

print("\n" + "=" * 72)
print("05C | FINAL COVERAGE-AWARE CLASSIFICATION SUMMARY")
print("=" * 72)

print("Classifier configurations       : 4")
print("Held-out requirements           : 1726")

print(
    "Evaluated prediction records   :",
    len(data)
)

print(
    "Classification profiles        :",
    len(classification)
)

print(
    "Coverage profiles              :",
    len(coverage)
)

print(
    "Child label profiles           :",
    len(label_profiles)
)

print(
    "Bootstrap profiles             :",
    len(bootstrap)
)

print(
    "Bootstrap replicates           :",
    REPLICATES
)

print("Publication figures            : 4")

print(
    "Validation checks              :",
    len(CHECKS)
)

print(
    "Failed validation checks       :",
    manifest["failed_validation_checks"]
)

print("\nPOOLED CHILD CLASSIFICATION PERFORMANCE")

print(
    integrated[
        [
            "configuration",
            "micro_precision",
            "micro_recall",
            "micro_f1",
            "macro_f1",
            "exact_set_accuracy",
            "empty_prediction_rate"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nAUTOMATION COVERAGE FEASIBILITY")

print(
    coverage_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nFOLD-SPECIFIC COVERAGE CEILINGS")

print(
    coverage.loc[
        coverage["scope"].str.startswith("FOLD_"),
        [
            "configuration",
            "scope",
            "records",
            "fine_eligible",
            "automated_eligible",
            "automated_coverage_ceiling",
            "coverage_80_feasible"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nMATCHED CLASSIFICATION IMPROVEMENTS")

print(
    comparisons.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nRARE-LABEL RECALL")

print(
    rarity_profiles.pivot(
        index="training_prevalence_band",
        columns="configuration",
        values="label_recall"
    ).reindex(
        index=bands,
        columns=CONFIGURATIONS
    ).to_string(
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nPAIRED EXPLORATORY BOOTSTRAP INTERVALS")

print(
    bootstrap[
        [
            "comparison",
            "metric",
            "point_estimate",
            "ci95_lower",
            "ci95_upper",
            "valid_replicates"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nRESEARCH STATUS")

print("Coverage-aware evaluation     : COMPLETED")
print("Original B02 reproduction     : PASS")
print("Held-out classification       : EVALUATED")
print("Additional model training     : NO")
print("Alternative primary selection : NOT PERFORMED")
print("Downstream defect evaluation   : PENDING")
print("Research role                 : EXPLORATORY")
print("Original Phase 10 conclusions : PRESERVED")
print("Frozen artifacts modified     : NO")

print("\nManifest checksum:")
print(sha256(manifest_path))

print("\n" + "=" * 72)
print("05C | COVERAGE-AWARE CLASSIFICATION EVALUATION COMPLETED")
print("=" * 72)
