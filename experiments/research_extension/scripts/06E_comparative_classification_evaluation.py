from pathlib import Path
from datetime import datetime, timezone

import hashlib
import json
import time

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path.cwd()

WORK = ROOT / "experiments/research_extension"

V = WORK / "outputs/validated"

TABLES = WORK / "outputs/tables"

FIGURES = WORK / "outputs/figures"

INDEPENDENT = (
    ROOT / "experiments/independent_evaluation"
)

FROZEN = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

CONTEXTUAL = (
    WORK / "outputs/predictions/contextual"
)

N_BOOTSTRAP = 10000

SEED = 2026

MIN_VALID = 0.95

EXPECTED_TEST = {
    1: 562,
    2: 507,
    3: 657
}

TRADITIONAL = [
    "B02",
    "R-B01",
    "R-B02",
    "R-B03"
]

CONTEXTUAL_MODELS = [
    "X06_U05",
    "X06_B05",
    "X06_UT",
    "X06_BT"
]

CONFIGURATIONS = (
    TRADITIONAL + CONTEXTUAL_MODELS
)

IDENTITY = [
    "outer_fold",
    "requirementID",
    "projectID",
    "leakage_group"
]

EXPECTED = {

    "05C_coverage_aware_evaluation_manifest.json":
        "977191e3345a5916dad2ebb7ac35c2c370"
        "49a655c277174f241514370c1fef2d",

    "06CA_artifact_reconciliation.json":
        "6fed0cc76ce77b103d2f55bf013b5ae0"
        "cf72a91812fb76790ecceefa9715ca78",

    "06D_contextual_prediction_lock.json":
        "d5f200cc7930fd40deebf6f87914460b"
        "5cde909880380c320d1391c33dec71de",

    "06D_heldout_contextual_inference_manifest.json":
        "d2f08b7484f063eb9e84e169b22abee24"
        "5ee2902a7dfacce1f5adfc55a9cbeb5"
}

EXPECTED_CLOSURE = (
    "2968afebc1fc318c4548d101d42b08ccb"
    "3bdffc7a6bae5338d262a3a16699e12"
)

EXPECTED_OUTCOME = (
    "8d3c22852df6bc20e9a4c7aa4f54bd84"
    "c3a67024c0df1364170f166d4a557f61"
)

CHECKS = []

SOURCES = {}

SAVED = []

START = time.perf_counter()


# ============================================================
# 2. UTILITIES
# ============================================================

def check(name, condition):

    CHECKS.append({
        "check": name,
        "passed": bool(condition)
    })

    if not condition:
        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def relative(path):

    path = Path(path).resolve()

    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def register(path):

    path = Path(path).resolve()

    check(
        f"Source exists: {relative(path)}",
        path.is_file()
    )

    SOURCES[relative(path)] = sha256(path)

    return path


def anchored_json(path, expected):

    path = register(path)

    check(
        f"Original checksum: {path.name}",

        SOURCES[relative(path)] == expected
    )

    return json.loads(path.read_text())


def inventory_from(document):

    inventory = {}

    def add(path, digest):

        path = Path(path).resolve()

        if path in inventory:

            check(
                f"Consistent inventory: {path.name}",

                inventory[path] == digest
            )

        inventory[path] = digest

    def walk(value):

        if isinstance(value, dict):

            if (
                isinstance(value.get("path"), str)

                and isinstance(value.get("sha256"), str)
            ):

                add(
                    value["path"],
                    value["sha256"]
                )

            for key, item in value.items():

                if (
                    isinstance(item, str)

                    and len(item) == 64

                    and key.startswith(
                        ("experiments/", "dataset/", "/")
                    )
                ):

                    add(key, item)

                elif isinstance(item, (dict, list)):

                    walk(item)

        elif isinstance(value, list):

            for item in value:
                walk(item)

    walk(document)

    return inventory


def verified_source(path, inventories):

    path = Path(path).resolve()

    digests = {

        inventory[path]

        for inventory in inventories

        if path in inventory
    }

    check(
        f"Registered artifact: {relative(path)}",

        len(digests) == 1
    )

    register(path)

    check(
        f"Artifact integrity: {relative(path)}",

        SOURCES[relative(path)] == next(iter(digests))
    )

    return path


def save_csv(path, frame):

    frame.to_csv(

        path,

        index=False,

        mode="x"
    )

    SAVED.append(path)


def save_json(path, document):

    with path.open("x") as handle:

        json.dump(
            document,
            handle,
            indent=2
        )

        handle.write("\n")

    SAVED.append(path)


def save_figure(fig, name):

    for extension in ["png", "pdf"]:

        path = FIGURES / f"{name}.{extension}"

        with path.open("xb") as handle:

            fig.savefig(

                handle,

                format=extension,

                dpi=300,

                bbox_inches="tight"
            )

        SAVED.append(path)

    plt.close(fig)


def safe_divide(numerator, denominator):

    numerator = np.asarray(
        numerator,
        dtype=float
    )

    denominator = np.asarray(
        denominator,
        dtype=float
    )

    return np.divide(

        numerator,

        denominator,

        out=np.zeros_like(numerator),

        where=denominator != 0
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


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("06E | COMPARATIVE CLASSIFICATION EVALUATION")
print("=" * 72)


# ============================================================
# 3. OUTPUT AND PROVENANCE PROTECTION
# ============================================================

for directory in [V, TABLES, FIGURES]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

for directory in [V, TABLES, FIGURES]:

    check(
        f"No existing 06E outputs: {directory.name}",

        not any(directory.glob("06E_*"))
    )

documents = {}

for name, digest in EXPECTED.items():

    documents[name] = anchored_json(
        V / name,
        digest
    )

reconciliation = documents[
    "06CA_artifact_reconciliation.json"
]

check(
    "Historical provenance reconciled",

    reconciliation["status"] == "RECONCILED"

    and reconciliation["failed_validation_checks"] == 0
)

lock = documents[
    "06D_contextual_prediction_lock.json"
]

check(
    "Contextual predictions locked",

    lock["status"] == "CONTEXTUAL_PREDICTIONS_LOCKED"
)

check(
    "No outcome evaluation before lock",

    lock["gold_outcomes_loaded"] is False

    and lock["heldout_performance_evaluated"] is False
)

check(
    "Prediction lock completeness",

    lock["heldout_requirements"] == 1726

    and lock["prediction_records"] == 6904
)

lock_inventory = inventory_from(lock)

contextual_inventory = inventory_from(

    documents[
        "06D_heldout_contextual_inference_manifest.json"
    ]
)

traditional_inventory = inventory_from(

    documents[
        "05C_coverage_aware_evaluation_manifest.json"
    ]
)

for path, expected in lock_inventory.items():

    register(path)

    check(
        f"Locked contextual artifact: {path.name}",

        SOURCES[relative(path)] == expected
    )

closure = anchored_json(

    INDEPENDENT / "outputs/validated/"
    "phase10_06_scientific_closure_manifest.json",

    EXPECTED_CLOSURE
)

closure_inventory = inventory_from(closure)

outcome_manifest = anchored_json(

    INDEPENDENT / "outputs/validated/"
    "phase10_outer_test_outcome_manifest.json",

    EXPECTED_OUTCOME
)

outcome_inventory = inventory_from(
    outcome_manifest
)

print("\nOriginal Phase 10 provenance: PASS")

print("Traditional prediction provenance: PASS")

print("Contextual prediction lock: PASS")


# ============================================================
# 4. TAXONOMY AND ORIGINAL GOLD OUTCOMES
# ============================================================

matches = list(

    FROZEN.rglob(
        "03_hierarchical_taxonomy.json"
    )
)

check(
    "Unique frozen taxonomy",

    len(matches) == 1
)

taxonomy_path = verified_source(

    matches[0],

    [closure_inventory]
)

taxonomy = json.loads(
    taxonomy_path.read_text()
)

parents = taxonomy[
    "parent_target_columns"
]

children = taxonomy[
    "child_target_columns"
]

targets = parents + children

check(
    "Original taxonomy dimensions",

    len(parents) == 9

    and len(children) == 40
)

GOLD = [
    f"gold__{label}"
    for label in targets
]

PROB = [
    f"prob__{label}"
    for label in targets
]

PRED = [
    f"pred__{label}"
    for label in targets
]

PREVALENCE = [
    f"prevalence__{label}"
    for label in targets
]

TRAINABLE = [
    f"trainable__{label}"
    for label in targets
]

gold_frames = []

for fold in [1, 2, 3]:

    path = (

        INDEPENDENT / "outputs/validated/outer_test"

        / f"test_outer_{fold:02d}_evaluation_supervision.csv"
    )

    path = verified_source(

        path,

        [
            outcome_inventory,
            closure_inventory
        ]
    )

    gold = read_csv(

        path,

        usecols=IDENTITY + GOLD
    )

    check(
        f"Original gold count: fold {fold}",

        len(gold) == EXPECTED_TEST[fold]
    )

    check(
        f"Original gold fold: {fold}",

        gold["outer_fold"].eq(fold).all()
    )

    gold_frames.append(gold)

gold = pd.concat(

    gold_frames,

    ignore_index=True
)

gold = gold.sort_values(

    IDENTITY

).reset_index(drop=True)

check(
    "Unique original held-out requirements",

    len(gold) == 1726

    and gold["requirementID"].is_unique
)

check(
    "Binary original gold targets",

    np.isin(
        gold[GOLD].to_numpy(),
        [0, 1]
    ).all()
)

Y = gold[GOLD].to_numpy(dtype=int)

print("Original gold outcomes aligned: 1726")


# ============================================================
# 5. LOAD TRADITIONAL AND CONTEXTUAL PREDICTIONS
# ============================================================

prediction_columns = (

    IDENTITY

    + [
        "configuration",
        "classification_threshold"
    ]

    + PROB

    + PRED

    + PREVALENCE

    + TRAINABLE
)

traditional_path = verified_source(

    V / "05C_evaluated_classifier_predictions.csv",

    [traditional_inventory]
)

traditional = read_csv(

    traditional_path,

    usecols=prediction_columns + GOLD
)

check(
    "Traditional prediction records",

    len(traditional) == 6904
)

contextual_frames = []

for fold in [1, 2, 3]:

    path = verified_source(

        CONTEXTUAL /
        f"06D_contextual_predictions_outer_{fold:02d}.csv",

        [
            lock_inventory,
            contextual_inventory
        ]
    )

    frame = read_csv(

        path,

        usecols=prediction_columns
    )

    check(
        f"Contextual predictions: fold {fold}",

        len(frame) == EXPECTED_TEST[fold] * 4

        and frame["outer_fold"].eq(fold).all()
    )

    contextual_frames.append(frame)

contextual = pd.concat(

    contextual_frames,

    ignore_index=True
)

check(
    "Contextual prediction records",

    len(contextual) == 6904
)

check(
    "Traditional configuration identities",

    set(traditional["configuration"]) == set(TRADITIONAL)
)

check(
    "Contextual configuration identities",

    set(contextual["configuration"])
    == set(CONTEXTUAL_MODELS)
)

data = {}

aligned_frames = []

for configuration in CONFIGURATIONS:

    source = (

        traditional

        if configuration in TRADITIONAL

        else contextual
    )

    frame = source.loc[

        source["configuration"].eq(configuration)

    ].sort_values(

        IDENTITY

    ).reset_index(drop=True)

    check(
        f"{configuration} | Record count",

        len(frame) == 1726
    )

    check(
        f"{configuration} | Identity alignment",

        frame[IDENTITY].equals(
            gold[IDENTITY]
        )
    )

    if configuration in TRADITIONAL:

        check(
            f"{configuration} | Original gold reproduction",

            np.array_equal(

                frame[GOLD].to_numpy(dtype=int),

                Y
            )
        )

    probability = frame[PROB].to_numpy(
        dtype=float
    )

    prediction = frame[PRED].to_numpy(
        dtype=int
    )

    prevalence = frame[PREVALENCE].to_numpy(
        dtype=float
    )

    trainable = frame[TRAINABLE].to_numpy(
        dtype=int
    )

    threshold = frame[
        "classification_threshold"
    ].to_numpy(dtype=float)

    check(
        f"{configuration} | Valid probabilities",

        np.isfinite(probability).all()

        and (
            (probability >= 0)

            & (probability <= 1)
        ).all()
    )

    check(
        f"{configuration} | Valid prevalence",

        np.isfinite(prevalence).all()

        and (
            (prevalence >= 0)

            & (prevalence <= 1)
        ).all()
    )

    check(
        f"{configuration} | Binary predictions",

        np.isin(prediction, [0, 1]).all()
    )

    check(
        f"{configuration} | Binary trainability",

        np.isin(trainable, [0, 1]).all()
    )

    check(
        f"{configuration} | Locked threshold reproduction",

        np.array_equal(

            prediction,

            (
                probability >= threshold[:, None]
            ).astype(int)
        )
    )

    child = prediction[:, 9:]

    parent = prediction[:, :9]

    fine_eligible = child.any(axis=1)

    parent_eligible = (

        parent.any(axis=1)

        | fine_eligible
    )

    automated_eligible = (

        fine_eligible

        | parent_eligible
    )

    data[configuration] = {

        "prediction": prediction,

        "prevalence": prevalence,

        "trainable": trainable,

        "fine_eligible": fine_eligible,

        "parent_eligible": parent_eligible,

        "automated_eligible": automated_eligible
    }

    frame = frame[prediction_columns].copy()

    frame = pd.concat(

        [
            frame,

            gold[GOLD].copy(),

            pd.DataFrame({

                "empty_child_prediction":
                    ~fine_eligible,

                "child_exact_match":
                    (child == Y[:, 9:]).all(axis=1),

                "child_exact_set_error":
                    (child != Y[:, 9:]).any(axis=1),

                "fine_eligible":
                    fine_eligible,

                "parent_eligible":
                    parent_eligible,

                "automated_eligible":
                    automated_eligible,

                "any_training_absent_gold_label":

                    (
                        (Y[:, 9:] == 1)

                        & (prevalence[:, 9:] == 0)

                    ).any(axis=1),

                "gold_child_cardinality":
                    Y[:, 9:].sum(axis=1),

                "predicted_child_cardinality":
                    child.sum(axis=1),

                "analysis_role":
                    "EXPLORATORY"
            })
        ],

        axis=1
    )

    aligned_frames.append(frame)

    print(
        f"{configuration} | "
        "Gold alignment=PASS | "
        "Threshold reproduction=PASS"
    )

evaluated = pd.concat(

    aligned_frames,

    ignore_index=True
)

check(
    "Complete eight-configuration evaluation",

    len(evaluated) == 13808
)


# ============================================================
# 6. CLASSIFICATION METRICS
# ============================================================

def classification_metrics(y, pred):

    tp = (
        (y == 1) & (pred == 1)
    ).sum(axis=0)

    fp = (
        (y == 0) & (pred == 1)
    ).sum(axis=0)

    fn = (
        (y == 1) & (pred == 0)
    ).sum(axis=0)

    precision = float(

        safe_divide(
            tp.sum(),
            tp.sum() + fp.sum()
        )
    )

    recall = float(

        safe_divide(
            tp.sum(),
            tp.sum() + fn.sum()
        )
    )

    micro_f1 = float(

        safe_divide(

            2 * tp.sum(),

            2 * tp.sum() + fp.sum() + fn.sum()
        )
    )

    macro_f1 = float(

        safe_divide(

            2 * tp,

            2 * tp + fp + fn

        ).mean()
    )

    return {

        "records": len(y),

        "micro_precision": precision,

        "micro_recall": recall,

        "micro_f1": micro_f1,

        "macro_precision": float(

            safe_divide(tp, tp + fp).mean()
        ),

        "macro_recall": float(

            safe_divide(tp, tp + fn).mean()
        ),

        "macro_f1": macro_f1,

        "exact_set_accuracy": float(

            (y == pred).all(axis=1).mean()
        ),

        "empty_prediction_rate": float(

            (pred.sum(axis=1) == 0).mean()
        ),

        "mean_gold_cardinality": float(

            y.sum(axis=1).mean()
        ),

        "mean_predicted_cardinality": float(

            pred.sum(axis=1).mean()
        )
    }


classification = []

coverage = []

coverage_summary = []

label_profiles = []

rarity_profiles = []

folds = gold["outer_fold"].to_numpy()

scopes = {

    "POOLED": np.ones(len(gold), dtype=bool),

    "FOLD_1": folds == 1,

    "FOLD_2": folds == 2,

    "FOLD_3": folds == 3
}

for configuration in CONFIGURATIONS:

    item = data[configuration]

    pred = item["prediction"]

    for scope, mask in scopes.items():

        for level, subset in [

            ("PARENT", slice(0, 9)),

            ("CHILD", slice(9, 49))
        ]:

            classification.append({

                "configuration": configuration,

                "scope": scope,

                "level": level,

                **classification_metrics(

                    Y[mask, subset],

                    pred[mask, subset]
                ),

                "analysis_role": "EXPLORATORY"
            })

        fine = item["fine_eligible"][mask]

        parent = item["parent_eligible"][mask]

        automatic = item["automated_eligible"][mask]

        coverage.append({

            "configuration": configuration,

            "scope": scope,

            "records": int(mask.sum()),

            "fine_eligible": int(fine.sum()),

            "parent_eligible": int(parent.sum()),

            "automated_eligible": int(automatic.sum()),

            "fine_coverage_ceiling": float(fine.mean()),

            "automated_coverage_ceiling":

                float(automatic.mean()),

            "coverage_80_feasible":

                int(automatic.sum())

                >= int(
                    np.ceil(0.8 * mask.sum())
                )
        })

    own_coverage = [

        row for row in coverage

        if row["configuration"] == configuration

        and row["scope"] != "POOLED"
    ]

    coverage_summary.append({

        "configuration": configuration,

        "records": len(gold),

        "automated_eligible": int(

            item["automated_eligible"].sum()
        ),

        "pooled_maximum_coverage": float(

            item["automated_eligible"].mean()
        ),

        "common_coverage_ceiling": min(

            row["automated_coverage_ceiling"]

            for row in own_coverage
        ),

        "feasible_80_folds": sum(

            row["coverage_80_feasible"]

            for row in own_coverage
        ),

        "coverage_80_feasible_all_folds": all(

            row["coverage_80_feasible"]

            for row in own_coverage
        )
    })

    child_gold = Y[:, 9:]

    child_pred = pred[:, 9:]

    prevalence = item["prevalence"][:, 9:]

    for j, label in enumerate(children):

        y = child_gold[:, j]

        p = child_pred[:, j]

        tp = int(((y == 1) & (p == 1)).sum())

        fp = int(((y == 0) & (p == 1)).sum())

        fn = int(((y == 1) & (p == 0)).sum())

        label_profiles.append({

            "configuration": configuration,

            "child_label": label,

            "gold_support": int(y.sum()),

            "true_positives": tp,

            "false_positives": fp,

            "false_negatives": fn,

            "precision": float(

                safe_divide(tp, tp + fp)
            ),

            "recall": float(

                safe_divide(tp, tp + fn)
            ),

            "f1": float(

                safe_divide(
                    2 * tp,
                    2 * tp + fp + fn
                )
            )
        })

    bands = [

        ("ABSENT", prevalence == 0),

        ("0-1%", (prevalence > 0) & (prevalence <= 0.01)),

        ("1-5%", (prevalence > 0.01) & (prevalence <= 0.05)),

        ("5-10%", (prevalence > 0.05) & (prevalence <= 0.10)),

        (">10%", prevalence > 0.10)
    ]

    for band, band_mask in bands:

        support = (

            (child_gold == 1) & band_mask
        )

        correct = support & (child_pred == 1)

        n = int(support.sum())

        tp = int(correct.sum())

        rarity_profiles.append({

            "configuration": configuration,

            "training_prevalence_band": band,

            "gold_occurrences": n,

            "correctly_predicted": tp,

            "missed_occurrences": n - tp,

            "label_recall":

                tp / n if n else np.nan
        })


classification = pd.DataFrame(classification)

coverage = pd.DataFrame(coverage)

coverage_summary = pd.DataFrame(coverage_summary)

label_profiles = pd.DataFrame(label_profiles)

rarity_profiles = pd.DataFrame(rarity_profiles)

pooled = classification.loc[

    classification["scope"].eq("POOLED")

    & classification["level"].eq("CHILD")

].copy()


# ============================================================
# 7. HISTORICAL METRIC REPRODUCTION
# ============================================================

historical_metrics = {

    "B02": {
        "micro_f1": 0.293677,
        "macro_f1": 0.059220,
        "exact_set_accuracy": 0.192932,
        "empty_prediction_rate": 0.732908
    },

    "R-B01": {
        "micro_f1": 0.433522,
        "macro_f1": 0.154021,
        "exact_set_accuracy": 0.301854,
        "empty_prediction_rate": 0.516802
    },

    "R-B02": {
        "micro_f1": 0.540333,
        "macro_f1": 0.158780,
        "exact_set_accuracy": 0.411935,
        "empty_prediction_rate": 0.090382
    },

    "R-B03": {
        "micro_f1": 0.512318,
        "macro_f1": 0.210200,
        "exact_set_accuracy": 0.335458,
        "empty_prediction_rate": 0.107184
    }
}

reproductions = []

for configuration, metrics in historical_metrics.items():

    row = pooled.loc[

        pooled["configuration"].eq(configuration)

    ].iloc[0]

    for metric, expected in metrics.items():

        actual = float(row[metric])

        difference = abs(actual - expected)

        check(
            f"Historical reproduction: {configuration}/{metric}",

            difference <= 1e-6
        )

        reproductions.append({

            "configuration": configuration,

            "metric": metric,

            "historical_rounded_value": expected,

            "current_value": actual,

            "absolute_difference": difference,

            "status": "PASS"
        })

print("\nTraditional classification reproduction: PASS")


# ============================================================
# 8. PAIRED CLUSTER BOOTSTRAP
# ============================================================

clusters = gold[[

    "outer_fold",

    "leakage_group"

]].drop_duplicates().sort_values([

    "outer_fold",

    "leakage_group"

]).reset_index(drop=True)

cluster_lookup = {

    (int(row.outer_fold), row.leakage_group): i

    for i, row in enumerate(
        clusters.itertuples(index=False)
    )
}

group_index = np.asarray([

    cluster_lookup[(int(fold), group)]

    for fold, group in zip(

        gold["outer_fold"],

        gold["leakage_group"]
    )

])

N_GROUPS = len(clusters)

check(
    "Original held-out component count",

    N_GROUPS == 75
)

rng = np.random.default_rng(SEED)

bootstrap_weights = np.zeros(

    (N_BOOTSTRAP, N_GROUPS),

    dtype=np.int32
)

for fold in [1, 2, 3]:

    indices = np.flatnonzero(

        clusters["outer_fold"].to_numpy() == fold
    )

    counts = rng.multinomial(

        len(indices),

        np.full(
            len(indices),
            1.0 / len(indices)
        ),

        size=N_BOOTSTRAP
    )

    bootstrap_weights[:, indices] = counts

    check(
        f"Fold {fold} | Bootstrap component counts preserved",

        np.all(

            counts.sum(axis=1) == len(indices)
        )
    )


def group_sum(values):

    values = np.asarray(values, dtype=float)

    result = np.zeros(

        (N_GROUPS,) + values.shape[1:],

        dtype=float
    )

    np.add.at(

        result,

        group_index,

        values
    )

    return result


def bootstrap_metrics(configuration):

    item = data[configuration]

    pred = item["prediction"][:, 9:]

    y = Y[:, 9:]

    tp = group_sum(

        (pred == 1) & (y == 1)
    )

    fp = group_sum(

        (pred == 1) & (y == 0)
    )

    fn = group_sum(

        (pred == 0) & (y == 1)
    )

    sample_size = bootstrap_weights @ group_sum(

        np.ones(len(y))
    )

    tp_b = bootstrap_weights @ tp

    fp_b = bootstrap_weights @ fp

    fn_b = bootstrap_weights @ fn

    total_tp = tp_b.sum(axis=1)

    total_fp = fp_b.sum(axis=1)

    total_fn = fn_b.sum(axis=1)

    exact = bootstrap_weights @ group_sum(

        (pred == y).all(axis=1)
    )

    empty = bootstrap_weights @ group_sum(

        (pred.sum(axis=1) == 0)
    )

    eligible = bootstrap_weights @ group_sum(

        item["automated_eligible"]
    )

    return {

        "child_micro_precision":

            safe_divide(

                total_tp,

                total_tp + total_fp
            ),

        "child_micro_recall":

            safe_divide(

                total_tp,

                total_tp + total_fn
            ),

        "child_micro_f1":

            safe_divide(

                2 * total_tp,

                2 * total_tp + total_fp + total_fn
            ),

        "child_macro_f1":

            safe_divide(

                2 * tp_b,

                2 * tp_b + fp_b + fn_b

            ).mean(axis=1),

        "exact_set_accuracy":

            safe_divide(exact, sample_size),

        "empty_prediction_rate":

            safe_divide(empty, sample_size),

        "automation_coverage_ceiling":

            safe_divide(eligible, sample_size)
    }


bootstrap_cache = {}

print("\nRunning paired exploratory cluster bootstrap...")

for configuration in CONFIGURATIONS:

    bootstrap_cache[configuration] = (

        bootstrap_metrics(configuration)
    )

    print(
        f"{configuration} | Bootstrap completed"
    )


# ============================================================
# 9. MATCHED COMPARISONS
# ============================================================

pairs = [

    ("B02", other)

    for other in CONFIGURATIONS

    if other != "B02"
]

pairs.extend([

    ("R-B01", "X06_B05"),

    ("R-B02", "X06_UT"),

    ("R-B03", "X06_BT"),

    ("X06_U05", "X06_UT"),

    ("X06_B05", "X06_BT"),

    ("R-B02", "R-B03"),

    ("X06_UT", "X06_BT")
])

pairs = list(dict.fromkeys(pairs))

metric_definitions = [

    (
        "child_micro_f1_gain",
        "micro_f1",
        "child_micro_f1",
        1
    ),

    (
        "child_macro_f1_gain",
        "macro_f1",
        "child_macro_f1",
        1
    ),

    (
        "child_precision_change",
        "micro_precision",
        "child_micro_precision",
        1
    ),

    (
        "child_recall_gain",
        "micro_recall",
        "child_micro_recall",
        1
    ),

    (
        "exact_set_accuracy_gain",
        "exact_set_accuracy",
        "exact_set_accuracy",
        1
    ),

    (
        "empty_prediction_reduction",
        "empty_prediction_rate",
        "empty_prediction_rate",
        -1
    ),

    (
        "automation_coverage_gain",
        "pooled_maximum_coverage",
        "automation_coverage_ceiling",
        1
    )
]

pooled_lookup = pooled.set_index(
    "configuration"
)

coverage_lookup = coverage_summary.set_index(
    "configuration"
)

comparisons = []

intervals = []

for reference, comparison in pairs:

    combined = {

        "reference": reference,

        "comparison": comparison,

        "analysis_role": "EXPLORATORY"
    }

    for output_name, metric, bootstrap_metric, sign in (

        metric_definitions
    ):

        lookup = (

            coverage_lookup

            if metric == "pooled_maximum_coverage"

            else pooled_lookup
        )

        point = sign * (

            float(lookup.loc[comparison, metric])

            - float(lookup.loc[reference, metric])
        )

        distribution = sign * (

            bootstrap_cache[comparison][bootstrap_metric]

            - bootstrap_cache[reference][bootstrap_metric]
        )

        valid = distribution[
            np.isfinite(distribution)
        ]

        valid_fraction = len(valid) / N_BOOTSTRAP

        available = valid_fraction >= MIN_VALID

        if available:

            lower, upper = np.quantile(

                valid,

                [0.025, 0.975]
            )

        else:

            lower = upper = np.nan

        combined[output_name] = point

        intervals.append({

            "reference": reference,

            "comparison": comparison,

            "metric": output_name,

            "point_estimate": point,

            "ci95_lower": float(lower),

            "ci95_upper": float(upper),

            "requested_replicates": N_BOOTSTRAP,

            "valid_replicates": len(valid),

            "valid_fraction": valid_fraction,

            "interval_available": available,

            "multiplicity_adjusted": False,

            "analysis_role": "EXPLORATORY"
        })

    comparisons.append(combined)

comparisons = pd.DataFrame(comparisons)

intervals = pd.DataFrame(intervals)

check(
    "Complete paired bootstrap profiles",

    len(intervals)

    == len(pairs) * len(metric_definitions)
)


# ============================================================
# 10. PUBLICATION FIGURES
# ============================================================

plt.rcParams.update({

    "font.family": "DejaVu Sans",

    "font.size": 10,

    "axes.spines.top": False,

    "axes.spines.right": False,

    "axes.titleweight": "bold",

    "figure.facecolor": "white"
})

colors = [

    "#58738A" if config in TRADITIONAL

    else "#138A82"

    for config in CONFIGURATIONS
]

ordered = pooled_lookup.loc[CONFIGURATIONS]


# Figure 01: Classification performance.

fig, axes = plt.subplots(

    1, 3,

    figsize=(15, 5),

    sharey=True
)

for axis, metric, title in zip(

    axes,

    [
        "micro_f1",
        "macro_f1",
        "exact_set_accuracy"
    ],

    [
        "Child micro-F1",
        "Child macro-F1",
        "Exact-set accuracy"
    ]
):

    values = ordered[metric].to_numpy()

    axis.barh(

        CONFIGURATIONS,

        values,

        color=colors
    )

    axis.set_title(title)

    axis.set_xlim(0, 1)

    axis.grid(
        axis="x",
        alpha=0.2
    )

    for index, value in enumerate(values):

        axis.text(

            value + 0.015,

            index,

            f"{value:.3f}",

            va="center",

            fontsize=9
        )

axes[0].invert_yaxis()

fig.tight_layout()

save_figure(

    fig,

    "06E_01_classification_comparison"
)


# Figure 02: Automation eligibility ceilings.

fig, axis = plt.subplots(
    figsize=(10, 6)
)

ordered_coverage = coverage_lookup.loc[
    CONFIGURATIONS
]

x = np.arange(len(CONFIGURATIONS))

axis.bar(

    x - 0.18,

    ordered_coverage["pooled_maximum_coverage"],

    width=0.36,

    color="#138A82",

    label="Pooled eligibility ceiling"
)

axis.bar(

    x + 0.18,

    ordered_coverage["common_coverage_ceiling"],

    width=0.36,

    color="#58738A",

    label="Minimum fold eligibility ceiling"
)

axis.axhline(

    0.8,

    color="#A23B3B",

    linestyle="--",

    label="Registered 80% coverage target"
)

axis.set_xticks(

    x,

    CONFIGURATIONS,

    rotation=35,

    ha="right"
)

axis.set_ylim(0, 1.05)

axis.set_ylabel(
    "Maximum eligible fraction"
)

axis.legend(
    frameon=False
)

axis.grid(

    axis="y",

    alpha=0.2
)

fig.tight_layout()

save_figure(

    fig,

    "06E_02_coverage_feasibility"
)


# Figure 03: Rare-label recall.

rarity_matrix = rarity_profiles.pivot(

    index="configuration",

    columns="training_prevalence_band",

    values="label_recall"

).loc[

    CONFIGURATIONS,

    [
        "ABSENT",
        "0-1%",
        "1-5%",
        "5-10%",
        ">10%"
    ]
]

fig, axis = plt.subplots(
    figsize=(9, 6)
)

image = axis.imshow(

    rarity_matrix.to_numpy(),

    cmap="YlGnBu",

    vmin=0,

    vmax=1,

    aspect="auto"
)

axis.set_xticks(

    np.arange(5),

    rarity_matrix.columns
)

axis.set_yticks(

    np.arange(len(CONFIGURATIONS)),

    CONFIGURATIONS
)

for i in range(len(CONFIGURATIONS)):

    for j in range(5):

        value = rarity_matrix.iloc[i, j]

        if np.isfinite(value):

            axis.text(

                j,

                i,

                f"{value:.2f}",

                ha="center",

                va="center",

                color="white" if value > 0.65 else "black"
            )

axis.set_xlabel(
    "Gold label prevalence in training"
)

fig.colorbar(
    image,
    ax=axis,
    label="Label recall"
)

fig.tight_layout()

save_figure(

    fig,

    "06E_03_rare_label_recall"
)


# Figure 04: Matched representation comparison.

matched_pairs = [

    ("B02", "X06_U05"),

    ("R-B01", "X06_B05"),

    ("R-B02", "X06_UT"),

    ("R-B03", "X06_BT")
]

forest_rows = []

for reference, comparison in matched_pairs:

    frame = intervals.loc[

        intervals["reference"].eq(reference)

        & intervals["comparison"].eq(comparison)

        & intervals["metric"].eq(
            "child_micro_f1_gain"
        )
    ]

    check(
        "Matched representation interval",

        len(frame) == 1
    )

    forest_rows.append(frame.iloc[0])

fig, axis = plt.subplots(
    figsize=(9, 4.5)
)

for i, row in enumerate(forest_rows):

    point = row["point_estimate"]

    lower = row["ci95_lower"]

    upper = row["ci95_upper"]

    axis.hlines(

        i,

        lower,

        upper,

        color="#138A82",

        linewidth=2
    )

    axis.scatter(

        point,

        i,

        color="#138A82",

        s=45,

        zorder=3
    )

axis.axvline(

    0,

    color="#667788",

    linestyle="--"
)

axis.set_yticks(

    range(len(forest_rows)),

    [

        f"{row['comparison']} vs {row['reference']}"

        for row in forest_rows
    ]
)

axis.invert_yaxis()

axis.set_xlabel(

    "Child micro-F1 difference (exploratory 95% CI)"
)

axis.grid(
    axis="x",
    alpha=0.2
)

fig.tight_layout()

save_figure(

    fig,

    "06E_04_matched_representation_comparison"
)


# ============================================================
# 11. EXPORT RESULTS
# ============================================================

exports = {

    TABLES / "06E_classification_performance.csv":
        classification,

    TABLES / "06E_coverage_profiles.csv":
        coverage,

    TABLES / "06E_coverage_summary.csv":
        coverage_summary,

    TABLES / "06E_child_label_profiles.csv":
        label_profiles,

    TABLES / "06E_rare_label_recall.csv":
        rarity_profiles,

    TABLES / "06E_matched_comparisons.csv":
        comparisons,

    TABLES / "06E_paired_bootstrap_intervals.csv":
        intervals,

    TABLES / "06E_historical_metric_reproduction.csv":
        pd.DataFrame(reproductions),

    V / "06E_evaluated_classifier_predictions.csv":
        evaluated
}

for path, frame in exports.items():

    save_csv(path, frame)

for path, digest in SOURCES.items():

    check(
        f"Original source preserved: {path}",

        sha256(Path(path).resolve()) == digest
    )

save_csv(

    V / "06E_validation_checks.csv",

    pd.DataFrame(CHECKS)
)

document = {

    "research_name": "DSHC",

    "phase": 11,

    "script": "06E",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "analysis_role": "EXPLORATORY",

    "heldout_requirements": 1726,

    "leakage_components": N_GROUPS,

    "classifier_configurations": CONFIGURATIONS,

    "evaluated_prediction_records": len(evaluated),

    "classification_profiles": len(classification),

    "coverage_profiles": len(coverage),

    "bootstrap_replicates": N_BOOTSTRAP,

    "bootstrap_seed": SEED,

    "bootstrap_profiles": len(intervals),

    "bootstrap_confidence_level": 0.95,

    "bootstrap_multiplicity_adjusted": False,

    "bootstrap_interpretation": (

        "Conditional paired fold-stratified cluster "
        "bootstrap for locked predictions; does not "
        "include classifier retraining uncertainty"
    ),

    "gold_outcomes_loaded": True,

    "heldout_performance_evaluated": True,

    "additional_model_training": False,

    "thresholds_changed": False,

    "alternative_primary_selection_performed": False,

    "original_phase10_preserved": True,

    "frozen_artifacts_modified": False,

    "validation_checks": len(CHECKS),

    "failed_validation_checks": 0,

    "execution_seconds": time.perf_counter() - START,

    "source_artifacts": SOURCES,

    "exported_artifacts": [

        {

            "path": relative(path),

            "sha256": sha256(path)
        }

        for path in SAVED
    ]
}

manifest = (

    V / "06E_comparative_classification_manifest.json"
)

save_json(
    manifest,
    document
)


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("06E | FINAL COMPARATIVE CLASSIFICATION SUMMARY")
print("=" * 72)

print("Classifier configurations       : 8")
print("Held-out requirements           : 1726")
print(f"Evaluated prediction records   : {len(evaluated)}")
print(f"Leakage components              : {N_GROUPS}")
print(f"Classification profiles         : {len(classification)}")
print(f"Coverage profiles               : {len(coverage)}")
print(f"Child label profiles            : {len(label_profiles)}")
print(f"Paired comparison profiles      : {len(comparisons)}")
print(f"Bootstrap profiles              : {len(intervals)}")
print(f"Bootstrap replicates            : {N_BOOTSTRAP}")
print("Publication figures             : 4")
print(f"Validation checks               : {len(CHECKS)}")
print("Failed validation checks        : 0")

print("\nPOOLED CHILD CLASSIFICATION PERFORMANCE")

print(

    pooled[[

        "configuration",

        "micro_precision",

        "micro_recall",

        "micro_f1",

        "macro_f1",

        "exact_set_accuracy",

        "empty_prediction_rate"

    ]].to_string(index=False)
)

print("\nAUTOMATION COVERAGE FEASIBILITY")

print(
    coverage_summary.to_string(index=False)
)

print("\nMATCHED REPRESENTATION COMPARISONS")

for reference, comparison in matched_pairs:

    frame = comparisons.loc[

        comparisons["reference"].eq(reference)

        & comparisons["comparison"].eq(comparison)
    ]

    print(
        frame.to_string(index=False)
    )

print("\nMATCHED REPRESENTATION MICRO-F1 INTERVALS")

for reference, comparison in matched_pairs:

    frame = intervals.loc[

        intervals["reference"].eq(reference)

        & intervals["comparison"].eq(comparison)

        & intervals["metric"].eq(
            "child_micro_f1_gain"
        )
    ]

    print(

        frame[[

            "reference",

            "comparison",

            "point_estimate",

            "ci95_lower",

            "ci95_upper",

            "valid_replicates"

        ]].to_string(index=False)
    )

print("\nRARE-LABEL RECALL")

print(
    rarity_matrix.to_string()
)

print("\nRESEARCH STATUS")
print("Comparative classification      : COMPLETED")
print("Traditional result reproduction : PASS")
print("Contextual held-out evaluation  : COMPLETED")
print("Paired exploratory inference    : COMPLETED")
print("Additional model training       : NO")
print("Alternative primary selection   : NOT PERFORMED")
print("Downstream defect evaluation     : PENDING")
print("Original Phase 10 conclusions    : PRESERVED")
print("Research role                   : EXPLORATORY")
print("Frozen artifacts modified       : NO")

print("\nMANIFEST CHECKSUM")
print(sha256(manifest))

print("\n" + "=" * 72)
print("06E | COMPARATIVE CLASSIFICATION EVALUATION COMPLETED")
print("=" * 72)
