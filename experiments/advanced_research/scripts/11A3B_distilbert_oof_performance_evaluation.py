import sys
import json
import hashlib
import importlib.util

from pathlib import Path
from time import perf_counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ============================================================
# 11A3B | CONFIGURATION
# ============================================================

START = perf_counter()

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
ADV = ROOT / "experiments/advanced_research"

SCRIPTS = ADV / "scripts"
VALIDATED = ADV / "outputs/validated"
TABLES = ADV / "outputs/tables"

LOADER_PATH = (
    SCRIPTS
    / "10C_guarded_transformer_development_loader.py"
)

PREDICTION_LOCK = (
    VALIDATED
    / "11A3A_A06_crossfit_prediction_lock.json"
)

PREDICTION_MANIFEST = (
    VALIDATED
    / "11A3A_distilbert_crossfitted_predictions_manifest.json"
)

SELECTION_LOCK = (
    VALIDATED
    / "11A2B_A06_configuration_selection_lock.json"
)

EXPECTED_HASHES = {

    LOADER_PATH:

        "509d36adfde247d4261f5d654af4a75c8"
        "f87b5cb22000b27859f3b4830b6f283",

    PREDICTION_LOCK:

        "e5931c18358110bea0d0468bd31256f12"
        "0834d7cb907abf3e26b3512802f706a",

    PREDICTION_MANIFEST:

        "c4403c5a530771b9b09b4f642e9b0524"
        "cb8cad30ef764f94eb9b19a31faca4cb",

    SELECTION_LOCK:

        "ecf24c9a4d6be9c5e53e5affac0cc595"
        "eaf874f6eca038a012854d700fafd781"
}

SEEDS = [42, 123, 2026]

STRATEGIES = {

    "F05": "FIXED_0_5",

    "GT": "GLOBAL_TUNED",

    "LT": "LEVEL_SPECIFIC_TUNED",

    "PL": "REGULARIZED_PER_LABEL"
}

EXPECTED_COUNTS = {

    (1, 1): (600, 260),

    (1, 2): (555, 305),

    (1, 3): (565, 295),

    (2, 1): (646, 288),

    (2, 2): (662, 272),

    (2, 3): (560, 374),

    (3, 1): (532, 247),

    (3, 2): (479, 300),

    (3, 3): (547, 232)
}

OUTPUTS = {

    "metrics": (

        TABLES

        / "11A3B_A06_development_oof_metrics.csv"
    ),

    "seed_summary": (

        TABLES

        / "11A3B_A06_seed_summary.csv"
    ),

    "per_label": (

        TABLES

        / "11A3B_A06_per_label_metrics.csv"
    ),

    "reference_seed": (

        TABLES

        / "11A3B_A06_reference_seed42_metrics.csv"
    ),

    "lock": (

        VALIDATED

        / "11A3B_A06_oof_evaluation_lock.json"
    ),

    "manifest": (

        VALIDATED

        / "11A3B_distilbert_oof_evaluation_manifest.json"
    )
}

CHECKS = 0

METRIC_RECORDS = []
LABEL_RECORDS = []


# ============================================================
# VALIDATION UTILITIES
# ============================================================

def require(name, condition):

    global CHECKS

    CHECKS += 1

    if not condition:
        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:

        for block in iter(
            lambda: stream.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def verify(path, expected):

    require(
        f"Available file: {path.name}",
        path.is_file()
    )

    require(
        f"Verified checksum: {path.name}",
        sha256(path) == expected
    )


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def artifact(path):

    return {

        "path": str(path.relative_to(ROOT)),

        "sha256": sha256(path),

        "size_bytes": path.stat().st_size
    }


def verify_artifact(record):

    path = ROOT / record["path"]

    verify(
        path,
        record["sha256"]
    )

    require(

        "Original artifact size",

        path.stat().st_size

        == record["size_bytes"]
    )

    return path


def save_json(path, document):

    with path.open(
        "x",
        encoding="utf-8"
    ) as stream:

        json.dump(
            document,
            stream,
            indent=2
        )

        stream.write("\n")


def save_csv(path, frame):

    with path.open(

        "x",

        encoding="utf-8"

    ) as stream:

        frame.to_csv(

            stream,

            index=False
        )


def check_isolation(first, second):

    for field in [

        "requirementID",

        "projectID",

        "leakage_group"
    ]:

        require(

            f"Partition isolation: {field}",

            set(first[field]).isdisjoint(
                second[field]
            )
        )


# ============================================================
# MATCHED CLASSIFICATION METRICS
# ============================================================

def safe_divide(numerator, denominator):

    return (

        float(numerator / denominator)

        if denominator > 0

        else 0.0
    )


def classification_metrics(gold, predicted):

    gold = np.asarray(
        gold,
        dtype=bool
    )

    predicted = np.asarray(
        predicted,
        dtype=bool
    )

    require(

        "Metric dimensions reproduced",

        gold.shape == predicted.shape
    )

    tp = np.sum(

        gold & predicted,

        axis=0
    )

    fp = np.sum(

        ~gold & predicted,

        axis=0
    )

    fn = np.sum(

        gold & ~predicted,

        axis=0
    )

    denominator = (
        2 * tp + fp + fn
    )

    label_f1 = np.divide(

        2 * tp,

        denominator,

        out=np.zeros(
            len(tp),
            dtype=float
        ),

        where=denominator > 0
    )

    return {

        "micro_precision": safe_divide(

            tp.sum(),

            (tp + fp).sum()
        ),

        "micro_recall": safe_divide(

            tp.sum(),

            (tp + fn).sum()
        ),

        "micro_f1": safe_divide(

            2 * tp.sum(),

            denominator.sum()
        ),

        "macro_f1": float(
            label_f1.mean()
        ),

        "exact_set_accuracy": float(

            np.all(

                gold == predicted,

                axis=1

            ).mean()
        ),

        "empty_prediction_rate": float(

            (

                predicted.sum(axis=1) == 0

            ).mean()
        )
    }


def evaluate(gold, predicted, context):

    parent = classification_metrics(

        gold[:, :9],

        predicted[:, :9]
    )

    child = classification_metrics(

        gold[:, 9:],

        predicted[:, 9:]
    )

    return {

        **context,

        "records": len(gold),

        **{

            f"parent_{key}": value

            for key, value in parent.items()
        },

        **{

            f"child_{key}": value

            for key, value in child.items()
        }
    }


def per_label_metrics(
    gold,
    predicted,
    target_names,
    seed,
    strategy
):

    for index, target in enumerate(target_names):

        y = gold[:, index].astype(bool)

        p = predicted[:, index].astype(bool)

        tp = int(
            (y & p).sum()
        )

        fp = int(
            (~y & p).sum()
        )

        fn = int(
            (y & ~p).sum()
        )

        LABEL_RECORDS.append({

            "model_id": "A06",

            "configuration": f"A06_{strategy}",

            "seed": seed,

            "target_index": index,

            "target": target,

            "level": (

                "parent"

                if index < 9

                else "child"
            ),

            "records": len(y),

            "positive_support": int(
                y.sum()
            ),

            "predicted_positive": int(
                p.sum()
            ),

            "true_positive": tp,

            "false_positive": fp,

            "false_negative": fn,

            "precision": safe_divide(
                tp,
                tp + fp
            ),

            "recall": safe_divide(
                tp,
                tp + fn
            ),

            "f1": safe_divide(
                2 * tp,
                2 * tp + fp + fn
            )
        })


# ============================================================
# VERIFY ALL LOCKS BEFORE ACCESSING DEVELOPMENT GOLD
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("11A3B | DISTILBERT OOF PERFORMANCE EVALUATION")
print("=" * 72)

for path, checksum in EXPECTED_HASHES.items():

    verify(path, checksum)

for path in OUTPUTS.values():

    require(

        f"New output artifact: {path.name}",

        not path.exists()
    )

lock = read_json(
    PREDICTION_LOCK
)

manifest = read_json(
    PREDICTION_MANIFEST
)

selection = read_json(
    SELECTION_LOCK
)

require(

    "Original prediction lock alignment",

    manifest["prediction_lock_sha256"]

    == sha256(PREDICTION_LOCK)
)

require(

    "Source configuration selection lock",

    lock["source_selection_lock_sha256"]

    == sha256(SELECTION_LOCK)
)

require(

    "Complete crossfit training population",

    lock["crossfit_fits"]

    == manifest["successful_crossfit_fits"]

    == 27
)

require(

    "Approved repeat seeds",

    lock["training_seeds"]

    == SEEDS
)

require(

    "No previous threshold reselection",

    lock["threshold_reselection_performed"]
    is False
)

require(

    "Predictions locked before holdout evaluation",

    lock["holdout_gold_loaded"] is False

    and lock["outcome_evaluation_performed"]
    is False
)

threshold_register = pd.read_csv(

    verify_artifact(

        selection["selected_thresholds"]
    )
)

configuration_register = pd.read_csv(

    verify_artifact(

        selection["selected_configurations"]
    )
)

require(

    "Complete threshold register",

    len(threshold_register) == 2352
)

require(

    "Complete selected configuration register",

    len(configuration_register) == 12
)

print("\nCrossfit prediction lock: VERIFIED")
print("Original configuration selection: VERIFIED")
print("Original threshold register: VERIFIED")


# ============================================================
# VERIFY ALL 27 JOB ARTIFACTS
# ============================================================

jobs = {}

reference_targets = None

for entry in lock["jobs"]:

    job = entry["job"]

    outer = job["outer_fold"]

    crossfit = job["crossfit_fold"]

    seed = job["seed"]

    key = (
        outer,
        crossfit,
        seed
    )

    require(

        "Unique registered crossfit job",

        key not in jobs
    )

    require(

        "Approved crossfit context",

        (outer, crossfit) in EXPECTED_COUNTS

        and seed in SEEDS
    )

    require(

        "Registered A06 crossfit model",

        job["model_id"] == "A06"

        and job["stage"] == "crossfit"
    )

    selected = configuration_register.loc[

        configuration_register[
            "outer_fold"
        ].eq(outer)

        & configuration_register[
            "crossfit_fold"
        ].eq(crossfit)

        & configuration_register[
            "scope"
        ].eq("nested_tuning")
    ]

    require(

        "Unique selected crossfit configuration",

        len(selected) == 1
    )

    row = selected.iloc[0]

    require(

        "Original selected hyperparameters",

        row["configuration_id"]

        == job["configuration_id"]

        and float(row["learning_rate"])

        == job["learning_rate"]

        and row["weighting"]

        == job["weighting"]
    )

    job_lock_path = verify_artifact(

        entry["job_lock"]
    )

    job_lock = read_json(
        job_lock_path
    )

    require(

        "Crossfit job lock identity",

        job_lock["job"] == job
    )

    for record in job_lock["artifacts"]:

        path = (

            job_lock_path.parent

            / record["filename"]
        )

        verify(
            path,
            record["sha256"]
        )

        require(

            "Job artifact size reproduced",

            path.stat().st_size

            == record["size_bytes"]
        )

    prediction_path = verify_artifact(

        entry["predictions"]
    )

    metadata = pd.read_csv(

        verify_artifact(
            entry["alignment"]
        ),

        dtype=str,

        keep_default_na=False
    )

    expected_train, expected_holdout = (

        EXPECTED_COUNTS[(outer, crossfit)]
    )

    require(

        "Original crossfit population",

        len(metadata) == expected_holdout

        and job["expected_training_records"]

        == expected_train

        and job["expected_holdout_records"]

        == expected_holdout
    )

    require(

        "Unique prediction identifiers",

        metadata["requirementID"].is_unique
    )

    require(

        "Prediction row order",

        np.array_equal(

            metadata[
                "prediction_row_index"
            ].astype(int).to_numpy(),

            np.arange(len(metadata))
        )
    )

    require(

        "Prediction metadata context",

        metadata["outer_fold"].astype(int).eq(
            outer
        ).all()

        and metadata[
            "crossfit_fold"
        ].astype(int).eq(
            crossfit
        ).all()

        and metadata["seed"].astype(int).eq(
            seed
        ).all()

        and metadata["role"].eq(
            "development_oof"
        ).all()
    )

    with np.load(

        prediction_path,

        allow_pickle=False

    ) as archive:

        probabilities = archive[
            "probabilities"
        ].copy()

        predictions = archive[
            "predictions"
        ].copy()

        thresholds = archive[
            "thresholds"
        ].copy()

        targets = archive[
            "target_columns"
        ].tolist()

        trainable = archive[
            "trainable"
        ].copy().astype(bool)

        prevalence = archive[
            "training_prevalence"
        ].copy()

        require(

            "Original threshold strategy order",

            archive["strategies"].tolist()

            == list(STRATEGIES)
        )

    if reference_targets is None:

        reference_targets = targets

    require(

        "Consistent 49-target taxonomy",

        targets == reference_targets

        and len(targets) == 49
    )

    require(

        "Complete locked prediction dimensions",

        probabilities.shape

        == (expected_holdout, 49)

        and predictions.shape

        == (4, expected_holdout, 49)

        and thresholds.shape == (4, 49)
    )

    require(

        "Valid probability values",

        np.isfinite(probabilities).all()

        and (

            (probabilities >= 0)

            & (probabilities <= 1)

        ).all()
    )

    for index, strategy in enumerate(

        STRATEGIES.values()
    ):

        rows = threshold_register.loc[

            threshold_register[
                "outer_fold"
            ].eq(outer)

            & threshold_register[
                "crossfit_fold"
            ].eq(crossfit)

            & threshold_register[
                "scope"
            ].eq("nested_tuning")

            & threshold_register[
                "strategy"
            ].eq(strategy)

        ].sort_values("target_index")

        require(

            "Threshold target identities",

            rows["target"].tolist()

            == targets

            and rows["target_index"].tolist()

            == list(range(49))
        )

        require(

            "Original selected thresholds reproduced",

            np.array_equal(

                rows["threshold"].to_numpy(
                    dtype=float
                ),

                thresholds[index]
            )
        )

        require(

            "Original threshold trainability",

            np.array_equal(

                rows["trainable"].astype(str)

                .str.lower().eq("true").to_numpy(),

                trainable
            )
        )

    require(

        "Binary predictions reproduced",

        np.array_equal(

            predictions,

            (

                probabilities[None, :, :]

                >= thresholds[:, None, :]

            ).astype(np.uint8)
        )
    )

    require(

        "Constant target probability reproduction",

        np.all(

            probabilities[:, ~trainable]

            == prevalence[~trainable]
        )
    )

    jobs[key] = {

        "job": job,

        "metadata": metadata,

        "predictions": predictions,

        "trainable": trainable,

        "prevalence": prevalence
    }

expected_keys = {

    (outer, crossfit, seed)

    for outer, crossfit in EXPECTED_COUNTS

    for seed in SEEDS
}

require(

    "Complete 27-job identity register",

    set(jobs) == expected_keys
)

require(

    "Complete three-seed OOF prediction population",

    sum(

        len(item["metadata"])

        for item in jobs.values()

    ) == 7719
)

print("27 crossfit prediction artifacts: VERIFIED")
print("All locked thresholds reproduced: PASS")


# ============================================================
# ACCESS AUTHORIZED DEVELOPMENT GOLD AFTER LOCK
# ============================================================

spec = importlib.util.spec_from_file_location(

    "dshc_transformer_guard",

    LOADER_PATH
)

loader_module = importlib.util.module_from_spec(
    spec
)

sys.modules[spec.name] = loader_module

spec.loader.exec_module(loader_module)

GuardedTransformerLoader = (

    loader_module.GuardedTransformerLoader
)

print("\nDevelopment outcome evaluation: AUTHORIZED")

print("Opening verified outer development populations")

gold_by_fold = {}

for outer in [1, 2, 3]:

    loader = GuardedTransformerLoader(

        "A06",

        outer
    )

    # The outer training population contains the
    # crossfit holdout outcomes used for OOF scoring.
    # No outer test partition is requested.

    development = loader.load_fit("outer")

    require(

        "Development taxonomy alignment",

        list(development.targets.columns)

        == reference_targets
    )

    full_metadata = (

        development.metadata.reset_index(
            drop=True
        )
    )

    full_gold = development.targets.to_numpy(
        dtype=int
    )

    require(

        "Binary development labels",

        np.isin(full_gold, [0, 1]).all()
    )

    lookup = {

        str(identifier): index

        for index, identifier in enumerate(

            full_metadata["requirementID"]
        )
    }

    require(

        "Unique development identifiers",

        len(lookup) == len(full_metadata)
    )

    seen = []

    for crossfit in [1, 2, 3]:

        text_only = loader.load_holdout_features(

            crossfit
        )

        expected_metadata = (

            text_only.metadata.reset_index(
                drop=True
            )
        )

        expected_ids = (

            expected_metadata["requirementID"]

            .astype(str).tolist()
        )

        require(

            "Complete holdout identifiers",

            all(

                identifier in lookup

                for identifier in expected_ids
            )
        )

        require(

            "Nonoverlapping crossfit holdouts",

            set(seen).isdisjoint(expected_ids)
        )

        seen.extend(expected_ids)

        positions = np.asarray([

            lookup[identifier]

            for identifier in expected_ids

        ], dtype=int)

        holdout_gold = full_gold[
            positions
        ]

        fit_mask = np.ones(

            len(full_metadata),

            dtype=bool
        )

        fit_mask[positions] = False

        fit_metadata = full_metadata.loc[
            fit_mask
        ]

        fit_gold = full_gold[
            fit_mask
        ]

        check_isolation(

            fit_metadata,

            expected_metadata
        )

        positive = fit_gold.sum(
            axis=0
        )

        expected_trainable = (

            (positive > 0)

            & (positive < len(fit_gold))
        )

        for seed in SEEDS:

            item = jobs[

                (outer, crossfit, seed)
            ]

            for field in [

                "requirementID",

                "projectID",

                "leakage_group"
            ]:

                require(

                    f"Gold-prediction alignment: {field}",

                    item["metadata"][
                        field
                    ].tolist()

                    == expected_metadata[
                        field
                    ].astype(str).tolist()
                )

            require(

                "Original crossfit trainability reproduced",

                np.array_equal(

                    item["trainable"],

                    expected_trainable
                )
            )

            require(

                "Original crossfit prevalence reproduced",

                np.allclose(

                    item["prevalence"],

                    positive / len(fit_gold),

                    rtol=0,

                    atol=1e-7
                )
            )

        gold_by_fold[

            (outer, crossfit)

        ] = holdout_gold

    require(

        "Complete outer development OOF coverage",

        len(seen)

        == len(set(seen))

        == len(full_metadata)

        and set(seen) == set(lookup)
    )

    print(

        f"Outer {outer} | "

        f"Gold alignment={len(seen)} | PASS"
    )


# ============================================================
# CROSSFIT, OUTER-FOLD AND POOLED EVALUATION
# ============================================================

print("\nEvaluating all three seeds and four strategies")

for seed in SEEDS:

    for strategy_index, strategy in enumerate(
        STRATEGIES
    ):

        pooled_gold = []

        pooled_predictions = []

        for outer in [1, 2, 3]:

            outer_gold = []

            outer_predictions = []

            for crossfit in [1, 2, 3]:

                gold = gold_by_fold[

                    (outer, crossfit)
                ]

                item = jobs[

                    (outer, crossfit, seed)
                ]

                predicted = item[

                    "predictions"

                ][strategy_index]

                context = {

                    "model_id": "A06",

                    "configuration": (

                        f"A06_{strategy}"
                    ),

                    "threshold_strategy": strategy,

                    "seed": seed,

                    "evaluation_scope": "crossfit",

                    "outer_fold": outer,

                    "crossfit_fold": crossfit,

                    "analysis_role": "EXPLORATORY"
                }

                METRIC_RECORDS.append(

                    evaluate(

                        gold,

                        predicted,

                        context
                    )
                )

                outer_gold.append(
                    gold
                )

                outer_predictions.append(
                    predicted
                )

            outer_gold = np.concatenate(

                outer_gold,

                axis=0
            )

            outer_predictions = np.concatenate(

                outer_predictions,

                axis=0
            )

            METRIC_RECORDS.append(

                evaluate(

                    outer_gold,

                    outer_predictions,

                    {

                        "model_id": "A06",

                        "configuration": (

                            f"A06_{strategy}"
                        ),

                        "threshold_strategy": strategy,

                        "seed": seed,

                        "evaluation_scope": "outer",

                        "outer_fold": outer,

                        "crossfit_fold": None,

                        "analysis_role": "EXPLORATORY"
                    }
                )
            )

            pooled_gold.append(
                outer_gold
            )

            pooled_predictions.append(
                outer_predictions
            )

        pooled_gold = np.concatenate(

            pooled_gold,

            axis=0
        )

        pooled_predictions = np.concatenate(

            pooled_predictions,

            axis=0
        )

        require(

            "Complete pooled OOF population per seed",

            len(pooled_gold) == 2573
        )

        METRIC_RECORDS.append(

            evaluate(

                pooled_gold,

                pooled_predictions,

                {

                    "model_id": "A06",

                    "configuration": (

                        f"A06_{strategy}"
                    ),

                    "threshold_strategy": strategy,

                    "seed": seed,

                    "evaluation_scope": "pooled",

                    "outer_fold": None,

                    "crossfit_fold": None,

                    "analysis_role": "EXPLORATORY"
                }
            )
        )

        per_label_metrics(

            pooled_gold,

            pooled_predictions,

            reference_targets,

            seed,

            strategy
        )

    print(
        f"Seed {seed} | All four strategies evaluated | PASS"
    )


# ============================================================
# THREE-SEED DESCRIPTIVE SUMMARY
# ============================================================

metrics = pd.DataFrame(
    METRIC_RECORDS
)

labels = pd.DataFrame(
    LABEL_RECORDS
)

pooled = metrics.loc[

    metrics["evaluation_scope"].eq(
        "pooled"
    )
].copy()

reference = metrics.loc[

    metrics["seed"].eq(42)
].copy()

metric_columns = [

    name

    for name in metrics.columns

    if name.startswith(
        ("parent_", "child_")
    )
]

summary_records = []

for strategy in STRATEGIES:

    subset = pooled.loc[

        pooled["threshold_strategy"].eq(
            strategy
        )
    ]

    require(

        "Three independent training seed results",

        sorted(subset["seed"].tolist())

        == SEEDS
    )

    row = {

        "model_id": "A06",

        "configuration": (
            f"A06_{strategy}"
        ),

        "threshold_strategy": strategy,

        "seeds": 3,

        "records_per_seed": 2573
    }

    for name in metric_columns:

        row[f"mean_{name}"] = float(

            subset[name].mean()
        )

        row[f"std_{name}"] = float(

            subset[name].std(ddof=1)
        )

        row[f"min_{name}"] = float(

            subset[name].min()
        )

        row[f"max_{name}"] = float(

            subset[name].max()
        )

    summary_records.append(row)

summary = pd.DataFrame(
    summary_records
)

require(

    "Expected crossfit metric profiles",

    metrics["evaluation_scope"].eq(
        "crossfit"
    ).sum() == 108
)

require(

    "Expected outer metric profiles",

    metrics["evaluation_scope"].eq(
        "outer"
    ).sum() == 36
)

require(

    "Expected pooled metric profiles",

    len(pooled) == 12
)

require(

    "Complete metric profile register",

    len(metrics) == 156
)

require(

    "Reference seed metric profiles",

    len(reference) == 52
)

require(

    "Complete per-label profiles",

    len(labels) == 588
)

require(

    "Four seed-summary configurations",

    len(summary) == 4
)


# ============================================================
# SAVE EVALUATION ARTIFACTS
# ============================================================

save_csv(

    OUTPUTS["metrics"],

    metrics
)

save_csv(

    OUTPUTS["seed_summary"],

    summary
)

save_csv(

    OUTPUTS["per_label"],

    labels
)

save_csv(

    OUTPUTS["reference_seed"],

    reference
)

evaluation_lock = {

    "research_name": "DSHC",

    "phase": 13,

    "stage": "11A3B",

    "model_id": "A06",

    "analysis_role": "EXPLORATORY",

    "reference_seed": 42,

    "training_seeds": SEEDS,

    "source_prediction_lock_sha256": (

        sha256(PREDICTION_LOCK)
    ),

    "source_selection_lock_sha256": (

        sha256(SELECTION_LOCK)
    ),

    "metric_profiles": 156,

    "seed_summary_profiles": 4,

    "per_label_profiles": 588,

    "best_seed_selected": False,

    "threshold_reselection_performed": False,

    "individual_gold_labels_exported": False,

    "artifacts": [

        artifact(OUTPUTS[name])

        for name in [

            "metrics",

            "seed_summary",

            "per_label",

            "reference_seed"
        ]
    ]
}

save_json(

    OUTPUTS["lock"],

    evaluation_lock
)

evaluation_manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "stage": "11A3B",

    "script": Path(__file__).name,

    "script_sha256": sha256(
        Path(__file__)
    ),

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "analysis_role": "EXPLORATORY",

    "model_id": "A06",

    "training_seeds": SEEDS,

    "reference_seed": 42,

    "development_oof_slots_per_seed": 2573,

    "total_prediction_slots": 7719,

    "evaluated_threshold_specific_records": 30876,

    "metric_profiles": len(metrics),

    "per_label_profiles": len(labels),

    "seed_summary_profiles": len(summary),

    "evaluation_lock_sha256": (

        sha256(OUTPUTS["lock"])
    ),

    "development_oof_outcomes_evaluated": True,

    "individual_gold_labels_exported": False,

    "additional_model_training": False,

    "threshold_reselection_performed": False,

    "best_seed_selected": False,

    "primary_classifier_selected": False,

    "outer_test_outcomes_accessed": False,

    "frozen_artifacts_modified": False,

    "validation_checks": CHECKS,

    "failed_validation_checks": 0,

    "execution_seconds": (

        perf_counter() - START
    ),

    "verified_inputs": {

        str(path.relative_to(ROOT)): checksum

        for path, checksum in (
            EXPECTED_HASHES.items()
        )
    },

    "exported_artifacts": [

        artifact(path)

        for name, path in OUTPUTS.items()

        if name != "manifest"
    ]
}

save_json(

    OUTPUTS["manifest"],

    evaluation_manifest
)


# ============================================================
# COMPACT FINAL REPORT
# ============================================================

print("\n" + "=" * 72)
print("11A3B | FINAL DISTILBERT OOF EVALUATION")
print("=" * 72)

print("Verified crossfit fits          : 27")
print("Evaluated training seeds        : 3")
print("Threshold strategies            : 4")
print("Total metric profiles           : 156")
print("Reference seed metric profiles  : 52")
print("Individual target profiles     : 588")
print("Seed summary profiles           : 4")
print(f"Validation checks               : {CHECKS}")
print("Failed validation checks        : 0")

print("\nPOOLED CHILD-LEVEL PERFORMANCE BY SEED")

print(

    pooled[[

        "configuration",

        "seed",

        "child_micro_f1",

        "child_macro_f1",

        "child_exact_set_accuracy",

        "child_empty_prediction_rate"

    ]].to_string(

        index=False,

        float_format=lambda value: (
            f"{value:.6f}"
        )
    )
)

print("\nTHREE-SEED PERFORMANCE SUMMARY")

print(

    summary[[

        "configuration",

        "mean_child_micro_f1",

        "std_child_micro_f1",

        "mean_child_macro_f1",

        "mean_child_empty_prediction_rate"

    ]].to_string(

        index=False,

        float_format=lambda value: (
            f"{value:.6f}"
        )
    )
)

print("\nRESEARCH STATUS")
print("Three-seed OOF evaluation      : COMPLETED")
print("Reference seed                 : 42")
print("Development outcomes evaluated : YES")
print("Additional training             : NO")
print("Threshold reselection           : NO")
print("Best seed selected              : NO")
print("Primary classifier selected     : NO")
print("Outer test outcomes accessed    : NO")
print("Frozen artifacts modified       : NO")

print("\nEVALUATION LOCK CHECKSUM")

print(
    sha256(OUTPUTS["lock"])
)

print("\nMANIFEST CHECKSUM")

print(
    sha256(OUTPUTS["manifest"])
)

print("=" * 72)
print("11A3B | DISTILBERT OOF EVALUATION COMPLETED")
print("=" * 72)
