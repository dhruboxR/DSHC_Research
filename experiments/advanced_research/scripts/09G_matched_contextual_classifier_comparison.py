from pathlib import Path
from datetime import datetime, timezone
from itertools import combinations
from time import perf_counter

import hashlib
import json

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# DSHC RESEARCH
# PHASE 13 | ADVANCED DSHC RESEARCH
# 09G | MATCHED CONTEXTUAL CLASSIFIER COMPARISON
# ============================================================

STARTED = perf_counter()

ROOT = Path(__file__).resolve().parents[3]
ADV = ROOT / "experiments/advanced_research"

V = ADV / "outputs/validated"
T = ADV / "outputs/tables"
P = ADV / "outputs/predictions"
F = ADV / "outputs/figures"

MODELS = ["A01", "A02", "A03", "A04", "A05"]

STRATEGIES = ["F05", "GT", "LT", "PL"]

FOLDS = [1, 2, 3]

EXPECTED = {
    1: 860,
    2: 934,
    3: 779
}

KEYS = [
    "requirementID",
    "projectID",
    "leakage_group"
]

MATCH_KEYS = [
    "outer_fold",
    "crossfit_fold",
    *KEYS
]

NAMES = {
    "A01": "TF-IDF LR",
    "A02": "TF-IDF SVM",
    "A03": "MiniLM LR",
    "A04": "MiniLM SVM",
    "A05": "DistilBERT LR"
}

CHECKS = []
VERIFIED = {}

OUTPUTS = {

    "pooled":
        T / "09G_pooled_classifier_comparison.csv",

    "fold_stability":
        T / "09G_classifier_fold_stability.csv",

    "threshold_contributions":
        T / "09G_threshold_optimization_contributions.csv",

    "matched_comparisons":
        T / "09G_matched_classifier_comparisons.csv",

    "prediction_agreement":
        T / "09G_matched_prediction_agreement.csv",

    "all_metrics":
        T / "09G_integrated_development_metrics.csv",

    "figure1_png":
        F / "09G_01_contextual_classifier_performance.png",

    "figure1_pdf":
        F / "09G_01_contextual_classifier_performance.pdf",

    "figure2_png":
        F / "09G_02_threshold_optimization_comparison.png",

    "figure2_pdf":
        F / "09G_02_threshold_optimization_comparison.pdf",

    "manifest":
        V / "09G_matched_contextual_classifier_comparison_manifest.json"
}


# ============================================================
# VALIDATION UTILITIES
# ============================================================

def require(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed
    })

    if not passed:
        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def relative(path):

    return str(
        Path(path).resolve().relative_to(ROOT)
    )


def verify(path, expected):

    path = Path(path)

    require(
        f"Artifact available: {path.name}",
        path.is_file()
    )

    actual = sha256(path)

    require(
        f"Artifact checksum: {path.name}",
        actual == expected
    )

    VERIFIED[relative(path)] = actual

    return path


def read_json(path):

    with Path(path).open(
        encoding="utf-8"
    ) as file:
        return json.load(file)


def artifact(path):

    return {
        "path": relative(path),
        "sha256": sha256(path),
        "size_bytes": Path(path).stat().st_size
    }


def is_digest(value):

    return (
        isinstance(value, str)
        and len(value) == 64
        and all(
            char in "0123456789abcdef"
            for char in value.lower()
        )
    )


def recover_inventory(document):

    entries = []

    def walk(value):

        if isinstance(value, dict):

            path = value.get(
                "path",
                value.get("relative_path")
            )

            digest = value.get(
                "sha256",
                value.get("checksum")
            )

            if (
                isinstance(path, str)
                and is_digest(digest)
            ):
                entries.append((path, digest))

            for key, item in value.items():

                if is_digest(item):
                    entries.append((key, item))

                walk(item)

        elif isinstance(value, list):

            for item in value:
                walk(item)

    walk(document)

    return entries


def verified_source(path, documents):

    path = Path(path).resolve()

    hashes = set()

    for document in documents:

        for name, digest in recover_inventory(document):

            candidate = Path(name)

            possibilities = (
                [candidate]
                if candidate.is_absolute()
                else [
                    ROOT / candidate,
                    ADV / candidate,
                    ADV / "outputs" / candidate
                ]
            )

            if any(
                item.resolve() == path
                for item in possibilities
            ):
                hashes.add(digest)

    require(
        f"Unique registered artifact hash: {path.name}",
        len(hashes) == 1
    )

    return verify(
        path,
        next(iter(hashes))
    )


def find_registered(pattern, expected):

    matches = [
        path
        for path in V.glob(pattern)
        if sha256(path) == expected
    ]

    require(
        f"Unique registered artifact: {pattern}",
        len(matches) == 1
    )

    return verify(
        matches[0],
        expected
    )


def save_csv(path, frame):

    with Path(path).open(
        "x",
        encoding="utf-8"
    ) as file:

        frame.to_csv(file, index=False)


# ============================================================
# START
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("09G | MATCHED CONTEXTUAL CLASSIFIER COMPARISON")
print("=" * 72)

for path in OUTPUTS.values():

    require(
        f"Output does not already exist: {path.name}",
        not path.exists()
    )


# ============================================================
# VERIFIED CLASSIFIER REGISTER
# ============================================================

REGISTER = {

    "A01": {
        "prefix": "08B2",

        "manifest":
            "bf30b300899dcdd351b4953db5b16f5bc"
            "155121bf4bc83fa15afe8eb9302d1cb",

        "lock":
            "ba50fcd93d0436be16901853beb5d5e5f"
            "14d5cfa044c5b12bca5b0fe71dfea32"
    },

    "A02": {
        "prefix": "08C2",

        "manifest":
            "3809da9a16285a1454652ea1ef920e7e9"
            "fb8d27bcd5907aa8e23a935e15d8116",

        "lock":
            "190fd6403a84ae6ae0a68dedfd1be8cc3"
            "8e855c89d42f0734b6648626acd0dc9"
    },

    "A03": {
        "prefix": "09D2",

        "manifest":
            "3156a4003ee15fa209fdac0639b95f770"
            "24185921553a63d254c32023e38c161",

        "lock":
            "6c7ebadd486b7b7682b35b70d47e38735"
            "c1e7c90ade825118c1a727f1bdcb09d"
    },

    "A04": {
        "prefix": "09E2",

        "manifest":
            "6154d69098b4b45ab1116963686e91a9"
            "9ad1a185681d4d4a6f5ea69dad0664c1",

        "lock":
            "8c77d5392deeeb25c3304ce8f2937587"
            "dabbcdddfd47db8567bc36476a2003c4"
    },

    "A05": {
        "prefix": "09F2",

        "manifest":
            "9933b168106291337b3113bad62a4b086"
            "e08e537957301cb7e1703745774550b",

        "lock":
            "190a8cfd2cfb75e419847afb7b4d740abe"
            "3dc94205af0e1595560cfde0130b7b"
    }
}

DOCUMENTS = {}
METRIC_FRAMES = []

PREDICTIONS = {}

REFERENCE_TARGETS = None
REFERENCE_METADATA = {}

METRIC_COLUMNS = [
    "micro_precision",
    "micro_recall",
    "micro_f1",
    "macro_f1",
    "exact_set_accuracy",
    "empty_prediction_rate"
]

ALL_METRIC_COLUMNS = [
    f"{level}_{metric}"
    for level in ["parent", "child"]
    for metric in METRIC_COLUMNS
]


# ============================================================
# VERIFY SOURCE MODEL MANIFESTS AND LOCKS
# ============================================================

for model_id in MODELS:

    entry = REGISTER[model_id]

    prefix = entry["prefix"]

    manifest_path = find_registered(
        f"{prefix}_*manifest.json",
        entry["manifest"]
    )

    lock_path = find_registered(
        f"{prefix}_*lock.json",
        entry["lock"]
    )

    manifest = read_json(manifest_path)

    lock = read_json(lock_path)

    DOCUMENTS[model_id] = [
        manifest,
        lock
    ]

    for document in [manifest, lock]:

        if "heldout_outcomes_loaded" in document:

            require(
                f"{model_id}: held-out outcomes excluded",
                document["heldout_outcomes_loaded"] is False
            )

        if "outer_test_predictions_generated" in document:

            require(
                f"{model_id}: no outer test predictions",
                document[
                    "outer_test_predictions_generated"
                ] is False
            )

    metrics_path = verified_source(
        T / f"{prefix}_{model_id}_development_oof_metrics.csv",
        DOCUMENTS[model_id]
    )

    metrics = pd.read_csv(metrics_path)

    require(
        f"{model_id}: source metric profiles",
        len(metrics) == 52
    )

    require(
        f"{model_id}: complete classification metrics",
        set(ALL_METRIC_COLUMNS).issubset(metrics.columns)
    )

    metrics["model_id"] = model_id

    metrics["model_name"] = NAMES[model_id]

    metrics["strategy"] = metrics[
        "configuration"
    ].str.rsplit("_", n=1).str[-1]

    require(
        f"{model_id}: threshold configurations",
        set(metrics["configuration"])
        == {
            f"{model_id}_{strategy}"
            for strategy in STRATEGIES
        }
    )

    # Normalize evaluation scopes using explicit fold identities.

    outer = pd.to_numeric(
        metrics["outer_fold"],
        errors="coerce"
    )

    crossfit = pd.to_numeric(
        metrics["crossfit_fold"],
        errors="coerce"
    )

    metrics["scope"] = np.select(

        [
            outer.isin(FOLDS) & crossfit.isin(FOLDS),
            outer.isin(FOLDS)
        ],

        [
            "crossfit",
            "outer"
        ],

        default="pooled"
    )

    counts = metrics["scope"].value_counts().to_dict()

    require(
        f"{model_id}: evaluation scope reconciliation",
        counts == {
            "crossfit": 36,
            "outer": 12,
            "pooled": 4
        }
    )

    require(
        f"{model_id}: valid metric range",
        np.isfinite(
            metrics[ALL_METRIC_COLUMNS].to_numpy(dtype=float)
        ).all()
        and (
            (
                metrics[ALL_METRIC_COLUMNS] >= 0
            ) & (
                metrics[ALL_METRIC_COLUMNS] <= 1
            )
        ).all().all()
    )

    METRIC_FRAMES.append(metrics)

    print(
        f"{model_id} | "
        "Manifest=VERIFIED | "
        "Prediction lock=VERIFIED"
    )


# ============================================================
# MATCHED LOCKED PREDICTIONS
# ============================================================

print("\nValidating matched prediction populations")

prediction_record_count = 0

for model_id in MODELS:

    prefix = REGISTER[model_id]["prefix"]

    model_frames = []

    for fold in FOLDS:

        path = verified_source(
            P / (
                f"{prefix}_{model_id}_outer_{fold:02d}"
                "_development_oof_predictions.csv"
            ),
            DOCUMENTS[model_id]
        )

        header = pd.read_csv(
            path,
            nrows=0
        ).columns.tolist()

        targets = [
            column
            for column in header
            if column.startswith("pred__")
        ]

        require(
            f"{model_id}: 49 predicted taxonomy targets",
            len(targets) == 49
        )

        if REFERENCE_TARGETS is None:
            REFERENCE_TARGETS = targets

        require(
            "Identical taxonomy column ordering",
            targets == REFERENCE_TARGETS
        )

        frame = pd.read_csv(
            path,

            usecols=[
                *MATCH_KEYS,
                "configuration",
                "role",
                *targets
            ],

            dtype={
                column: str
                for column in KEYS
            }
        )

        require(
            "Development-only prediction role",
            frame["role"].eq(
                "development_oof"
            ).all()
        )

        require(
            "Exact outer prediction population",
            len(frame) == 4 * EXPECTED[fold]
        )

        require(
            "Locked outer-fold identity",
            frame["outer_fold"].eq(fold).all()
        )

        require(
            "Valid crossfit identities",
            frame["crossfit_fold"].isin(FOLDS).all()
        )

        require(
            "Binary prediction values",
            np.isin(
                frame[targets].to_numpy(),
                [0, 1]
            ).all()
        )

        prediction_record_count += len(frame)

        model_frames.append(frame)

    combined = pd.concat(
        model_frames,
        ignore_index=True
    )

    require(
        f"{model_id}: complete prediction slots",
        len(combined) == 10292
    )

    for strategy in STRATEGIES:

        configuration = f"{model_id}_{strategy}"

        subset = combined.loc[
            combined["configuration"].eq(configuration)
        ].sort_values(
            MATCH_KEYS
        ).reset_index(drop=True)

        require(
            f"{configuration}: complete slot count",
            len(subset) == 2573
        )

        require(
            f"{configuration}: unique outer requirement slots",
            not subset.duplicated(
                ["outer_fold", "requirementID"]
            ).any()
        )

        metadata = subset[MATCH_KEYS].copy()

        if strategy not in REFERENCE_METADATA:

            REFERENCE_METADATA[strategy] = metadata

        require(
            f"{configuration}: matched population",
            metadata.equals(
                REFERENCE_METADATA[strategy]
            )
        )

        require(
            "Threshold variants use identical populations",
            metadata.equals(
                REFERENCE_METADATA["F05"]
            )
        )

        PREDICTIONS[configuration] = (
            subset[REFERENCE_TARGETS]
            .to_numpy(dtype=bool)
        )

    print(
        f"{model_id} | "
        "Development slots=2573 | "
        "Configurations=4 | PASS"
    )

    del model_frames, combined

require(
    "Complete prediction record reconciliation",
    prediction_record_count == 51460
)

require(
    "Twenty matched prediction configurations",
    len(PREDICTIONS) == 20
)

require(
    "Nine parent target columns",
    all(
        name.startswith("pred__parent__")
        for name in REFERENCE_TARGETS[:9]
    )
)

require(
    "Forty child target columns",
    all(
        name.startswith("pred__child__")
        for name in REFERENCE_TARGETS[9:]
    )
)


# ============================================================
# INTEGRATED PERFORMANCE PROFILES
# ============================================================

metrics = pd.concat(
    METRIC_FRAMES,
    ignore_index=True
)

require(
    "Complete source metric profiles",
    len(metrics) == 260
)

pooled = metrics.loc[
    metrics["scope"].eq("pooled")
].copy()

outer_metrics = metrics.loc[
    metrics["scope"].eq("outer")
].copy()

require(
    "Twenty pooled metric profiles",
    len(pooled) == 20
)

require(
    "Sixty outer-fold metric profiles",
    len(outer_metrics) == 60
)

require(
    "Pooled record count",
    pooled["records"].eq(2573).all()
)

for _, row in pooled.iterrows():

    configuration = row["configuration"]

    predicted = PREDICTIONS[configuration]

    for level, values in [
        ("parent", predicted[:, :9]),
        ("child", predicted[:, 9:])
    ]:

        empty_rate = float(
            (~values.any(axis=1)).mean()
        )

        require(
            f"{configuration}: {level} empty-rate reproduction",
            abs(
                empty_rate
                - float(row[f"{level}_empty_prediction_rate"])
            ) <= 1e-10
        )

pooled["analysis_role"] = "EXPLORATORY"

pooled = pooled.sort_values(
    ["model_id", "strategy"]
).reset_index(drop=True)


# ============================================================
# FOLD STABILITY
# ============================================================

stability_rows = []

for model_id in MODELS:

    for strategy in STRATEGIES:

        subset = outer_metrics.loc[
            outer_metrics["configuration"].eq(
                f"{model_id}_{strategy}"
            )
        ]

        require(
            "Three matched outer metric profiles",
            set(
                subset["outer_fold"].astype(int)
            ) == set(FOLDS)
            and len(subset) == 3
        )

        subset = subset.sort_values(
            "outer_fold"
        )

        for metric in [
            "child_micro_f1",
            "child_macro_f1",
            "child_exact_set_accuracy"
        ]:

            values = subset[metric].to_numpy(
                dtype=float
            )

            stability_rows.append({

                "model_id": model_id,

                "strategy": strategy,

                "metric": metric,

                "fold_1": values[0],
                "fold_2": values[1],
                "fold_3": values[2],

                "mean": float(values.mean()),

                "sample_std": float(
                    values.std(ddof=1)
                ),

                "minimum": float(values.min()),

                "maximum": float(values.max()),

                "range": float(
                    values.max() - values.min()
                )
            })

stability = pd.DataFrame(stability_rows)


# ============================================================
# THRESHOLD OPTIMIZATION CONTRIBUTIONS
# ============================================================

def pooled_row(model_id, strategy):

    subset = pooled.loc[
        pooled["configuration"].eq(
            f"{model_id}_{strategy}"
        )
    ]

    require(
        "Unique pooled metric profile",
        len(subset) == 1
    )

    return subset.iloc[0]


threshold_rows = []

for model_id in MODELS:

    baseline = pooled_row(
        model_id,
        "F05"
    )

    for strategy in ["GT", "LT", "PL"]:

        tuned = pooled_row(
            model_id,
            strategy
        )

        before = float(
            baseline["child_micro_f1"]
        )

        after = float(
            tuned["child_micro_f1"]
        )

        threshold_rows.append({

            "model_id": model_id,

            "strategy": strategy,

            "fixed_micro_f1": before,

            "tuned_micro_f1": after,

            "absolute_micro_f1_gain":
                after - before,

            "relative_micro_f1_gain_percent":
                100 * (after - before) / before
                if before > 0
                else np.nan,

            "macro_f1_gain":
                tuned["child_macro_f1"]
                - baseline["child_macro_f1"],

            "exact_set_accuracy_gain":
                tuned["child_exact_set_accuracy"]
                - baseline["child_exact_set_accuracy"],

            "empty_prediction_reduction":
                baseline["child_empty_prediction_rate"]
                - tuned["child_empty_prediction_rate"]
        })

threshold_contributions = pd.DataFrame(
    threshold_rows
)


# ============================================================
# MATCHED MODEL COMPARISONS
# ============================================================

comparison_rows = []

for first, second in combinations(MODELS, 2):

    for strategy in STRATEGIES:

        baseline = pooled_row(first, strategy)

        candidate = pooled_row(second, strategy)

        result = {

            "first_model": first,

            "second_model": second,

            "threshold_strategy": strategy,

            "difference_direction": "SECOND_MINUS_FIRST",

            "analysis_role": "EXPLORATORY"
        }

        for metric in ALL_METRIC_COLUMNS:

            result[f"{metric}_delta"] = float(
                candidate[metric] - baseline[metric]
            )

        comparison_rows.append(result)

comparisons = pd.DataFrame(
    comparison_rows
)


# ============================================================
# PREDICTION AGREEMENT
# ============================================================

agreement_rows = []

for first, second in combinations(MODELS, 2):

    for strategy in STRATEGIES:

        a = PREDICTIONS[
            f"{first}_{strategy}"
        ][:, 9:]

        b = PREDICTIONS[
            f"{second}_{strategy}"
        ][:, 9:]

        require(
            "Identical prediction matrix dimensions",
            a.shape == b.shape == (2573, 40)
        )

        a_empty = ~a.any(axis=1)

        b_empty = ~b.any(axis=1)

        agreement_rows.append({

            "first_model": first,

            "second_model": second,

            "threshold_strategy": strategy,

            "records": len(a),

            "exact_child_agreement_rate":

                float(
                    np.all(a == b, axis=1).mean()
                ),

            "labelwise_disagreement_rate":

                float(
                    (a != b).mean()
                ),

            "both_empty":

                int(
                    (a_empty & b_empty).sum()
                ),

            "first_only_empty":

                int(
                    (a_empty & ~b_empty).sum()
                ),

            "second_only_empty":

                int(
                    (~a_empty & b_empty).sum()
                )
        })

agreement = pd.DataFrame(
    agreement_rows
)

require(
    "Matched comparison profile count",
    len(comparisons) == 40
)

require(
    "Prediction agreement profile count",
    len(agreement) == 40
)

require(
    "Threshold contribution profile count",
    len(threshold_contributions) == 15
)

require(
    "Fold stability profile count",
    len(stability) == 60
)

print("\nOriginal pooled prediction metrics: VERIFIED")
print("Matched classifier comparisons: COMPLETED")
print("Threshold contribution analysis: COMPLETED")
print("Prediction agreement analysis: COMPLETED")


# ============================================================
# SAVE RESULT TABLES
# ============================================================

save_csv(
    OUTPUTS["pooled"],
    pooled
)

save_csv(
    OUTPUTS["all_metrics"],
    metrics
)

save_csv(
    OUTPUTS["fold_stability"],
    stability
)

save_csv(
    OUTPUTS["threshold_contributions"],
    threshold_contributions
)

save_csv(
    OUTPUTS["matched_comparisons"],
    comparisons
)

save_csv(
    OUTPUTS["prediction_agreement"],
    agreement
)


# ============================================================
# PUBLICATION FIGURE SETTINGS
# ============================================================

plt.rcParams.update({

    "font.family": "serif",

    "font.size": 10,

    "axes.labelsize": 10,

    "axes.titlesize": 10,

    "legend.fontsize": 9,

    "axes.spines.top": False,

    "axes.spines.right": False,

    "pdf.fonttype": 42,

    "ps.fonttype": 42
})

x = np.arange(len(MODELS))

labels = [
    NAMES[model_id]
    for model_id in MODELS
]


# ============================================================
# FIGURE 1 | MATCHED CLASSIFIER PERFORMANCE
# ============================================================

gt = pooled.loc[
    pooled["strategy"].eq("GT")
].set_index(
    "model_id"
).loc[MODELS]

fig, ax = plt.subplots(
    figsize=(8.0, 4.0)
)

width = 0.24

series = [
    (
        "child_micro_f1",
        "Micro-F1",
        "#315B7D"
    ),
    (
        "child_macro_f1",
        "Macro-F1",
        "#629B8C"
    ),
    (
        "child_exact_set_accuracy",
        "Exact-set accuracy",
        "#C18C53"
    )
]

for index, (column, label, color) in enumerate(series):

    bars = ax.bar(
        x + (index - 1) * width,
        gt[column],
        width,
        color=color,
        label=label
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=3,
        fontsize=8
    )

ax.set_xticks(
    x,
    labels,
    rotation=15,
    ha="right"
)

ax.set_ylabel("Child-level score")

ax.set_ylim(0, 0.72)

ax.grid(
    axis="y",
    alpha=0.22
)

ax.set_axisbelow(True)

ax.legend(
    loc="upper center",
    ncol=3,
    frameon=False
)

fig.tight_layout()

fig.savefig(
    OUTPUTS["figure1_png"],
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUTS["figure1_pdf"],
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FIGURE 2 | THRESHOLD CONTRIBUTIONS
# ============================================================

f05 = pooled.loc[
    pooled["strategy"].eq("F05")
].set_index(
    "model_id"
).loc[MODELS]

fig, axes = plt.subplots(
    1,
    2,
    figsize=(10.0, 4.0)
)

width = 0.34

for ax, column, ylabel, title in [

    (
        axes[0],
        "child_micro_f1",
        "Micro-F1",
        "(a) Classification performance"
    ),

    (
        axes[1],
        "child_empty_prediction_rate",
        "Empty prediction rate",
        "(b) Empty-output frequency"
    )
]:

    ax.bar(
        x - width / 2,
        f05[column],
        width,
        color="#ADB8C5",
        label="Fixed 0.5"
    )

    ax.bar(
        x + width / 2,
        gt[column],
        width,
        color="#315B7D",
        label="Global tuned"
    )

    ax.set_xticks(
        x,
        labels,
        rotation=30,
        ha="right"
    )

    ax.set_ylabel(ylabel)

    ax.set_title(title)

    ax.set_ylim(
        0,
        0.78
    )

    ax.grid(
        axis="y",
        alpha=0.22
    )

    ax.set_axisbelow(True)

    ax.legend(
        frameon=False
    )

fig.tight_layout()

fig.savefig(
    OUTPUTS["figure2_png"],
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUTS["figure2_pdf"],
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FINAL INTEGRITY
# ============================================================

for path_name, digest in list(
    VERIFIED.items()
):

    require(
        f"Original artifact preserved: {Path(path_name).name}",
        sha256(ROOT / path_name) == digest
    )

for name, path in OUTPUTS.items():

    if name != "manifest":

        require(
            f"Publication artifact generated: {path.name}",
            path.is_file()
            and path.stat().st_size > 0
        )

require(
    "Zero failed validation checks",
    all(
        item["passed"]
        for item in CHECKS
    )
)


# ============================================================
# FINAL MANIFEST
# ============================================================

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "script": "09G",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "analysis_role": "EXPLORATORY",

    "classifier_families": len(MODELS),

    "classifier_configurations": 20,

    "development_slots": 2573,

    "source_prediction_records":
        prediction_record_count,

    "source_metric_profiles": len(metrics),

    "pooled_metric_profiles": len(pooled),

    "outer_metric_profiles": len(outer_metrics),

    "threshold_contribution_profiles":
        len(threshold_contributions),

    "matched_comparison_profiles":
        len(comparisons),

    "prediction_agreement_profiles":
        len(agreement),

    "fold_stability_profiles":
        len(stability),

    "publication_figures": 2,

    "publication_tables": 6,

    "additional_model_training": False,

    "additional_gold_outcomes_loaded": False,

    "outer_test_outcomes_accessed": False,

    "primary_classifier_selected": False,

    "confirmatory_claims_authorized": False,

    "analysis_limitation":

        "Pooled development slots contain repeated requirements "
        "across outer folds. Comparisons are descriptive.",

    "frozen_artifacts_modified": False,

    "validation_checks": len(CHECKS),

    "failed_validation_checks": 0,

    "execution_seconds":
        perf_counter() - STARTED,

    "verified_inputs": VERIFIED,

    "exported_artifacts": [
        artifact(path)
        for name, path in OUTPUTS.items()
        if name != "manifest"
    ]
}

with OUTPUTS["manifest"].open(
    "x",
    encoding="utf-8"
) as file:

    json.dump(
        manifest,
        file,
        indent=2,
        allow_nan=False
    )


# ============================================================
# FINAL COMPACT SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("09G | FINAL MATCHED CLASSIFIER COMPARISON SUMMARY")
print("=" * 72)

print("Classifier families             : 5")
print("Classifier configurations       : 20")
print("Development slots               : 2573")
print(f"Locked prediction records       : {prediction_record_count}")
print(f"Source metric profiles          : {len(metrics)}")
print(f"Pooled metric profiles          : {len(pooled)}")
print(f"Threshold contribution profiles : {len(threshold_contributions)}")
print(f"Matched comparison profiles     : {len(comparisons)}")
print(f"Prediction agreement profiles   : {len(agreement)}")
print(f"Fold stability profiles         : {len(stability)}")
print("Publication figures              : 2")
print("Publication tables               : 6")
print(f"Validation checks                : {len(CHECKS)}")
print("Failed validation checks         : 0")

print("\nGLOBAL-TUNED DEVELOPMENT PERFORMANCE")

print(
    gt[
        [
            "child_micro_precision",
            "child_micro_recall",
            "child_micro_f1",
            "child_macro_f1",
            "child_exact_set_accuracy",
            "child_empty_prediction_rate"
        ]
    ].to_string(
        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nGLOBAL THRESHOLD OPTIMIZATION CONTRIBUTIONS")

print(
    threshold_contributions.loc[
        threshold_contributions["strategy"].eq("GT"),
        [
            "model_id",
            "fixed_micro_f1",
            "tuned_micro_f1",
            "absolute_micro_f1_gain",
            "relative_micro_f1_gain_percent",
            "empty_prediction_reduction"
        ]
    ].to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nGLOBAL-TUNED MICRO-F1 FOLD STABILITY")

print(
    stability.loc[
        stability["strategy"].eq("GT")
        & stability["metric"].eq("child_micro_f1"),
        [
            "model_id",
            "fold_1",
            "fold_2",
            "fold_3",
            "mean",
            "sample_std"
        ]
    ].to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nRESEARCH STATUS")
print("Matched classifier comparison   : COMPLETED")
print("Threshold contribution analysis : COMPLETED")
print("Prediction agreement analysis   : COMPLETED")
print("Publication artifacts           : GENERATED")
print("Additional model training       : NO")
print("Additional gold outcomes loaded : NO")
print("Final contextual refitting      : PENDING")
print("Primary classifier selection    : NOT PERFORMED")
print("Outer test outcome analysis     : NO")
print("Research role                   : EXPLORATORY")
print("Frozen artifacts modified       : NO")

print("\nMANIFEST CHECKSUM")
print(sha256(OUTPUTS["manifest"]))

print("=" * 72)
print("09G | MATCHED CLASSIFIER COMPARISON COMPLETED")
print("=" * 72)
