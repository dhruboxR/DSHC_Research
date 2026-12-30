from pathlib import Path
import ast
import json
import hashlib
import time

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# 08D | PATHS AND CONSTANTS
# ============================================================

START = time.perf_counter()

ROOT = Path(__file__).resolve().parents[3]

ADV = ROOT / "experiments/advanced_research"

S = ADV / "scripts"
V = ADV / "outputs/validated"
T = ADV / "outputs/tables"
P = ADV / "outputs/predictions"
F = ADV / "outputs/figures"

MANIFEST = V / "08D_traditional_classifier_comparison_manifest.json"

KEYS = [
    "requirementID",
    "projectID",
    "leakage_group"
]

STRATEGIES = ["F05", "GT", "LT", "PL"]

STRATEGY_NAMES = {
    "F05": "Fixed 0.50",
    "GT": "Global tuned",
    "LT": "Level-specific",
    "PL": "Per-label"
}

MODELS = ["A01", "A02"]

FOLDS = [1, 2, 3]

DEVELOPMENT_COUNTS = {
    1: 860,
    2: 934,
    3: 779
}

CROSSFIT_COUNTS = {
    (1, 1): 260,
    (1, 2): 305,
    (1, 3): 295,
    (2, 1): 288,
    (2, 2): 272,
    (2, 3): 374,
    (3, 1): 247,
    (3, 2): 300,
    (3, 3): 232
}

SAVED = []
VERIFIED = {}
CHECKS = 0


# ============================================================
# 1. INITIAL PROVENANCE CHECK
# ============================================================

def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def require(name, condition):

    global CHECKS

    CHECKS += 1

    if not bool(condition):
        raise RuntimeError(name)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("08D | MATCHED TRADITIONAL CLASSIFIER COMPARISON")
print("=" * 72)

c2_manifest_path = (

    V / "08C2_svm_crossfitted_predictions_manifest.json"
)

require(

    "Original SVM OOF manifest integrity",

    sha256(c2_manifest_path)

    == (
        "3809da9a16285a1454652ea1ef920e7e9"
        "fb8d27bcd5907aa8e23a935e15d8116"
    )
)

c2_manifest = json.loads(
    c2_manifest_path.read_text()
)

utility_source = S / "08C2_svm_crossfitted_predictions.py"

require(

    "Original comparative utility source integrity",

    sha256(utility_source)

    == c2_manifest["source_script"]["sha256"]
)


# ============================================================
# 2. RECOVER VERIFIED ARTIFACT UTILITIES
# ============================================================

names = {

    "require",
    "sha256",
    "relative",
    "verify",
    "artifact",
    "save_json",
    "save_csv",
    "read_json",
    "is_digest",
    "recover_inventory",
    "verified_source"
}

tree = ast.parse(
    utility_source.read_text()
)

functions = [

    node

    for node in tree.body

    if isinstance(node, ast.FunctionDef)

    and node.name in names
]

require(

    "Complete verified utility set",

    {node.name for node in functions} == names
)

exec(

    compile(

        ast.Module(
            body=functions,
            type_ignores=[]
        ),

        str(utility_source),

        "exec"
    ),

    globals()
)

verify(

    utility_source,

    c2_manifest["source_script"]["sha256"]
)

for directory in [T, V, F]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

destinations = [

    MANIFEST,

    T / "08D_comparative_development_performance.csv",

    T / "08D_matched_classifier_comparisons.csv",

    T / "08D_threshold_optimization_contributions.csv",

    T / "08D_fold_stability_profiles.csv",

    T / "08D_prediction_agreement_profiles.csv"
]

for stem in [

    "08D_01_traditional_classifier_performance",

    "08D_02_fold_specific_comparison"
]:

    for extension in ["png", "pdf"]:

        destinations.append(
            F / f"{stem}.{extension}"
        )

for path in destinations:

    require(

        f"Output not previously generated: {path.name}",

        not path.exists()
    )


# ============================================================
# 3. VERIFY ORIGINAL METRICS AND PREDICTION LOCKS
# ============================================================

manifest_register = {

    "A01": (

        "08B2_logistic_crossfitted_predictions_manifest.json",

        "bf30b300899dcdd351b4953db5b16f5bc"
        "155121bf4bc83fa15afe8eb9302d1cb"
    ),

    "A02": (

        "08C2_svm_crossfitted_predictions_manifest.json",

        "3809da9a16285a1454652ea1ef920e7e9"
        "fb8d27bcd5907aa8e23a935e15d8116"
    )
}

lock_register = {

    "A01": (

        "08B2_A01_development_oof_lock.json",

        "ba50fcd93d0436be16901853beb5d5e5f"
        "14d5cfa044c5b12bca5b0fe71dfea32"
    ),

    "A02": (

        "08C2_A02_development_oof_lock.json",

        "190fd6403a84ae6ae0a68dedfd1be8cc3"
        "8e855c89d42f0734b6648626acd0dc9"
    )
}

manifest_inventories = {}

lock_inventories = {}

for model in MODELS:

    filename, digest = manifest_register[model]

    manifest = read_json(
        verify(V / filename, digest)
    )

    manifest_inventories[model] = recover_inventory(
        manifest
    )

    filename, digest = lock_register[model]

    lock = read_json(
        verify(V / filename, digest)
    )

    lock_inventories[model] = recover_inventory(
        lock
    )

    print(

        f"{model} | "

        "OOF manifest=VERIFIED | "

        "Prediction lock=VERIFIED"
    )


# ============================================================
# 4. RECOVER COMPARABLE CLASSIFICATION METRICS
# ============================================================

metric_files = {

    "A01": "08B2_A01_development_oof_metrics.csv",

    "A02": "08C2_A02_development_oof_metrics.csv"
}

METRIC_COLUMNS = [

    "child_micro_precision",

    "child_micro_recall",

    "child_micro_f1",

    "child_macro_f1",

    "child_exact_set_accuracy",

    "child_empty_prediction_rate"
]

metric_frames = []

for model in MODELS:

    candidates = list(

        ADV.rglob(
            metric_files[model]
        )
    )

    require(

        f"Unique original metrics: {model}",

        len(candidates) == 1
    )

    path = verified_source(

        candidates[0],

        [manifest_inventories[model]]
    )

    frame = pd.read_csv(path)

    require(

        f"Complete metric profiles: {model}",

        len(frame) == 52
    )

    require(

        "Comparable metric schema",

        set(METRIC_COLUMNS) <= set(frame.columns)
    )

    frame["outer_fold"] = pd.to_numeric(

        frame["outer_fold"],

        errors="coerce"

    ).fillna(0).astype(int)

    frame["crossfit_fold"] = pd.to_numeric(

        frame["crossfit_fold"],

        errors="coerce"

    ).fillna(0).astype(int)

    frame["scope"] = np.select(

        [

            frame["crossfit_fold"].gt(0),

            frame["outer_fold"].gt(0)
        ],

        [

            "CROSSFIT",

            "OUTER"
        ],

        default="POOLED"
    )

    frame["model_id"] = model

    frame["threshold_strategy"] = (

        frame["configuration"]

        .str.rsplit("_", n=1)

        .str[-1]
    )

    require(

        "Original threshold variants",

        set(frame["threshold_strategy"])

        == set(STRATEGIES)
    )

    require(

        "Original metric range",

        np.isfinite(

            frame[METRIC_COLUMNS].to_numpy(dtype=float)

        ).all()

        and frame[METRIC_COLUMNS].ge(0).all().all()

        and frame[METRIC_COLUMNS].le(1).all().all()
    )

    require(

        "Unique metric profile keys",

        not frame.duplicated(

            [

                "scope",

                "outer_fold",

                "crossfit_fold",

                "threshold_strategy"
            ]

        ).any()
    )

    for _, row in frame.iterrows():

        if row["scope"] == "POOLED":

            expected = 2573

        elif row["scope"] == "OUTER":

            expected = DEVELOPMENT_COUNTS[
                row["outer_fold"]
            ]

        else:

            expected = CROSSFIT_COUNTS[

                (

                    row["outer_fold"],

                    row["crossfit_fold"]
                )
            ]

        require(

            "Matched development metric population",

            row["records"] == expected
        )

    metric_frames.append(frame)

metrics = pd.concat(

    metric_frames,

    ignore_index=True
)

pooled = metrics.loc[

    metrics["scope"].eq("POOLED")

].copy()

require(

    "Eight pooled configuration profiles",

    len(pooled) == 8
)

pooled["maximum_nonempty_child_coverage"] = (

    1 - pooled["child_empty_prediction_rate"]
)

pooled["analysis_role"] = "EXPLORATORY"

print("\nOriginal development metrics: VERIFIED")


# ============================================================
# 5. MATCHED CLASSIFIER COMPARISONS
# ============================================================

join_keys = [

    "scope",

    "outer_fold",

    "crossfit_fold",

    "threshold_strategy"
]

first = metrics.loc[

    metrics["model_id"].eq("A01"),

    join_keys + ["records"] + METRIC_COLUMNS
]

second = metrics.loc[

    metrics["model_id"].eq("A02"),

    join_keys + ["records"] + METRIC_COLUMNS
]

matched = first.merge(

    second,

    on=join_keys,

    suffixes=("_A01", "_A02"),

    how="inner",

    validate="one_to_one"
)

require(

    "Complete matched metric comparison",

    len(matched) == 52

    and matched["records_A01"].eq(

        matched["records_A02"]

    ).all()
)

for metric in METRIC_COLUMNS:

    matched[f"{metric}_delta"] = (

        matched[f"{metric}_A02"]

        - matched[f"{metric}_A01"]
    )

matched["empty_prediction_reduction_A02"] = (

    matched["child_empty_prediction_rate_A01"]

    - matched["child_empty_prediction_rate_A02"]
)

matched["analysis_role"] = "EXPLORATORY"

print("Matched metric comparisons: PASS")


# ============================================================
# 6. THRESHOLD OPTIMIZATION CONTRIBUTIONS
# ============================================================

threshold_rows = []

for model in MODELS:

    for (scope, outer, crossfit), subset in (

        metrics.loc[
            metrics["model_id"].eq(model)
        ].groupby(

            [

                "scope",

                "outer_fold",

                "crossfit_fold"
            ]
        )
    ):

        fixed = subset.loc[

            subset["threshold_strategy"].eq("F05")

        ].iloc[0]

        for strategy in ["GT", "LT", "PL"]:

            alternative = subset.loc[

                subset["threshold_strategy"].eq(strategy)

            ].iloc[0]

            fixed_f1 = fixed["child_micro_f1"]

            gain = (

                alternative["child_micro_f1"]

                - fixed_f1
            )

            threshold_rows.append({

                "model_id": model,

                "scope": scope,

                "outer_fold": outer,

                "crossfit_fold": crossfit,

                "threshold_strategy": strategy,

                "fixed_micro_f1": fixed_f1,

                "tuned_micro_f1":
                    alternative["child_micro_f1"],

                "absolute_micro_f1_gain": gain,

                "relative_micro_f1_gain_percent": (

                    100 * gain / fixed_f1

                    if fixed_f1 > 0 else np.nan
                ),

                "macro_f1_gain": (

                    alternative["child_macro_f1"]

                    - fixed["child_macro_f1"]
                ),

                "empty_prediction_reduction": (

                    fixed["child_empty_prediction_rate"]

                    - alternative["child_empty_prediction_rate"]
                ),

                "analysis_role": "EXPLORATORY"
            })

threshold_results = pd.DataFrame(
    threshold_rows
)

require(
    "Complete threshold comparisons",
    len(threshold_results) == 78
)


# ============================================================
# 7. OUTER DEVELOPMENT FOLD STABILITY
# ============================================================

stability_rows = []

outer_metrics = metrics.loc[

    metrics["scope"].eq("OUTER")
]

for (model, strategy), subset in outer_metrics.groupby(

    ["model_id", "threshold_strategy"]
):

    values = subset["child_micro_f1"].to_numpy()

    require(

        "Three development fold observations",

        len(values) == 3
    )

    stability_rows.append({

        "model_id": model,

        "threshold_strategy": strategy,

        "outer_folds": len(values),

        "mean_child_micro_f1": values.mean(),

        "std_child_micro_f1": values.std(ddof=1),

        "minimum_child_micro_f1": values.min(),

        "maximum_child_micro_f1": values.max(),

        "child_micro_f1_range": np.ptp(values),

        "mean_child_macro_f1":
            subset["child_macro_f1"].mean(),

        "mean_empty_prediction_rate":
            subset["child_empty_prediction_rate"].mean(),

        "analysis_role": "EXPLORATORY"
    })

stability = pd.DataFrame(
    stability_rows
)


# ============================================================
# 8. VERIFY AND ALIGN LOCKED PREDICTIONS
# ============================================================

prefixes = {

    "A01": "08B2",

    "A02": "08C2"
}

agreement_rows = []

pooled_counts = {

    strategy: []

    for strategy in STRATEGIES
}


def agreement_counts(first, second):

    first_empty = first.sum(axis=1) == 0

    second_empty = second.sum(axis=1) == 0

    return {

        "records": len(first),

        "exact_child_agreement": int(

            np.all(first == second, axis=1).sum()
        ),

        "both_empty": int(

            (first_empty & second_empty).sum()
        ),

        "A01_only_empty": int(

            (first_empty & ~second_empty).sum()
        ),

        "A02_only_empty": int(

            (~first_empty & second_empty).sum()
        ),

        "both_nonempty": int(

            (~first_empty & ~second_empty).sum()
        ),

        "label_disagreements": int(

            (first != second).sum()
        ),

        "A01_predicted_child_labels": int(first.sum()),

        "A02_predicted_child_labels": int(second.sum())
    }


def agreement_profile(counts, strategy, fold):

    records = counts["records"]

    return {

        "outer_fold": fold,

        "threshold_strategy": strategy,

        **counts,

        "exact_child_agreement_rate": (

            counts["exact_child_agreement"] / records
        ),

        "labelwise_disagreement_rate": (

            counts["label_disagreements"]

            / (records * 40)
        ),

        "A01_mean_child_cardinality": (

            counts["A01_predicted_child_labels"]

            / records
        ),

        "A02_mean_child_cardinality": (

            counts["A02_predicted_child_labels"]

            / records
        ),

        "analysis_role": "EXPLORATORY"
    }


for fold in FOLDS:

    frames = {}

    for model in MODELS:

        filename = (

            f"{prefixes[model]}_{model}"

            f"_outer_{fold:02d}"

            "_development_oof_predictions.csv"
        )

        path = verified_source(

            P / filename,

            [lock_inventories[model]]
        )

        frame = pd.read_csv(

            path,

            dtype={key: str for key in KEYS}
        )

        require(

            "Correct locked development population",

            len(frame) == DEVELOPMENT_COUNTS[fold] * 4
        )

        require(

            "No exported gold targets",

            not any(

                name.startswith("gold_")

                for name in frame.columns
            )
        )

        frames[model] = frame

    child_columns = [

        name

        for name in frames["A01"].columns

        if name.startswith("pred__child__")
    ]

    require(

        "Original child taxonomy verified",

        len(child_columns) == 40

        and set(child_columns)

        == {

            name

            for name in frames["A02"].columns

            if name.startswith("pred__child__")
        }
    )

    alignment_keys = KEYS + [

        "outer_fold",

        "crossfit_fold"
    ]

    for strategy in STRATEGIES:

        a = frames["A01"].loc[

            frames["A01"]["configuration"].eq(

                f"A01_{strategy}"
            ),

            alignment_keys + child_columns
        ]

        b = frames["A02"].loc[

            frames["A02"]["configuration"].eq(

                f"A02_{strategy}"
            ),

            alignment_keys + child_columns
        ]

        aligned = a.merge(

            b,

            on=alignment_keys,

            suffixes=("_A01", "_A02"),

            how="inner",

            validate="one_to_one"
        )

        require(

            "Exact matched prediction slots",

            len(aligned)

            == len(a)

            == len(b)

            == DEVELOPMENT_COUNTS[fold]
        )

        first_prediction = aligned[

            [

                name + "_A01"

                for name in child_columns
            ]

        ].to_numpy(dtype=int)

        second_prediction = aligned[

            [

                name + "_A02"

                for name in child_columns
            ]

        ].to_numpy(dtype=int)

        require(

            "Binary locked classification predictions",

            np.isin(first_prediction, [0, 1]).all()

            and np.isin(second_prediction, [0, 1]).all()
        )

        counts = agreement_counts(

            first_prediction,

            second_prediction
        )

        require(

            "Agreement population reconciliation",

            counts["both_empty"]

            + counts["A01_only_empty"]

            + counts["A02_only_empty"]

            + counts["both_nonempty"]

            == counts["records"]
        )

        pooled_counts[strategy].append(counts)

        agreement_rows.append(

            agreement_profile(

                counts,

                strategy,

                fold
            )
        )

    print(

        f"Outer {fold} | "

        f"Matched records={DEVELOPMENT_COUNTS[fold]} | PASS"
    )

for strategy, items in pooled_counts.items():

    counts = {

        key: sum(item[key] for item in items)

        for key in items[0]
    }

    require(

        "Complete pooled agreement population",

        counts["records"] == 2573
    )

    agreement_rows.append(

        agreement_profile(

            counts,

            strategy,

            0
        )
    )

agreement = pd.DataFrame(
    agreement_rows
)

require(

    "Complete prediction agreement profiles",

    len(agreement) == 16
)


# ============================================================
# 9. EXPORT COMPARATIVE TABLES
# ============================================================

save_csv(

    T / "08D_comparative_development_performance.csv",

    pooled
)

save_csv(

    T / "08D_matched_classifier_comparisons.csv",

    matched
)

save_csv(

    T / "08D_threshold_optimization_contributions.csv",

    threshold_results
)

save_csv(

    T / "08D_fold_stability_profiles.csv",

    stability
)

save_csv(

    T / "08D_prediction_agreement_profiles.csv",

    agreement
)


# ============================================================
# 10. PUBLICATION FIGURES
# ============================================================

plt.rcParams.update({

    "font.family": "serif",

    "font.size": 10,

    "axes.spines.top": False,

    "axes.spines.right": False,

    "axes.labelsize": 10,

    "legend.fontsize": 9,

    "pdf.fonttype": 42
})

COLORS = {

    "A01": "#285780",

    "A02": "#B9783D"
}


def save_figure(fig, stem):

    for extension in ["png", "pdf"]:

        path = F / f"{stem}.{extension}"

        fig.savefig(

            path,

            dpi=600,

            bbox_inches="tight"
        )

        SAVED.append(path)

    plt.close(fig)


# Figure 1: Classification and empty predictions

fig, axes = plt.subplots(

    1, 2,

    figsize=(10, 3.8),

    constrained_layout=True
)

x = np.arange(len(STRATEGIES))

width = 0.34

for index, model in enumerate(MODELS):

    subset = (

        pooled.loc[

            pooled["model_id"].eq(model)

        ].set_index("threshold_strategy")

        .loc[STRATEGIES]
    )

    offset = (index - 0.5) * width

    label = (

        "Logistic regression"

        if model == "A01"

        else "Calibrated SVM"
    )

    bars = axes[0].bar(

        x + offset,

        subset["child_micro_f1"],

        width,

        color=COLORS[model],

        label=label
    )

    axes[0].bar_label(

        bars,

        fmt="%.3f",

        fontsize=8,

        padding=2
    )

    bars = axes[1].bar(

        x + offset,

        100 * subset["child_empty_prediction_rate"],

        width,

        color=COLORS[model],

        label=label
    )

    axes[1].bar_label(

        bars,

        fmt="%.1f",

        fontsize=8,

        padding=2
    )

axes[0].set_title(
    "(a) Child classification"
)

axes[0].set_ylabel(
    "Micro-F1"
)

axes[0].set_ylim(
    0, 0.65
)

axes[1].set_title(
    "(b) Empty child predictions"
)

axes[1].set_ylabel(
    "Empty predictions (%)"
)

axes[1].set_ylim(
    0, 80
)

for ax in axes:

    ax.set_xticks(x)

    ax.set_xticklabels(

        ["Fixed", "Global", "Level", "Per-label"]
    )

    ax.grid(

        axis="y",

        alpha=0.2
    )

axes[0].legend(
    loc="upper left"
)

save_figure(

    fig,

    "08D_01_traditional_classifier_performance"
)


# Figure 2: Outer development fold comparisons

fig, axes = plt.subplots(

    1, 3,

    figsize=(11, 3.7),

    sharey=True,

    constrained_layout=True
)

for ax, fold in zip(axes, FOLDS):

    for index, model in enumerate(MODELS):

        subset = (

            outer_metrics.loc[

                outer_metrics["model_id"].eq(model)

                & outer_metrics["outer_fold"].eq(fold)

            ].set_index("threshold_strategy")

            .loc[STRATEGIES]
        )

        ax.bar(

            x + (index - 0.5) * width,

            subset["child_micro_f1"],

            width,

            color=COLORS[model],

            label=(

                "Logistic regression"

                if model == "A01"

                else "Calibrated SVM"
            )
        )

    ax.set_title(
        f"Development fold {fold}"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(

        ["Fixed", "Global", "Level", "Per-label"],

        rotation=20
    )

    ax.set_ylim(0, 0.65)

    ax.grid(
        axis="y",
        alpha=0.2
    )

axes[0].set_ylabel(
    "Child micro-F1"
)

axes[0].legend()

save_figure(

    fig,

    "08D_02_fold_specific_comparison"
)


# ============================================================
# 11. FINAL PROVENANCE VERIFICATION
# ============================================================

for filename, digest in manifest_register.values():

    verify(

        V / filename,

        digest
    )

for filename, digest in lock_register.values():

    verify(

        V / filename,

        digest
    )

elapsed = time.perf_counter() - START

manifest_document = {

    "stage": "08D",

    "description":
        "Matched traditional classifier comparison",

    "analysis_role": "EXPLORATORY",

    "classifier_families": 2,

    "classifier_configurations": 8,

    "outer_development_folds": 3,

    "development_slots": 2573,

    "development_slots_independent_observations": False,

    "source_metric_profiles": len(metrics),

    "matched_metric_profiles": len(matched),

    "threshold_contribution_profiles": len(threshold_results),

    "fold_stability_profiles": len(stability),

    "prediction_agreement_profiles": len(agreement),

    "publication_figures": 2,

    "publication_tables": 5,

    "model_training_performed": False,

    "additional_gold_outcomes_loaded": False,

    "outer_test_predictions_generated": False,

    "outer_test_outcomes_accessed": False,

    "confirmatory_claims_authorized": False,

    "primary_classifier_selected": False,

    "frozen_artifacts_modified": False,

    "validation_checks": CHECKS,

    "failed_validation_checks": 0,

    "execution_seconds": elapsed,

    "verified_inputs": VERIFIED,

    "source_script": artifact(
        Path(__file__).resolve()
    ),

    "artifacts": [

        artifact(path)

        for path in SAVED
    ]
}

save_json(

    MANIFEST,

    manifest_document
)


# ============================================================
# 12. FINAL TERMINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)

print("08D | FINAL TRADITIONAL CLASSIFIER COMPARISON")

print("=" * 72)

print("Classifier families             : 2")
print("Classifier configurations       : 8")
print("Development slots               : 2573")
print("Source metric profiles          :", len(metrics))
print("Matched metric profiles         :", len(matched))
print("Threshold contribution profiles :", len(threshold_results))
print("Fold stability profiles         :", len(stability))
print("Prediction agreement profiles   :", len(agreement))
print("Publication figures             : 2")
print("Publication tables              : 5")
print("Validation checks               :", CHECKS)
print("Failed validation checks        : 0")

print("\nPOOLED DEVELOPMENT CLASSIFICATION")

print(

    pooled[

        [

            "configuration",

            "child_micro_precision",

            "child_micro_recall",

            "child_micro_f1",

            "child_macro_f1",

            "child_exact_set_accuracy",

            "child_empty_prediction_rate"
        ]

    ].to_string(

        index=False,

        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nMATCHED CLASSIFIER DIFFERENCES (A02 MINUS A01)")

print(

    matched.loc[

        matched["scope"].eq("POOLED"),

        [

            "threshold_strategy",

            "child_micro_f1_delta",

            "child_macro_f1_delta",

            "child_micro_recall_delta",

            "child_exact_set_accuracy_delta",

            "empty_prediction_reduction_A02"
        ]

    ].to_string(

        index=False,

        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nTHRESHOLD OPTIMIZATION CONTRIBUTIONS")

print(

    threshold_results.loc[

        threshold_results["scope"].eq("POOLED"),

        [

            "model_id",

            "threshold_strategy",

            "fixed_micro_f1",

            "tuned_micro_f1",

            "absolute_micro_f1_gain",

            "relative_micro_f1_gain_percent"
        ]

    ].to_string(

        index=False,

        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nOUTER DEVELOPMENT FOLD STABILITY")

print(

    stability[

        [

            "model_id",

            "threshold_strategy",

            "mean_child_micro_f1",

            "std_child_micro_f1",

            "minimum_child_micro_f1",

            "maximum_child_micro_f1"
        ]

    ].to_string(

        index=False,

        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nPOOLED PREDICTION AGREEMENT")

print(

    agreement.loc[

        agreement["outer_fold"].eq(0),

        [

            "threshold_strategy",

            "records",

            "exact_child_agreement_rate",

            "labelwise_disagreement_rate",

            "both_empty",

            "A01_only_empty",

            "A02_only_empty"
        ]

    ].to_string(

        index=False,

        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nRESEARCH STATUS")

print("Traditional development comparison : COMPLETED")
print("Threshold contribution analysis    : COMPLETED")
print("Prediction agreement analysis      : COMPLETED")
print("Publication artifacts              : GENERATED")
print("Additional model training          : NO")
print("Additional gold outcomes loaded    : NO")
print("Final classifier refitting         : PENDING")
print("Primary classifier selection       : NOT PERFORMED")
print("Outer test outcome analysis        : NO")
print("Research role                      : EXPLORATORY")
print("Frozen artifacts modified          : NO")

print("\nMANIFEST CHECKSUM")

print(sha256(MANIFEST))

print("=" * 72)

print("08D | TRADITIONAL CLASSIFIER COMPARISON COMPLETED")

print("=" * 72)
