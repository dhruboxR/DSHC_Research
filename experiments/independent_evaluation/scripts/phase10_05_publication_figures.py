from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


WORK = Path("experiments/independent_evaluation")
TABLES = WORK / "outputs/tables"
FIGURES = WORK / "outputs/figures"
VALIDATED = WORK / "outputs/validated"

EXPECTED_MANIFEST = (
    "c1dde191bc8ec381513fe7365b9efc41f"
    "ab7372236f93faa8103e825d30921ec"
)

FIGURES.mkdir(parents=True, exist_ok=True)

BLUE = "#3568A8"
ORANGE = "#D18B32"
GRAY = "#83909E"
RED = "#BB4545"
GREEN = "#39846A"

SAVED = []
SOURCES = {}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(filename):

    path = TABLES / filename

    SOURCES[str(path)] = sha256(path)

    return pd.read_csv(path)


def save(fig, name):

    for extension in ["png", "pdf"]:

        path = FIGURES / f"phase10_05_{name}.{extension}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )

        SAVED.append(path)

    plt.close(fig)


def save_table(frame, name):

    path = TABLES / f"phase10_05_paper_{name}.csv"

    frame.to_csv(path, index=False)
    SAVED.append(path)


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.18,
    "legend.frameon": False,
    "pdf.fonttype": 42
})


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 10 | INDEPENDENT EMPIRICAL EVALUATION")
print("05 | PUBLICATION FIGURES AND TABLES")
print("=" * 72)

# Verify the integrated scientific results.

manifest_path = (
    VALIDATED / "phase10_04_integrated_findings_manifest.json"
)

assert sha256(manifest_path) == EXPECTED_MANIFEST

manifest = json.loads(manifest_path.read_text())

assert manifest["records"] == 1726
assert manifest["components"] == 75

for path, digest in manifest["source_artifacts"].items():

    assert sha256(path) == digest, f"Source changed: {path}"

for artifact in manifest["exported_artifacts"]:

    assert (
        sha256(artifact["path"]) == artifact["sha256"]
    ), f"Artifact changed: {artifact['path']}"

SOURCES[str(manifest_path)] = sha256(manifest_path)

# Load existing results. No new model fitting.

primary = load(
    "phase10_02B_empirical_primary_inference.csv"
)

classification = load(
    "phase10_02C_empirical_classification_metrics.csv"
)

probability = load(
    "phase10_02C_empirical_probability_metrics.csv"
)

coverage = load(
    "phase10_04_coverage_ceiling.csv"
)

paired = load(
    "phase10_04_matched_descriptive_policies.csv"
)

transfer = load(
    "phase10_04_threshold_transfer.csv"
)

support = load(
    "phase10_04_training_label_support.csv"
)

association = load(
    "phase10_02E_empirical_association_results.csv"
)

subsets = load(
    "phase10_02D_empirical_subset_results.csv"
)

weighted = load(
    "phase10_02D_empirical_equal_component_inference.csv"
)

influence = load(
    "phase10_02D_empirical_component_influence.csv"
)

pooled_classification = classification.loc[
    classification["fold"].astype(str).eq("POOLED")
].set_index("level")

pooled_probability = probability.loc[
    probability["fold"].astype(str).eq("POOLED")
].set_index("model")

# ======================================================
# FIGURE 1: Hierarchical classification performance
# ======================================================

metrics = [
    "micro_precision",
    "micro_recall",
    "micro_f1",
    "macro_f1",
    "exact_set_accuracy"
]

labels = [
    "Precision",
    "Recall",
    "Micro-F1",
    "Macro-F1",
    "Exact-set\naccuracy"
]

x = np.arange(len(metrics))

fig, ax = plt.subplots(figsize=(8, 4.2))

for offset, level, color in [
    (-0.18, "parent", BLUE),
    (0.18, "child", ORANGE)
]:

    values = pooled_classification.loc[
        level, metrics
    ].to_numpy(dtype=float)

    bars = ax.bar(
        x + offset,
        values,
        width=0.34,
        label=level.title(),
        color=color
    )

    ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=3)

ax.set_xticks(x, labels)
ax.set_ylim(0, 1)
ax.set_ylabel("Metric value")
ax.set_title("Held-out hierarchical classification performance")
ax.legend(loc="upper right")

save(fig, "01_hierarchical_classification")

# ======================================================
# FIGURE 2: Automation eligibility and coverage ceiling
# ======================================================

fig, ax = plt.subplots(figsize=(7, 4.2))

n = coverage["records"].sum()

fine = list(coverage["fine_coverage_ceiling"]) + [
    coverage["fine_eligible"].sum() / n
]

automated = list(
    coverage["automated_coverage_ceiling"]
) + [coverage["automated_eligible"].sum() / n]

x = np.arange(4)

ax.bar(
    x - 0.18, fine, 0.34,
    color=ORANGE,
    label="Fine eligible"
)

bars = ax.bar(
    x + 0.18, automated, 0.34,
    color=BLUE,
    label="Automated eligible"
)

ax.bar_label(
    bars,
    labels=[f"{100*v:.1f}%" for v in automated],
    padding=3,
    fontsize=9
)

ax.axhline(
    0.8,
    color=RED,
    linestyle="--",
    label="Primary 80% target"
)

ax.set_xticks(x, ["Fold 1", "Fold 2", "Fold 3", "Pooled"])
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.set_ylabel("Maximum eligible coverage")
ax.set_title("Classifier-imposed automation coverage ceiling")
ax.legend(loc="upper left")

save(fig, "02_coverage_ceiling")

# ======================================================
# FIGURE 3: Primary and weighted H2 inference
# ======================================================

h2 = primary.loc[
    primary["hypothesis"].eq("H2")
].iloc[0]

h2_weighted = weighted.loc[
    weighted["hypothesis"].eq("H2")
].iloc[0]

fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 3.8),
    sharey=True
)

for ax in axes:

    for y, row in [(1, h2), (0, h2_weighted)]:

        point = float(row["point_estimate"]) * 100
        low = float(row["adjusted_ci_lower"]) * 100
        high = float(row["adjusted_ci_upper"]) * 100

        ax.errorbar(
            point,
            y,
            xerr=[[point - low], [high - point]],
            color=BLUE,
            fmt="o",
            capsize=5,
            linewidth=1.6
        )

    ax.axvline(0, color=GRAY, linestyle="--")
    ax.set_xlabel("AP gain (percentage points)")
    ax.set_yticks(
        [0, 1],
        ["Equal component", "Requirement weighted"]
    )
    ax.set_ylim(-0.7, 1.7)

axes[0].set_title("Effect estimate: magnified scale")
axes[0].set_xlim(-0.22, 0.12)

axes[1].set_title("Prespecified practical target")
axes[1].axvline(
    3.0,
    linestyle="--",
    color=RED,
    label="+3 pp target"
)
axes[1].set_xlim(-0.3, 3.3)
axes[1].legend(loc="lower right")

fig.suptitle(
    "H2: incremental defect-information benefit\n"
    "Bonferroni-adjusted 98.33% confidence intervals",
    fontsize=11
)

fig.tight_layout()

save(fig, "03_primary_H2_inference")

# ======================================================
# FIGURE 4: Error detection and recalibration
# ======================================================

fig, axes = plt.subplots(1, 2, figsize=(9, 4))

models = ["E00", "E03", "E04"]
base_labels = ["Entropy", "Conventional", "Defect-informed"]

ap = pooled_probability.loc[
    models, "average_precision"
].to_numpy()

bars = axes[0].bar(
    base_labels, ap,
    color=[GRAY, BLUE, ORANGE]
)

axes[0].bar_label(bars, fmt="%.3f", fontsize=9)

axes[0].axhline(
    pooled_probability.loc["E03", "prevalence"],
    linestyle="--",
    color=RED,
    label="Error prevalence"
)

axes[0].set_ylim(0, 1.08)
axes[0].set_ylabel("Average precision")
axes[0].set_title("Held-out error detection")
axes[0].tick_params(axis="x", rotation=12)
axes[0].legend(loc="lower right")

x = np.arange(2)

raw = pooled_probability.loc[
    ["E03", "E04"], "brier_score"
].to_numpy()

calibrated = pooled_probability.loc[
    ["E03_RECALIBRATED", "E04_RECALIBRATED"],
    "brier_score"
].to_numpy()

axes[1].bar(
    x - 0.18, raw, 0.34,
    label="Original", color=GRAY
)

axes[1].bar(
    x + 0.18, calibrated, 0.34,
    label="Recalibrated", color=GREEN
)

axes[1].set_xticks(x, ["E03", "E04"])
axes[1].set_ylabel("Brier score")
axes[1].set_title("Secondary recalibration assessment")
axes[1].legend()

fig.tight_layout()

save(fig, "04_error_detection_calibration")

# ======================================================
# FIGURE 5: Selective risk and threshold transfer
# ======================================================

fig, axes = plt.subplots(1, 2, figsize=(9, 4))

for policy, color in [("S04", BLUE), ("S05", ORANGE)]:

    axes[0].plot(
        paired["actual_coverage"],
        paired[f"{policy}_risk"],
        marker="o",
        color=color,
        label=policy
    )

    rows = transfer.loc[
        transfer["policy"].eq(policy)
    ]

    axes[1].scatter(
        rows["target"],
        rows["selective_risk"],
        color=color,
        marker="o" if policy == "S04" else "x",
        s=55,
        label=policy
    )

axes[0].set_xlim(0, 0.85)
axes[0].axvline(
    0.8,
    linestyle="--",
    color=RED,
    label="Infeasible primary target"
)
axes[0].xaxis.set_major_formatter(PercentFormatter(1))
axes[0].set_xlabel("Actual coverage")
axes[0].set_ylabel("Selective hierarchical risk")
axes[0].set_title("Descriptive matched coverage")
axes[0].legend(fontsize=8)

axes[1].plot(
    [0, 1], [0, 1],
    color=GRAY,
    linestyle="--",
    label="Observed risk = target"
)

axes[1].set_xlim(0, 0.82)
axes[1].set_ylim(0, 0.82)
axes[1].set_xlabel("Calibration risk target")
axes[1].set_ylabel("Held-out risk")
axes[1].set_title("Locked threshold transfer")
axes[1].legend(fontsize=8)

fig.tight_layout()

save(fig, "05_selective_risk_threshold_transfer")

# ======================================================
# FIGURE 6: Exploratory association and label support
# ======================================================

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

for scope, color in [
    ("POOLED", BLUE),
    ("FOLD_1", GREEN),
    ("FOLD_2", ORANGE),
    ("FOLD_3", GRAY)
]:

    result = association.loc[
        association["scope"].eq(scope)
        & association["model"].eq("A04")
    ].sort_values("C")

    axes[0].plot(
        result["C"],
        result["risk_difference"] * 100,
        marker="o",
        label=scope.replace("_", " ").title(),
        color=color
    )

axes[0].set_xscale("log")
axes[0].set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
axes[0].set_xlabel("Regularization C")
axes[0].set_ylabel("Adjusted risk difference (pp)")
axes[0].set_title("Exploratory A04 point estimates")
axes[0].legend(fontsize=8)

support = support.sort_values(
    "any_training_absent_gold_label"
)

bars = axes[1].bar(
    ["All labels\nsupported", "Training-absent\nlabel present"],
    support["error_rate"],
    color=[BLUE, RED]
)

axes[1].bar_label(
    bars,
    labels=[
        f"{int(row.error_records)}/{int(row.records)}"
        for row in support.itertuples()
    ],
    padding=3
)

axes[1].set_ylim(0, 1.12)
axes[1].yaxis.set_major_formatter(PercentFormatter(1))
axes[1].set_ylabel("Exact-set classification error rate")
axes[1].set_title("Training label support and error")

fig.tight_layout()

save(fig, "06_association_label_support")

# ======================================================
# FIGURE 7: H2 subset and component sensitivity
# ======================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(11, 5.5),
    gridspec_kw={"width_ratios": [1.4, 1]}
)

subset_labels = [
    "Primary population",
    "Unchanged text",
    "Consensus preserved",
    "Unchanged + consensus",
    "Exclude duplicates",
    "One record per text",
    "Exclude class conflicts",
    "Exclude defect conflicts",
    "Exclude task conflicts",
    "Exclude all conflicts",
    "Training-supported labels"
]

assert len(subsets) == len(subset_labels)

y = np.arange(len(subsets))

axes[0].scatter(
    subsets["H2_AP_gain"] * 100,
    y,
    color=BLUE
)

axes[0].axvline(0, color=GRAY, linestyle="--")
axes[0].set_yticks(y, subset_labels, fontsize=8)
axes[0].invert_yaxis()
axes[0].set_xlabel("AP gain (percentage points)")
axes[0].set_title("Evaluation subset sensitivity")

loo = np.sort(influence["H2_AP_gain"].to_numpy() * 100)

axes[1].scatter(
    np.arange(1, len(loo) + 1),
    loo,
    color=ORANGE,
    s=13
)

axes[1].axhline(
    h2["point_estimate"] * 100,
    color=BLUE,
    linestyle="--",
    label="Full population"
)

axes[1].axhline(0, color=GRAY, linestyle=":")
axes[1].set_xlabel("Component omission (sorted by AP gain)")
axes[1].set_ylabel("AP gain (percentage points)")
axes[1].set_title("Leave-one-component-out sensitivity")
axes[1].legend(fontsize=8)

fig.tight_layout()

save(fig, "07_H2_robustness")

# ======================================================
# Publication table exports
# ======================================================

save_table(
    primary[[
        "hypothesis",
        "model_status",
        "point_estimate",
        "ci95_lower",
        "ci95_upper",
        "adjusted_ci_lower",
        "adjusted_ci_upper",
        "valid_replicates",
        "primary_decision"
    ]],
    "01_primary_hypotheses"
)

save_table(
    pooled_classification.reset_index(),
    "02_hierarchical_classification"
)

save_table(
    pooled_probability.reset_index(),
    "03_probability_performance"
)

save_table(
    paired,
    "04_matched_selective_comparison"
)

save_table(
    association.loc[association["scope"].eq("POOLED")],
    "05_exploratory_association"
)

# Verify publication artifacts.

assert len(SAVED) == 19

for path in SAVED:

    assert path.is_file()
    assert path.stat().st_size > 0

SOURCES[str(Path(__file__))] = sha256(__file__)

publication_manifest = {
    "research_name": "DSHC",
    "status": "PUBLICATION_ARTIFACTS_GENERATED",
    "figures": 7,
    "png_files": 7,
    "pdf_files": 7,
    "publication_tables": 5,
    "additional_model_training": False,
    "primary_specifications_changed": False,
    "source_artifacts": SOURCES,
    "exported_artifacts": [
        {
            "path": str(path),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]
}

output_manifest = (
    VALIDATED / "phase10_05_publication_manifest.json"
)

output_manifest.write_text(
    json.dumps(publication_manifest, indent=2)
)

print("\n" + "=" * 72)
print("05 | FINAL PUBLICATION ARTIFACT SUMMARY")
print("=" * 72)

print("Integrated manifest verified : YES")
print("Publication figures          : 7")
print("High-resolution PNG files    : 7")
print("Vector PDF files             : 7")
print("Publication result tables    : 5")
print("Total artifacts generated    : 19")

print("\nGENERATED FIGURES")

for path in SAVED:

    if path.suffix == ".png":
        print(path.name)

print("\nRESEARCH STATUS")
print("Empirical evaluation          : COMPLETED")
print("Integrated scientific results : COMPLETED")
print("Publication figures           : GENERATED")
print("Publication tables            : GENERATED")
print("Negative findings             : PRESERVED")
print("Additional model training     : NO")
print("Phase 10 scientific closure   : PENDING")
print("Frozen artifacts modified     : NO")

print("\nPublication manifest checksum:")
print(sha256(output_manifest))

print("\n" + "=" * 72)
print("05 | PUBLICATION FIGURES AND TABLES COMPLETED")
print("=" * 72)
