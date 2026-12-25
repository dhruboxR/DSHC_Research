from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path.cwd()

EXT = ROOT / "experiments/research_extension"

V = EXT / "outputs/validated"
T = EXT / "outputs/tables"
F = EXT / "outputs/figures/publication"

INTEGRATED = (
    V / "09_integrated_extended_findings_manifest.json"
)

MANIFEST = (
    V / "10_extended_publication_manifest.json"
)

EXPECTED_HASH = (
    "51dfd02ce1107270c06aa5f84876a03899"
    "d4adfe3c45de339ca40cce96af8be3"
)

CONFIGURATIONS = [
    "B02", "R-B01", "R-B02", "R-B03",
    "X06_U05", "X06_B05", "X06_UT", "X06_BT"
]

TRADITIONAL = "#4477AA"
CONTEXTUAL = "#228833"
DEFECT = "#CC6677"
GRAY = "#888888"

CHECKS = []
SOURCES = {}
SAVED = []

FIGURES = [
    "10_01_classification_failure_decomposition",
    "10_02_classification_and_coverage",
    "10_03_threshold_representation_contribution",
    "10_04_rare_label_recall",
    "10_05_defect_increment_forest",
    "10_06_oracle_alternative_defects",
    "10_07_comparative_coverage_risk",
    "10_08_hierarchical_risk_inference"
]

TABLE_NAMES = [
    "10_table01_classification_performance.csv",
    "10_table02_classification_contributions.csv",
    "10_table03_defect_increment.csv",
    "10_table04_selective_80_percent.csv",
    "10_table05_representation_risk.csv",
    "10_table06_common_range_aurc.csv"
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.18,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white"
})


# ============================================================
# 1. UTILITIES
# ============================================================

def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed
    })

    if not passed:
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

    return str(
        Path(path).resolve().relative_to(ROOT)
    )


def verify(path, expected):

    path = Path(path).resolve()

    check(
        f"Artifact exists: {relative(path)}",
        path.is_file()
    )

    digest = sha256(path)

    check(
        f"Artifact verified: {relative(path)}",
        digest == expected
    )

    SOURCES[relative(path)] = digest

    return path


def boolean(values):

    converted = (
        values.astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "false": False,
            "1": True,
            "0": False
        })
    )

    check(
        f"Valid Boolean: {values.name}",
        converted.notna().all()
    )

    return converted.astype(bool)


def select(frame, **conditions):

    frame = frame.copy()

    for column, value in conditions.items():

        if isinstance(value, float):

            frame = frame.loc[
                np.isclose(
                    frame[column].astype(float),
                    value,
                    atol=1e-10,
                    rtol=0
                )
            ]

        else:

            frame = frame.loc[
                frame[column].eq(value)
            ]

    return frame.copy()


def unique(frame, **conditions):

    result = select(frame, **conditions)

    check(
        f"Unique result: {conditions}",
        len(result) == 1
    )

    return result.iloc[0]


def ordered(frame):

    check(
        "Complete classifier configurations",
        len(frame) == 8
        and set(frame["configuration"])
        == set(CONFIGURATIONS)
    )

    return (
        frame.set_index("configuration")
        .loc[CONFIGURATIONS]
        .reset_index()
    )


def save_csv(path, frame):

    with path.open("x") as handle:

        frame.to_csv(
            handle,
            index=False
        )

    SAVED.append(path)


def save_figure(fig, name):

    for suffix in ["png", "pdf"]:

        path = F / f"{name}.{suffix}"

        check(
            f"Figure overwrite prohibited: {path.name}",
            not path.exists()
        )

        fig.savefig(
            path,
            dpi=600,
            bbox_inches="tight"
        )

        check(
            f"Figure generated: {path.name}",
            path.is_file()
            and path.stat().st_size > 0
        )

        with path.open("rb") as handle:

            signature = handle.read(8)

        if suffix == "png":

            valid = signature == b"\x89PNG\r\n\x1a\n"

        else:

            valid = signature.startswith(b"%PDF")

        check(
            f"Figure format verified: {path.name}",
            valid
        )

        SAVED.append(path)

    plt.close(fig)

    print(f"Figure generated: {name}")


def forest(
    ax,
    frame,
    labels,
    point="point_estimate",
    lower="ci95_lower",
    upper="ci95_upper",
    scale=100,
    color=TRADITIONAL
):

    y = np.arange(len(frame))

    points = frame[point].to_numpy(dtype=float) * scale
    lows = frame[lower].to_numpy(dtype=float) * scale
    highs = frame[upper].to_numpy(dtype=float) * scale

    for i, (p, lo, hi) in enumerate(
        zip(points, lows, highs)
    ):

        if np.isfinite(lo) and np.isfinite(hi):

            ax.hlines(
                i,
                lo,
                hi,
                color=color,
                linewidth=1.7
            )

            ax.vlines(
                [lo, hi],
                i - 0.08,
                i + 0.08,
                color=color,
                linewidth=1.1
            )

        if np.isfinite(p):

            ax.scatter(
                p,
                i,
                color=color,
                s=34,
                zorder=3
            )

    ax.axvline(
        0,
        color="black",
        linewidth=1,
        linestyle="--"
    )

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    ax.grid(
        axis="y",
        visible=False
    )


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("10 | EXTENDED PUBLICATION FIGURES AND TABLES")
print("=" * 72)


# ============================================================
# 2. VERIFY INTEGRATED SCIENTIFIC RECORD
# ============================================================

check(
    "Publication generation not previously completed",
    not MANIFEST.exists()
)

verify(
    INTEGRATED,
    EXPECTED_HASH
)

document = json.loads(
    INTEGRATED.read_text()
)

check(
    "Integrated population preserved",
    document["heldout_requirements"] == 1726
)

check(
    "Integrated leakage components preserved",
    document["leakage_components"] == 75
)

check(
    "Original Phase 10 preserved",
    document["original_phase10_preserved"] is True
)

check(
    "No confirmatory extension claims",
    document["confirmatory_claims_authorized"] is False
)

check(
    "Integrated validation successful",
    document["failed_validation_checks"] == 0
)

inventory = {}

for path, digest in document["source_artifacts"].items():

    inventory[path] = digest

for item in document["exported_artifacts"]:

    path = item["path"]
    digest = item["sha256"]

    if path in inventory:

        check(
            f"Consistent inherited checksum: {path}",
            inventory[path] == digest
        )

    inventory[path] = digest

    verify(
        ROOT / path,
        digest
    )

check(
    "Fourteen integrated result tables",
    document["integrated_result_tables"] == 14
)

print("Integrated scientific manifest: VERIFIED")


def table(filename):

    path = T / filename

    key = relative(path)

    check(
        f"Registered table: {filename}",
        key in inventory
    )

    verify(
        path,
        inventory[key]
    )

    return pd.read_csv(path)


# ============================================================
# 3. RECOVER ALL PUBLICATION RESULTS
# ============================================================

classification = ordered(
    table(
        "09_comparative_classifier_summary.csv"
    )
)

failure = select(
    table(
        "01_failure_type_profiles.csv"
    ),
    scope="POOLED"
)

traditional_bootstrap = table(
    "05C_classifier_bootstrap_intervals.csv"
)

classification_bootstrap = table(
    "06E_paired_bootstrap_intervals.csv"
)

rarity = table(
    "09_rare_label_summary.csv"
)

defect = table(
    "09_comparative_defect_summary.csv"
)

oracle = table(
    "09_oracle_alternative_defect_summary.csv"
)

selective = ordered(
    table(
        "09_selective_coverage80_summary.csv"
    )
)

representation = table(
    "09_representation_risk_summary.csv"
)

aurc = ordered(
    table(
        "09_common_range_aurc_summary.csv"
    )
)

curves = table(
    "08E_pooled_selective_metrics.csv"
)

curves["selection_valid"] = boolean(
    curves["selection_valid"]
)

selective["selection_valid"] = boolean(
    selective["selection_valid"]
)

feasible = selective.loc[
    selective["selection_valid"]
].copy()

check(
    "Five feasible configurations at 80 percent",
    len(feasible) == 5
)

check(
    "Complete selective curve profiles",
    len(curves) == 160
)

check(
    "Failure population preserved",
    failure["records"].sum() == 1726
)

check(
    "Sixteen defect comparison profiles",
    len(defect) == 16
)

colors = [
    TRADITIONAL
    if name == "B02" or name.startswith("R-")
    else CONTEXTUAL

    for name in CONFIGURATIONS
]

# Build paired classification contribution table.

contribution_rows = []

comparisons = [
    ("B02", "R-B02", "Threshold tuning"),
    ("B02", "X06_U05", "Contextual representation"),
    ("R-B01", "X06_B05", "Contextual representation"),
    ("R-B02", "X06_UT", "Contextual representation"),
    ("R-B03", "X06_BT", "Contextual representation")
]

for reference, comparison, experiment in comparisons:

    source = (
        traditional_bootstrap

        if experiment == "Threshold tuning"

        else classification_bootstrap
    )

    row = unique(
        source,
        reference=reference,
        comparison=comparison,
        metric="child_micro_f1_gain"
    )

    contribution_rows.append({
        "reference": reference,
        "comparison": comparison,
        "experiment": experiment,
        "metric": "child_micro_f1_gain",
        "point_estimate": row["point_estimate"],
        "ci95_lower": row["ci95_lower"],
        "ci95_upper": row["ci95_upper"],
        "valid_replicates": row["valid_replicates"],
        "analysis_role": "EXPLORATORY",
        "multiplicity_adjusted": False
    })

contributions = pd.DataFrame(
    contribution_rows
)

F.mkdir(parents=True, exist_ok=True)

validation_path = (
    V / "10_publication_validation_checks.csv"
)

# Prevent partial replacement of an earlier publication run.

planned = [

    F / f"{name}.{suffix}"

    for name in FIGURES

    for suffix in ["png", "pdf"]

] + [

    T / name

    for name in TABLE_NAMES

] + [
    validation_path,
    MANIFEST
]

for path in planned:

    check(
        f"Publication output available: {path.name}",
        not path.exists()
    )


# ============================================================
# 4. FIGURE 01 - CLASSIFICATION FAILURE DECOMPOSITION
# ============================================================

failure_order = [
    "EXACT_MATCH",
    "EMPTY_PREDICTION",
    "OMISSION_ONLY",
    "ADDITION_ONLY",
    "MIXED_ERROR"
]

failure = (
    failure.set_index("failure_type")
    .loc[failure_order]
    .reset_index()
)

fig, ax = plt.subplots(
    figsize=(8.5, 4.6),
    layout="constrained"
)

positions = np.arange(len(failure))

bars = ax.barh(
    positions,
    failure["records"],
    color=[
        CONTEXTUAL,
        DEFECT,
        GRAY,
        GRAY,
        GRAY
    ]
)

ax.set_yticks(positions)

ax.set_yticklabels([
    "Exact match",
    "Empty prediction",
    "Omission only",
    "Addition only",
    "Mixed error"
])

ax.invert_yaxis()

for bar, count in zip(
    bars,
    failure["records"]
):

    ax.text(
        bar.get_width() + 15,
        bar.get_y() + bar.get_height() / 2,
        f"{count:,} ({count / 1726:.1%})",
        va="center",
        fontsize=10
    )

ax.set_xlim(0, 1530)

ax.set_xlabel(
    "Number of held-out requirements"
)

ax.set_title(
    "Original B02 classification failure decomposition"
)

ax.grid(
    axis="y",
    visible=False
)

save_figure(
    fig,
    FIGURES[0]
)


# ============================================================
# 5. FIGURE 02 - CLASSIFICATION AND COVERAGE
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 5),
    layout="constrained"
)

x = np.arange(8)
width = 0.24

for offset, column, label, color in [

    (-width, "micro_f1", "Micro-F1", TRADITIONAL),
    (0, "macro_f1", "Macro-F1", CONTEXTUAL),
    (width, "exact_set_accuracy", "Exact-set accuracy", GRAY)

]:

    axes[0].bar(
        x + offset,
        classification[column],
        width=width,
        label=label,
        color=color
    )

axes[0].set_title(
    "(a) Child classification performance"
)

axes[0].set_ylim(0, 0.7)
axes[0].legend(fontsize=9)

axes[1].bar(
    x - 0.18,
    classification["pooled_maximum_coverage"],
    width=0.36,
    label="Pooled eligibility ceiling",
    color=TRADITIONAL
)

axes[1].bar(
    x + 0.18,
    classification["common_coverage_ceiling"],
    width=0.36,
    label="Minimum fold ceiling",
    color=CONTEXTUAL
)

axes[1].axhline(
    0.8,
    color=DEFECT,
    linestyle="--",
    linewidth=1.2,
    label="80% target"
)

axes[1].set_title(
    "(b) Automation eligibility"
)

axes[1].set_ylim(0, 1.08)
axes[1].legend(fontsize=8)

for ax in axes:

    ax.set_xticks(x)

    ax.set_xticklabels(
        CONFIGURATIONS,
        rotation=45,
        ha="right"
    )

    ax.yaxis.set_major_formatter(
        PercentFormatter(1)
    )

    ax.set_ylabel("Proportion")

fig.suptitle(
    "Exploratory comparison of eight classifier configurations"
)

save_figure(
    fig,
    FIGURES[1]
)


# ============================================================
# 6. FIGURE 03 - THRESHOLD AND REPRESENTATION
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 5),
    layout="constrained"
)

chain = classification.set_index(
    "configuration"
).loc[
    ["B02", "R-B02", "X06_UT"]
]

bars = axes[0].bar(
    np.arange(3),
    chain["micro_f1"],
    color=[
        GRAY,
        TRADITIONAL,
        CONTEXTUAL
    ],
    width=0.62
)

axes[0].bar_label(
    bars,
    labels=[
        f"{value:.3f}"

        for value in chain["micro_f1"]
    ],
    padding=4
)

axes[0].set_xticks(
    np.arange(3)
)

axes[0].set_xticklabels([
    "B02\nFixed threshold",
    "R-B02\nTuned TF-IDF",
    "X06_UT\nTuned contextual"
])

axes[0].set_ylim(0, 0.67)

axes[0].set_ylabel(
    "Child micro-F1"
)

axes[0].set_title(
    "(a) Classification improvement sequence"
)

forest(
    axes[1],
    contributions,
    [
        f"{row.reference} to {row.comparison}"

        for row in contributions.itertuples()
    ]
)

axes[1].set_xlabel(
    "Micro-F1 gain (percentage points)"
)

axes[1].set_title(
    "(b) Paired exploratory 95% intervals"
)

save_figure(
    fig,
    FIGURES[2]
)


# ============================================================
# 7. FIGURE 04 - RARE-LABEL RECALL
# ============================================================

bands = [
    "ABSENT",
    "0-1%",
    "1-5%",
    "5-10%",
    ">10%"
]

matrix = rarity.pivot(
    index="configuration",
    columns="training_prevalence_band",
    values="label_recall"
).loc[
    CONFIGURATIONS,
    bands
]

check(
    "Rare-label matrix dimensions",
    matrix.shape == (8, 5)
)

check(
    "Rare-label recall values valid",
    np.isfinite(matrix.to_numpy()).all()
    and (
        (matrix.to_numpy() >= 0)
        & (matrix.to_numpy() <= 1)
    ).all()
)

fig, ax = plt.subplots(
    figsize=(8, 5.5),
    layout="constrained"
)

image = ax.imshow(
    matrix.to_numpy(),
    cmap="YlGn",
    vmin=0,
    vmax=1,
    aspect="auto"
)

for i in range(8):

    for j in range(5):

        value = matrix.iloc[i, j]

        ax.text(
            j,
            i,
            f"{value:.1%}",
            ha="center",
            va="center",
            color=(
                "white"
                if value > 0.65
                else "black"
            ),
            fontsize=10
        )

ax.set_xticks(
    np.arange(5)
)

ax.set_xticklabels(bands)

ax.set_yticks(
    np.arange(8)
)

ax.set_yticklabels(
    CONFIGURATIONS
)

ax.set_xlabel(
    "Gold label training prevalence"
)

ax.set_title(
    "Exploratory child-label recall by training prevalence"
)

ax.grid(False)

fig.colorbar(
    image,
    ax=ax,
    label="Label recall",
    format=PercentFormatter(1)
)

save_figure(
    fig,
    FIGURES[3]
)


# ============================================================
# 8. FIGURE 05 - INCREMENTAL DEFECT AP
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(11, 5.5),
    layout="constrained"
)

for ax, scope, title in [

    (axes[0], "POOLED", "(a) All held-out requirements"),
    (axes[1], "NONEMPTY", "(b) Nonempty predictions")

]:

    frame = ordered(
        select(
            defect,
            scope=scope
        )
    )

    forest(
        ax,
        frame,
        CONFIGURATIONS,
        color=DEFECT
    )

    ax.set_title(title)

    ax.set_xlabel(
        "E04 minus E03 AP (percentage points)"
    )

fig.suptitle(
    "Incremental defect information: "
    "exploratory unadjusted 95% intervals"
)

save_figure(
    fig,
    FIGURES[4]
)


# ============================================================
# 9. FIGURE 06 - ORACLE AND ALTERNATIVE DEFECTS
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(11, 4.8),
    layout="constrained"
)

# Display the common E03-reference comparisons.
# All other pairwise results remain in the integrated tables.

for ax, scope, title in [

    (axes[0], "POOLED", "(a) All held-out requirements"),
    (axes[1], "NONEMPTY", "(b) Nonempty predictions")

]:

    frame = select(
        oracle,
        scope=scope,
        reference="E03"
    )

    frame = (
        frame.set_index("comparison")
        .loc[
            ["E07", "X04_NS", "X04_AC", "X04_ALL"]
        ]
        .reset_index()
    )

    forest(
        ax,
        frame,
        [
            "Gold non-conformance",
            "Non-singularity",
            "Ambiguity cues",
            "Combined defect scores"
        ],
        color=DEFECT
    )

    ax.set_xlabel(
        "AP gain over E03 (percentage points)"
    )

    ax.set_title(title)

fig.suptitle(
    "Oracle and alternative defect information: "
    "exploratory 95% intervals"
)

save_figure(
    fig,
    FIGURES[5]
)


# ============================================================
# 10. FIGURE 07 - COVERAGE-RISK CURVES
# ============================================================

fig, axes = plt.subplots(
    2,
    4,
    figsize=(14, 7),
    sharex=True,
    sharey=True,
    layout="constrained"
)

line_handles = None

for ax, configuration in zip(
    axes.flat,
    CONFIGURATIONS
):

    for policy, color, marker in [

        ("S04", TRADITIONAL, "o"),
        ("S05", DEFECT, "s")

    ]:

        frame = curves.loc[
            curves["configuration"].eq(configuration)
            & curves["policy"].eq(policy)
            & curves["selection_valid"]
        ].sort_values(
            "actual_coverage"
        )

        check(
            f"Feasible curve: {configuration}/{policy}",
            len(frame) > 0
        )

        ax.plot(
            frame["actual_coverage"],
            frame["selective_risk"],
            marker=marker,
            markersize=3.5,
            linewidth=1.4,
            color=color,
            label=policy
        )

    ax.axvline(
        0.8,
        color=GRAY,
        linestyle=":",
        linewidth=1
    )

    ax.set_title(configuration)

    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1)

    ax.xaxis.set_major_formatter(
        PercentFormatter(1)
    )

    ax.yaxis.set_major_formatter(
        PercentFormatter(1)
    )

    line_handles = ax.get_legend_handles_labels()

for ax in axes[:, 0]:

    ax.set_ylabel(
        "Realized hierarchical risk"
    )

for ax in axes[1, :]:

    ax.set_xlabel(
        "Actual automation coverage"
    )

axes[0, 0].legend(
    loc="upper left",
    fontsize=9
)

fig.suptitle(
    "Exploratory coverage-risk profiles "
    "(feasible coverage levels only)"
)

save_figure(
    fig,
    FIGURES[6]
)


# ============================================================
# 11. FIGURE 08 - MATCHED HIERARCHICAL RISK
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 5.2),
    layout="constrained"
)

forest(
    axes[0],
    feasible,
    feasible["configuration"].tolist(),
    point="risk_reduction",
    color=DEFECT
)

axes[0].axvline(
    2,
    color=CONTEXTUAL,
    linestyle=":",
    linewidth=1.5,
    label="Practical target"
)

axes[0].set_xlabel(
    "S04 minus S05 risk (percentage points)"
)

axes[0].set_title(
    "(a) Defect-informed risk reduction"
)

axes[0].legend(
    fontsize=9
)

available_representation = representation.loc[
    representation["status"].eq("ESTIMABLE")
].copy()

check(
    "Four estimable representation comparisons",
    len(available_representation) == 4
)

forest(
    axes[1],
    available_representation,
    [
        (
            f"{row.traditional_configuration} to "
            f"{row.contextual_configuration}\n"
            f"{row.policy}"
        )

        for row in
        available_representation.itertuples()
    ],
    color=CONTEXTUAL
)

axes[1].set_xlabel(
    "Traditional minus contextual risk (percentage points)"
)

axes[1].set_title(
    "(b) Matched representation risk reduction"
)

fig.suptitle(
    "Hierarchical decision risk at 80% coverage\n"
    "Exploratory paired cluster bootstrap 95% intervals"
)

save_figure(
    fig,
    FIGURES[7]
)


# ============================================================
# 12. PUBLICATION TABLES
# ============================================================

publication_tables = [

    classification[
        [
            "configuration",
            "micro_precision",
            "micro_recall",
            "micro_f1",
            "macro_f1",
            "exact_set_accuracy",
            "empty_prediction_rate",
            "pooled_maximum_coverage",
            "common_coverage_ceiling",
            "coverage_80_feasible_all_folds",
            "analysis_role"
        ]
    ],

    contributions,

    defect[
        [
            "configuration",
            "scope",
            "records",
            "error_prevalence",
            "E03_AP",
            "E04_AP",
            "AP_gain",
            "ci95_lower",
            "ci95_upper",
            "valid_replicates",
            "analysis_role"
        ]
    ],

    selective[
        [
            "configuration",
            "coverage_target",
            "selection_valid",
            "actual_coverage",
            "retained_records",
            "S04_risk",
            "S05_risk",
            "risk_reduction",
            "ci95_lower",
            "ci95_upper",
            "specificity_loss",
            "correct_child_recall_loss",
            "exploratory_evidence"
        ]
    ],

    representation,

    aurc
]

for filename, frame in zip(
    TABLE_NAMES,
    publication_tables
):

    save_csv(
        T / filename,
        frame
    )

    print(
        f"Publication table: {filename}"
    )


# ============================================================
# 13. FINAL INTEGRITY CHECKS
# ============================================================

png_count = sum(
    path.suffix == ".png"
    for path in SAVED
)

pdf_count = sum(
    path.suffix == ".pdf"
    for path in SAVED
)

table_count = sum(
    path.suffix == ".csv"
    for path in SAVED
)

check(
    "Eight high-resolution PNG figures",
    png_count == 8
)

check(
    "Eight vector PDF figures",
    pdf_count == 8
)

check(
    "Six publication result tables",
    table_count == 6
)

check(
    "Twenty-two publication artifacts",
    len(SAVED) == 22
)

script = Path(__file__).resolve()

SOURCES[relative(script)] = sha256(script)

for name, digest in SOURCES.items():

    check(
        f"Final inherited integrity: {name}",
        sha256(ROOT / name) == digest
    )

save_csv(
    validation_path,
    pd.DataFrame(CHECKS)
)

manifest = {
    "research_name": "DSHC",
    "phase": 11,
    "script": "10_extended_publication_artifacts.py",
    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),
    "analysis_role": "EXPLORATORY",
    "integrated_manifest_sha256": EXPECTED_HASH,
    "heldout_requirements": 1726,
    "leakage_components": 75,
    "classifier_configurations": 8,
    "publication_figures": 8,
    "png_files": png_count,
    "pdf_files": pdf_count,
    "publication_tables": table_count,
    "publication_artifacts": 22,
    "png_resolution_dpi": 600,
    "pdf_format": "VECTOR_FIGURES",
    "figure_directory": relative(F),
    "original_phase10_preserved": True,
    "original_primary_decisions_changed": False,
    "additional_model_training_performed": False,
    "confirmatory_claims_authorized": False,
    "frozen_artifacts_modified": False,
    "validation_checks": len(CHECKS),
    "failed_validation_checks": 0,
    "source_artifacts": SOURCES,
    "exported_artifacts": [
        {
            "path": relative(path),
            "sha256": sha256(path)
        }

        for path in SAVED
    ]
}

with MANIFEST.open("x") as handle:

    json.dump(
        manifest,
        handle,
        indent=2,
        allow_nan=False
    )

    handle.write("\n")


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("10 | FINAL EXTENDED PUBLICATION SUMMARY")
print("=" * 72)

print("Integrated manifest verified  : YES")
print("Publication figures           :", png_count)
print("High-resolution PNG files     :", png_count)
print("Vector PDF files              :", pdf_count)
print("Publication result tables     :", table_count)
print("Publication artifacts         : 22")
print("PNG resolution                : 600 DPI")
print("Validation checks             :", len(CHECKS))
print("Failed validation checks      : 0")

print("\nGENERATED FIGURES")

for name in FIGURES:

    print(f"{name}.png")
    print(f"{name}.pdf")

print("\nGENERATED TABLES")

for name in TABLE_NAMES:

    print(name)

print("\nRESEARCH STATUS")
print("Extended scientific findings   : COMPLETED")
print("Publication figures            : GENERATED")
print("Publication tables             : GENERATED")
print("Original Phase 10 conclusions  : PRESERVED")
print("Additional model training      : NO")
print("Confirmatory claims            : PROHIBITED")
print("Final README                   : PENDING")
print("Phase 11 scientific closure    : PENDING")
print("Frozen artifacts modified      : NO")

print("\nMANIFEST CHECKSUM")
print(sha256(MANIFEST))

print("\n" + "=" * 72)
print("10 | EXTENDED PUBLICATION ARTIFACTS COMPLETED")
print("=" * 72)
