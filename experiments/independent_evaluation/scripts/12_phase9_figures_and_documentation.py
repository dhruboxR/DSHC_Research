from pathlib import Path
import csv
import json
import hashlib
import shutil

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path.cwd()

WORK = ROOT / "experiments/independent_evaluation"

TABLES = WORK / "outputs/tables"
FIGURES = WORK / "outputs/figures"
VALIDATED = WORK / "outputs/validated"

FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300
})

BLUE = "#2563EB"
GREEN = "#059669"
ORANGE = "#D97706"
RED = "#DC2626"
GRAY = "#64748B"

GENERATED = []


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_verified_table(path):

    manifest = json.loads(
        (
            VALIDATED /
            "11_final_readiness_manifest.json"
        ).read_text()
    )

    matches = []

    for entry in manifest["exported_artifacts"]:

        registered = Path(entry["path"])

        if not registered.is_absolute():
            registered = ROOT / registered

        if registered.resolve() == path.resolve():
            matches.append(entry)

    if len(matches) != 1:
        raise RuntimeError(
            f"Table registration missing: {path.name}"
        )

    if sha256(path) != matches[0]["sha256"]:
        raise RuntimeError(
            f"Table checksum mismatch: {path.name}"
        )

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as handle:

        return list(csv.DictReader(handle))


def save_figure(fig, filename):

    path = FIGURES / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    GENERATED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
print("12 | FIGURES AND RESEARCH DOCUMENTATION")
print("=" * 72)


# ==========================================================
# Verify registered Phase 9 evidence
# ==========================================================

gates = read_verified_table(
    TABLES / "11_calibration_readiness_gates.csv"
)

models = read_verified_table(
    TABLES / "11_verified_model_registry.csv"
)

if len(gates) != 13:
    raise RuntimeError("Unexpected readiness gate count")

if not all(row["status"] == "PASS" for row in gates):
    raise RuntimeError("Readiness validation incomplete")

if len(models) != 27:
    raise RuntimeError("Unexpected model registry count")


# ==========================================================
# FIGURE 01 | Primary partition distribution
# Source: verified Phase 9.01A and 9.10 partition summaries
# ==========================================================

folds = ["Fold 1", "Fold 2", "Fold 3"]

training = np.array([860, 934, 779])
calibration = np.array([304, 285, 290])
testing = np.array([562, 507, 657])

assert training.sum() == 2573
assert calibration.sum() == 879
assert testing.sum() == 1726

assert np.all(
    training + calibration + testing == 1726
)

fig, ax = plt.subplots(figsize=(9, 5.5))

groups = [
    (training, BLUE, "Development training"),
    (calibration, ORANGE, "Reserved calibration"),
    (testing, GREEN, "Outer test")
]

bottom = np.zeros(3)

for values, color, label in groups:

    bars = ax.bar(
        folds,
        values,
        bottom=bottom,
        color=color,
        label=label,
        width=0.58
    )

    ax.bar_label(
        bars,
        label_type="center",
        color="white",
        fontsize=11,
        fontweight="bold"
    )

    bottom += values

ax.set_ylabel("Requirements")
ax.set_title(
    "Primary Evaluation Partition Distribution",
    fontweight="bold"
)

ax.set_ylim(0, 1950)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.10),
    ncol=3,
    frameon=False
)

save_figure(
    fig,
    "12_01_primary_partition_distribution.png"
)


# ==========================================================
# FIGURE 02 | Registered model architecture
# ==========================================================

categories = [
    "Classification (B02)",
    "Defect prediction (D02)",
    "Error estimation (E00, E03, E04)",
    "Action-risk estimation (AR01–AR04)"
]

counts = [3, 3, 9, 12]

assert sum(counts) == len(models)

fig, ax = plt.subplots(figsize=(9, 4.8))

bars = ax.barh(
    categories,
    counts,
    color=[
        BLUE,
        ORANGE,
        GREEN,
        GRAY
    ],
    height=0.58
)

ax.bar_label(
    bars,
    padding=5,
    fontweight="bold"
)

ax.invert_yaxis()

ax.set_xlim(0, 15)

ax.set_xlabel("Registered model artifacts")

ax.set_title(
    "Independent Inference Model Registry",
    fontweight="bold"
)

ax.text(
    0.98,
    0.03,
    "27 verified artifacts across three outer folds",
    transform=ax.transAxes,
    ha="right",
    color=GRAY,
    fontsize=10
)

save_figure(
    fig,
    "12_02_registered_model_architecture.png"
)


# ==========================================================
# FIGURE 03 | Synthetic coverage feasibility
# Source: Phase 9.09 end-to-end synthetic validation
# ==========================================================

eligible = np.array([5, 5, 6])

synthetic_records = 8

coverage = 100 * eligible / synthetic_records

required_records = int(
    np.ceil(0.8 * synthetic_records)
)

fig, ax = plt.subplots(figsize=(8, 5.5))

bars = ax.bar(
    folds,
    coverage,
    color=BLUE,
    width=0.50
)

ax.axhline(
    80,
    linestyle="--",
    color=RED,
    linewidth=1.8,
    label="Registered 80% coverage target"
)

ax.axhline(
    100 * required_records / synthetic_records,
    linestyle=":",
    color=ORANGE,
    linewidth=1.8,
    label="Discrete budget: 7 of 8 records"
)

for bar, value, number in zip(
    bars,
    coverage,
    eligible
):

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 2,
        f"{value:.1f}% ({number}/8)",
        ha="center",
        fontweight="bold"
    )

ax.set_ylim(0, 108)

ax.set_ylabel("Maximum automated coverage (%)")

ax.set_title(
    "Synthetic Coverage Feasibility",
    fontweight="bold"
)

ax.legend(
    loc="lower center",
    frameon=False
)

ax.text(
    0.5,
    -0.15,
    "Synthetic validation only; not held-out empirical performance.",
    transform=ax.transAxes,
    ha="center",
    fontsize=10,
    color=GRAY
)

save_figure(
    fig,
    "12_03_synthetic_coverage_feasibility.png"
)


# ==========================================================
# FIGURE 04 | Readiness validation
# ==========================================================

gate_labels = [
    row["readiness_gate"]
    .replace("_", " ")
    for row in gates
]

fig, ax = plt.subplots(figsize=(10, 7))

positions = np.arange(len(gate_labels))

ax.barh(
    positions,
    np.ones(len(gate_labels)),
    color=GREEN,
    height=0.65
)

ax.set_yticks(positions)
ax.set_yticklabels(gate_labels)

ax.invert_yaxis()

for position in positions:

    ax.text(
        0.5,
        position,
        "PASS",
        color="white",
        ha="center",
        va="center",
        fontweight="bold"
    )

ax.set_xlim(0, 1)

ax.set_xticks([])

ax.spines["bottom"].set_visible(False)

ax.set_title(
    "Calibration Readiness: 13 of 13 Gates Passed",
    fontweight="bold",
    pad=15
)

save_figure(
    fig,
    "12_04_calibration_readiness_validation.png"
)


# ==========================================================
# README documentation
# ==========================================================

README_CONTENT = """\
# DSHC | Phase 9: Independent Evaluation Integration

## Overview

This phase integrates the previously developed components of
Defect-Informed Selective Hierarchical Classification (DSHC)
into a guarded independent evaluation pipeline.

The objective is to prepare a leakage-controlled evaluation
of defect-error association, incremental error prediction,
and defect-informed selective hierarchical classification.

## Research Hypotheses

| Hypothesis | Research objective |
|---|---|
| H1 | Determine whether non-conformance is associated with classification errors after adjustment. |
| H2 | Determine whether predicted defect probability improves error detection. |
| H3 | Determine whether defect-informed hierarchical decisions reduce selective risk at matched coverage. |

## Evaluation Design

The primary population contains 1,726 requirements from
82 projects, with 9 parent and 40 child categories.

Three project-disjoint and leakage-component-controlled
outer folds are preserved.

| Partition | Fold 1 | Fold 2 | Fold 3 | Total slots |
|---|---:|---:|---:|---:|
| Development | 860 | 934 | 779 | 2,573 |
| Calibration | 304 | 285 | 290 | 879 |
| Outer test | 562 | 507 | 657 | 1,726 |

Development and calibration slots can repeat across outer folds.

![Primary partition distribution](outputs/figures/12_01_primary_partition_distribution.png)

## Integrated Models

| Component | Models | Artifacts |
|---|---|---:|
| Hierarchical classification | B02 | 3 |
| Defect prediction | D02 | 3 |
| Error estimation | E00, E03, E04 | 9 |
| Action-risk estimation | AR01–AR04 | 12 |
| Total | 9 model configurations | 27 |

All original model artifacts are preserved.

![Registered model architecture](outputs/figures/12_02_registered_model_architecture.png)

## Completed Work

- Verified the provenance of all registered model artifacts.
- Integrated hierarchical classification and defect prediction.
- Reconstructed matched 155- and 156-dimensional error features.
- Integrated action-specific hierarchical loss estimation.
- Validated selective policies S00–S05 and FINE-only ablations.
- Implemented secondary probability recalibration.
- Implemented empirical threshold calibration.
- Integrated annotation and hierarchical loss sensitivity utilities.
- Validated cluster bootstrap and equal-component weighting.
- Implemented guarded partition access and prediction locking.
- Completed end-to-end synthetic inference validation.

## Validation Findings

The end-to-end synthetic pipeline correctly identified
infeasible 80% coverage budgets rather than forcing
unavailable automated actions.

![Synthetic coverage feasibility](outputs/figures/12_03_synthetic_coverage_feasibility.png)

These synthetic results validate implementation behavior.
They do not measure independent empirical performance.

## Final Readiness

| Component | Result |
|---|---:|
| Frozen artifacts verified | 422 |
| Registered model artifacts | 27 |
| Readiness gates passed | 13/13 |
| Validation checks in readiness review | 1,315 |
| Failed validation checks | 0 |
| Outstanding evaluation requirements | 8 |

![Calibration readiness](outputs/figures/12_04_calibration_readiness_validation.png)

## Primary Scientific Specifications

- Primary classifier: B02
- Primary defect predictor: D02
- Error prediction comparison: E03 versus E04
- Selective classification comparison: S04 versus S05
- Primary coverage target: 80%
- Bootstrap replicates: 10,000
- Multiplicity-adjusted confidence level: 98.333%

These specifications remain unchanged.

## Directory Structure

    independent_evaluation/
    ├── scripts/
    ├── configs/
    ├── models/
    ├── outputs/
    │   ├── figures/
    │   ├── metrics/
    │   ├── predictions/
    │   ├── reports/
    │   ├── tables/
    │   └── validated/
    └── README.md

## Research Limitations and Status

Phase 9 establishes technical readiness for staged empirical
calibration. It does not establish independent predictive
improvement, statistical support for H1–H3, or a formal
risk guarantee.

The next phase conducts empirical calibration, prepares
the final outer-test evaluator, performs hypothesis testing,
and completes outstanding sensitivity analyses.

Frozen DSHC_v1 artifacts remain unchanged.
"""

readme_path = WORK / "README.md"

# Preserve any existing documentation before replacement.
if readme_path.exists():

    backup = WORK / "README.before_phase9_documentation.md"

    index = 1

    while backup.exists():

        backup = WORK / (
            f"README.before_phase9_documentation_{index}.md"
        )

        index += 1

    shutil.copy2(readme_path, backup)

    print(f"Previous README preserved: {backup.name}")

readme_path.write_text(
    README_CONTENT,
    encoding="utf-8"
)

for path in GENERATED:

    if not path.is_file() or path.stat().st_size == 0:

        raise RuntimeError(
            f"Figure generation failed: {path.name}"
        )

    relative = path.relative_to(WORK).as_posix()

    if relative not in README_CONTENT:

        raise RuntimeError(
            f"Figure missing from README: {path.name}"
        )


print("\n" + "=" * 72)
print("12 | FINAL DOCUMENTATION SUMMARY")
print("=" * 72)

print(f"Readiness gates verified     : {len(gates)}/13")
print(f"Model registry verified      : {len(models)}/27")
print(f"Figures generated            : {len(GENERATED)}")
print("Figure resolution            : 300 DPI")
print("README generated             : YES")
print("README figure links          : VERIFIED")
print("Additional model training    : NO")
print("Empirical evaluation         : NOT PERFORMED BY THIS SCRIPT")
print("Frozen artifacts modified    : NO")

print("\nGENERATED FIGURES")

for path in GENERATED:
    print(path.name)

print(
    "\nREADME:",
    readme_path.relative_to(ROOT)
)

print("\n" + "=" * 72)
print("12 | PHASE 9 DOCUMENTATION COMPLETED")
print("=" * 72)
