from pathlib import Path
from datetime import datetime
import hashlib
import json

import numpy as np
import pandas as pd

from sklearn.metrics import f1_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dshc_dataset_loader import FrozenDatasetLoader


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
WORK = ROOT / "experiments/baselines"
OUT = WORK / "outputs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

VALIDATED = OUT / "validated"
TABLES = OUT / "tables"
METRICS = OUT / "metrics"
PREDICTIONS = OUT / "predictions"
FIGURES = OUT / "figures"
REPORTS = OUT / "reports"

REPORT = []
SAVED = []
CHECKS = []


def log(message=""):
    print(message, flush=True)
    REPORT.append(str(message))


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def save_csv(path, data):

    pd.DataFrame(data).to_csv(path, index=False)
    SAVED.append(path)


def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=2, allow_nan=False)
    )

    SAVED.append(path)


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL"
    })

    log(f"{name:62s}: {'PASS' if passed else 'FAIL'}")

    if not passed:
        raise RuntimeError(name)


log("=" * 78)
log("DSHC RESEARCH")
log("PHASE 4 | BASELINE IMPLEMENTATION")
log("08D | MATCHED TRANSFORMER BASELINE ASSESSMENT")
log("=" * 78)
log(f"Execution time: {datetime.now().isoformat()}")


# ============================================================
# 1. ARTIFACT INTEGRITY
# ============================================================

log("\n1. ARTIFACT INTEGRITY")

verified = {}

for path in sorted(VALIDATED.glob("*manifest.json")):

    if path.name.startswith("08D_"):
        continue

    manifest = read_json(path)

    if "exported_artifacts" not in manifest:
        continue

    assert manifest["all_validation_checks_passed"]

    for artifact in manifest["exported_artifacts"]:

        relative = artifact["path"]

        assert sha256(ROOT / relative) == artifact["sha256"]

        verified[relative] = artifact["sha256"]

release_path = FREEZE / "DSHC_v1_release_manifest.json"
release = read_json(release_path)

release_hash = sha256(release_path)

initialization = read_json(
    VALIDATED /
    "00_baseline_workspace_initialization_manifest.json"
)

check(
    "Frozen release manifest unchanged",
    release_hash ==
    initialization["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

log(f"Inherited artifacts verified: {len(verified)}")
log(f"Frozen artifacts verified: {len(release['artifacts'])}")


# ============================================================
# 2. LOAD MATCHED EXPERIMENTAL RESULTS
# ============================================================

log("\n2. LOAD MATCHED EXPERIMENTAL RESULTS")

b02 = pd.read_csv(
    TABLES / "04_B02_nested_tuning_results.csv"
)

transformer = pd.read_csv(
    METRICS / "08C_final_epoch_pilot_results.csv"
)

predictions = pd.read_csv(
    PREDICTIONS / "08C_nested_pilot_predictions.csv",
    dtype={"requirementID": str}
)

b02 = b02.loc[
    b02["outer_fold"].eq(1)
    & b02["crossfit_fold"].eq(1)
    & b02["stage"].eq("nested_tuning")
].copy()

check(
    "Nine matched B02 tuning results available",
    len(b02) == 9
)

check(
    "Nine transformer pilot results available",
    len(transformer) == 9
)

check(
    "Transformer final epoch fixed at five",
    transformer["epoch"].eq(5).all()
)

check(
    "Transformer predictions unique",
    not predictions.duplicated(
        ["candidate", "tuning_fold", "requirementID"]
    ).any()
)


# ============================================================
# 3. RECONCILE VALIDATION PARTITIONS
# ============================================================

log("\n3. MATCHED VALIDATION PARTITIONS")

loader = FrozenDatasetLoader()

targets = loader.classification_columns
children = loader.taxonomy["child_target_columns"]

reconciliation = []
prediction_diagnostics = []

for fold in [1, 2, 3]:

    fit = loader.load(
        outer_fold=1,
        stage="nested_tuning",
        role="tuning_fit",
        crossfit_fold=1,
        tuning_fold=fold
    )

    validation = loader.load(
        outer_fold=1,
        stage="nested_tuning",
        role="tuning_validation",
        crossfit_fold=1,
        tuning_fold=fold
    )

    b02_fold = b02.loc[
        b02["tuning_fold"].eq(fold)
    ]

    check(
        f"Fold {fold}: B02 training size reconciled",
        b02_fold["training_records"].eq(fit.size).all()
    )

    check(
        f"Fold {fold}: B02 validation size reconciled",
        b02_fold["validation_records"]
        .eq(validation.size).all()
    )

    for candidate in ["B03", "B03_W1", "B03_W2"]:

        subset = predictions.loc[
            predictions["candidate"].eq(candidate)
            & predictions["tuning_fold"].eq(fold)
        ].copy()

        ids = validation.metadata["requirementID"]

        check(
            f"{candidate}/Fold {fold}: prediction identifiers",
            len(subset) == validation.size
            and set(subset["requirementID"]) == set(ids)
        )

        subset = subset.set_index("requirementID").loc[ids]

        p = subset[
            [f"prob__{target}" for target in children]
        ].to_numpy(dtype=float)

        y = validation.targets[children].to_numpy(dtype=int)

        assert np.isfinite(p).all()
        assert np.all((p >= 0) & (p <= 1))

        pred = (p >= 0.5).astype(int)

        stored = transformer.loc[
            transformer["candidate"].eq(candidate)
            & transformer["tuning_fold"].eq(fold)
        ].iloc[0]

        computed_f1 = f1_score(
            y, pred,
            average="micro",
            zero_division=0
        )

        check(
            f"{candidate}/Fold {fold}: child F1 reproduced",
            np.isclose(
                computed_f1,
                stored["child_micro_f1"]
            )
        )

        label_counts = pred.sum(axis=0)
        total_predictions = int(label_counts.sum())

        prediction_diagnostics.append({
            "candidate": candidate,
            "tuning_fold": fold,
            "validation_records": validation.size,
            "gold_active_child_labels":
                int((y.sum(axis=0) > 0).sum()),
            "predicted_active_child_labels":
                int((label_counts > 0).sum()),
            "total_child_predictions": total_predictions,
            "mean_predicted_cardinality":
                float(pred.sum(axis=1).mean()),
            "mean_gold_cardinality":
                float(y.sum(axis=1).mean()),
            "dominant_predicted_label": (
                children[int(label_counts.argmax())]
                if total_predictions else None
            ),
            "dominant_label_prediction_share": (
                float(label_counts.max() / total_predictions)
                if total_predictions else np.nan
            )
        })

    reconciliation.append({
        "tuning_fold": fold,
        "training_records": fit.size,
        "validation_records": validation.size,
        "training_projects":
            fit.metadata["projectID"].nunique(),
        "validation_projects":
            validation.metadata["projectID"].nunique()
    })


# ============================================================
# 4. MATCHED BASELINE COMPARISON
# ============================================================

log("\n4. MATCHED BASELINE COMPARISON")

metric_columns = [
    "parent_micro_f1",
    "child_micro_f1",
    "child_macro_f1",
    "child_exact_set_error_rate",
    "empty_child_prediction_rate"
]

comparison = []

# Preserve all registered B02 configurations.

for _, row in b02.iterrows():

    comparison.append({
        "candidate": f"B02_C{row['C']:g}",
        "tuning_fold": int(row["tuning_fold"]),
        **{
            metric: float(row[metric])
            for metric in metric_columns
        }
    })

for _, row in transformer.iterrows():

    comparison.append({
        "candidate": row["candidate"],
        "tuning_fold": int(row["tuning_fold"]),
        **{
            metric: float(row[metric])
            for metric in metric_columns
        }
    })

comparison = pd.DataFrame(comparison)

summary = comparison.groupby(
    "candidate"
)[metric_columns].mean().reset_index()

log(summary.round(4).to_string(index=False))

log("\nPer-fold child micro-F1:")

log(
    comparison.pivot(
        index="tuning_fold",
        columns="candidate",
        values="child_micro_f1"
    ).round(4).to_string()
)

# Compare against the strongest B02 configuration
# within the previously registered grid.

b02_summary = summary.loc[
    summary["candidate"].str.startswith("B02")
]

best_b02 = b02_summary.sort_values(
    "child_micro_f1",
    ascending=False,
    kind="stable"
).iloc[0]

w2 = summary.loc[
    summary["candidate"].eq("B03_W2")
].iloc[0]

difference = (
    w2["child_micro_f1"]
    - best_b02["child_micro_f1"]
)

macro_difference = (
    w2["child_macro_f1"]
    - best_b02["child_macro_f1"]
)

error_reduction = (
    best_b02["child_exact_set_error_rate"]
    - w2["child_exact_set_error_rate"]
)

log("\nEXPLORATORY W2 COMPARISON")

log(f"Best registered B02: {best_b02['candidate']}")
log(f"B02 mean child micro-F1: {best_b02['child_micro_f1']:.4f}")
log(f"W2 mean child micro-F1: {w2['child_micro_f1']:.4f}")
log(f"Micro-F1 difference: {difference:+.4f}")
log(f"Macro-F1 difference: {macro_difference:+.4f}")
log(f"Exact-set error reduction: {error_reduction:+.4f}")


# ============================================================
# 5. LABEL DIVERSITY DIAGNOSTICS
# ============================================================

log("\n5. LABEL DIVERSITY DIAGNOSTICS")

diagnostics = pd.DataFrame(prediction_diagnostics)

log(
    diagnostics.loc[
        diagnostics["candidate"].eq("B03_W2")
    ].round(4).to_string(index=False)
)

save_csv(
    TABLES / "08D_label_diversity_diagnostics.csv",
    diagnostics
)

save_csv(
    TABLES / "08D_matched_partition_reconciliation.csv",
    reconciliation
)

save_csv(
    METRICS / "08D_matched_nested_comparison.csv",
    comparison
)

save_csv(
    METRICS / "08D_mean_nested_comparison.csv",
    summary
)


# ============================================================
# 6. COMPARISON FIGURES
# ============================================================

log("\n6. COMPARISON FIGURES")

selected = comparison.loc[
    comparison["candidate"].isin([
        best_b02["candidate"],
        "B03",
        "B03_W1",
        "B03_W2"
    ])
]

for metric, title, filename in [
    (
        "child_micro_f1",
        "Matched Nested Validation: Child Micro-F1",
        "08D_matched_child_micro_f1.png"
    ),
    (
        "child_macro_f1",
        "Matched Nested Validation: Child Macro-F1",
        "08D_matched_child_macro_f1.png"
    ),
    (
        "empty_child_prediction_rate",
        "Matched Nested Validation: Empty Predictions",
        "08D_matched_empty_predictions.png"
    )
]:

    fig, ax = plt.subplots(figsize=(8, 5))

    selected.pivot(
        index="tuning_fold",
        columns="candidate",
        values=metric
    ).plot.bar(ax=ax, rot=0)

    ax.set_title(title)
    ax.set_xlabel("Nested validation fold")
    ax.set_ylabel(metric.replace("_", " "))
    ax.grid(axis="y", alpha=0.2)

    path = FIGURES / filename

    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)

    SAVED.append(path)


# ============================================================
# 7. PRELIMINARY COMPUTATIONAL REVIEW
# ============================================================

log("\n7. PRELIMINARY COMPUTATIONAL REVIEW")

pilot_resource = read_json(
    VALIDATED /
    "08_transformer_pilot_resource_estimate.json"
)

job_seconds = float(
    transformer["execution_seconds"].mean()
)

budget = {
    "mean_nested_pilot_job_seconds": job_seconds,

    "rough_120_job_nested_equivalent_hours":
        job_seconds * 120 / 3600,

    "rough_480_job_nested_equivalent_hours":
        job_seconds * 480 / 3600,

    "original_600_record_pilot_training_seconds":
        pilot_resource["pilot_training_seconds"],

    "maximum_weighted_pilot_allocated_vram_mib":
        float(transformer["peak_allocated_vram_mib"].max()),

    "full_budget_approved": False,

    "estimate_limitation":
        "Pilot-equivalent jobs only; partition-size "
        "adjustment and execution overhead pending."
}

for key, value in budget.items():
    log(f"{key}: {value}")

save_json(
    VALIDATED / "08D_preliminary_resource_review.json",
    budget
)


# ============================================================
# 8. EXPLORATORY DECISION RECORD
# ============================================================

decision = {
    "research_name": "DSHC",
    "script": "08D",

    "evaluation_scope":
        "Exploratory matched nested development validation",

    "outer_fold": 1,
    "crossfit_fold": 1,

    "best_observed_B02_configuration":
        str(best_b02["candidate"]),

    "B02_mean_child_micro_f1":
        float(best_b02["child_micro_f1"]),

    "W2_mean_child_micro_f1":
        float(w2["child_micro_f1"]),

    "W2_micro_f1_difference": float(difference),
    "W2_macro_f1_difference": float(macro_difference),
    "W2_exact_set_error_reduction": float(error_reduction),

    "original_B03_preserved": True,
    "weighted_probability_calibration_validated": False,
    "W2_primary_configuration_approved": False,
    "primary_protocol_amendment_approved": False,
    "full_transformer_budget_authorized": False,
    "outer_test_execution_authorized": False
}

save_json(
    WORK / "configs/08D_exploratory_decision_record.json",
    decision
)


# ============================================================
# 9. ARTIFACT PRESERVATION
# ============================================================

log("\n9. ARTIFACT PRESERVATION")

for relative, expected in verified.items():

    assert sha256(ROOT / relative) == expected

check("Inherited artifacts preserved", True)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check("All 422 frozen artifacts preserved", True)

check(
    "Frozen release manifest preserved",
    sha256(release_path) == release_hash
)

save_csv(
    TABLES / "08D_validation_checks.csv",
    CHECKS
)


# ============================================================
# 10. FINAL MANIFEST
# ============================================================

save_json(
    VALIDATED /
    "08D_matched_transformer_assessment_manifest.json",
    {
        "research_name": "DSHC",
        "phase": 4,
        "script": "08D",

        "verified_inherited_artifacts": len(verified),
        "frozen_artifacts_verified": 422,

        "matched_nested_folds": 3,
        "configurations_compared": 6,
        "comparison_records": len(comparison),
        "figures_generated": 3,

        "validation_checks": len(CHECKS),
        "all_validation_checks_passed": True,

        "matched_baseline_assessment_completed": True,
        "model_training_performed": False,

        "primary_transformer_selected": False,
        "protocol_amendment_approved": False,
        "full_transformer_budget_authorized": False,

        "outer_test_execution_authorized": False,
        "empirical_hypotheses_tested": False,
        "frozen_artifacts_modified": False,

        "exported_artifacts": [
            {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256(path)
            }
            for path in SAVED
        ]
    }
)

log("\n" + "=" * 78)
log("08D | FINAL MATCHED BASELINE ASSESSMENT")
log("=" * 78)

log("Matched nested folds          : 3")
log("Configurations compared       : 6")
log(f"Comparison records           : {len(comparison)}")
log(f"Validation checks            : {len(CHECKS)}")
log(f"W2 micro-F1 difference       : {difference:+.4f}")
log(f"W2 macro-F1 difference       : {macro_difference:+.4f}")
log("Figures generated             : 3")
log("Additional model training     : NO")
log("Primary loss selection        : PENDING")
log("Full transformer budget       : NOT APPROVED")
log("Outer test access             : BLOCKED")

(
    REPORTS /
    "08D_matched_transformer_baseline_assessment_report.txt"
).write_text("\n".join(REPORT) + "\n")
