from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score
)

from dshc_dataset_loader import FrozenDatasetLoader

# ============================================================
# DSHC RESEARCH
# PHASE 4 | BASELINE IMPLEMENTATION
# 08A | TRANSFORMER PREDICTION COLLAPSE DIAGNOSTICS
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
WORK = ROOT / "experiments/baselines"
OUT = WORK / "outputs"

TABLES = OUT / "tables"
METRICS = OUT / "metrics"
VALIDATED = OUT / "validated"
REPORTS = OUT / "reports"
PREDICTIONS = OUT / "predictions"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

REPORT = []
SAVED = []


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


def save_table(filename, rows):
    path = TABLES / filename
    pd.DataFrame(rows).to_csv(path, index=False)
    SAVED.append(path)


log("=" * 78)
log("DSHC RESEARCH")
log("08A | TRANSFORMER PREDICTION COLLAPSE DIAGNOSTICS")
log("=" * 78)

# ============================================================
# 1. ARTIFACT INTEGRITY
# ============================================================

log("\n1. ARTIFACT INTEGRITY")

manifests = sorted(VALIDATED.glob("0[0-8]_*manifest.json"))

verified = {}

for path in manifests:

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

for artifact in release["artifacts"]:
    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

log(f"Inherited artifacts verified: {len(verified)}")
log(f"Frozen artifacts verified: {len(release['artifacts'])}")

# ============================================================
# 2. MATCHED DEVELOPMENT DATA
# ============================================================

log("\n2. MATCHED DEVELOPMENT DATA")

loader = FrozenDatasetLoader()

fit = loader.load(
    outer_fold=1,
    stage="crossfit",
    role="crossfit_fit",
    crossfit_fold=1
)

holdout = loader.load(
    outer_fold=1,
    stage="crossfit",
    role="crossfit_holdout",
    crossfit_fold=1
)

fit.require_fit()

targets = loader.classification_columns
parents = loader.taxonomy["parent_target_columns"]
children = loader.taxonomy["child_target_columns"]

ids = holdout.metadata["requirementID"]

y = holdout.targets[targets].to_numpy(dtype=int)

training_prevalence = (
    fit.targets[targets].mean().to_numpy()
)

mask = (
    (training_prevalence > 0)
    & (training_prevalence < 1)
)

files = {
    "B01": "03_B01_primary_development_oof_predictions.csv",
    "B02": "04_B02_primary_development_oof_predictions.csv",
    "B03_pilot": "08_B03_pilot_predictions.csv"
}

probabilities = {}

for model_id, filename in files.items():

    frame = pd.read_csv(
        PREDICTIONS / filename,
        dtype={"requirementID": str}
    )

    frame = frame.loc[
        frame["outer_fold"].eq(1)
        & frame["crossfit_fold"].eq(1)
    ]

    assert frame["requirementID"].is_unique
    assert set(frame["requirementID"]) == set(ids)

    frame = frame.set_index("requirementID").loc[ids]

    p = frame[
        [f"prob__{target}" for target in targets]
    ].to_numpy(dtype=float)

    assert p.shape == (260, 49)
    assert np.isfinite(p).all()
    assert np.all((p >= 0) & (p <= 1))

    assert np.allclose(
        p[:, ~mask],
        training_prevalence[~mask]
    )

    probabilities[model_id] = p

log("All three prediction matrices aligned: PASS")
log(f"Validation records: {len(y)}")
log(f"Trainable target dimensions: {mask.sum()}")

# ============================================================
# 3. GOLD LABEL IMBALANCE
# ============================================================

log("\n3. GOLD LABEL IMBALANCE")

for name, indices in [
    ("Parent", slice(0, 9)),
    ("Child", slice(9, 49))
]:

    prevalence = training_prevalence[indices]

    log(
        f"{name} training positive density: "
        f"{prevalence.mean():.6f}"
    )

    log(
        f"{name} maximum label prevalence: "
        f"{prevalence.max():.6f}"
    )

# ============================================================
# 4. PER-LABEL RANKING DIAGNOSTICS
# ============================================================

log("\n4. PER-LABEL RANKING DIAGNOSTICS")

label_rows = []

for model_id, p in probabilities.items():

    for j, target in enumerate(targets):

        gold = y[:, j]
        scores = p[:, j]

        both_classes = len(np.unique(gold)) == 2

        positive_scores = scores[gold == 1]
        negative_scores = scores[gold == 0]

        label_rows.append({
            "model_id": model_id,
            "target": target,
            "level": "parent" if j < 9 else "child",
            "trainable": bool(mask[j]),
            "training_prevalence": training_prevalence[j],
            "validation_positives": int(gold.sum()),
            "validation_negatives": int((gold == 0).sum()),
            "validation_prevalence": gold.mean(),

            "average_precision": (
                average_precision_score(gold, scores)
                if both_classes else np.nan
            ),

            "auroc": (
                roc_auc_score(gold, scores)
                if both_classes else np.nan
            ),

            "mean_positive_probability": (
                positive_scores.mean()
                if len(positive_scores) else np.nan
            ),

            "mean_negative_probability": (
                negative_scores.mean()
                if len(negative_scores) else np.nan
            ),

            "maximum_probability": scores.max(),

            "predicted_positives_at_05":
                int((scores >= 0.5).sum())
        })

label_df = pd.DataFrame(label_rows)

label_df["ap_above_prevalence"] = (
    label_df["average_precision"]
    - label_df["validation_prevalence"]
)

save_table(
    "08A_per_label_ranking_diagnostics.csv",
    label_df
)

supported = label_df.loc[
    label_df["trainable"]
    & label_df["auroc"].notna()
]

ranking_summary = supported.groupby(
    ["model_id", "level"]
).agg(
    evaluated_labels=("target", "count"),
    macro_ap=("average_precision", "mean"),
    macro_auroc=("auroc", "mean"),
    mean_ap_above_prevalence=(
        "ap_above_prevalence", "mean"
    )
).reset_index()

log(ranking_summary.round(4).to_string(index=False))

save_table(
    "08A_ranking_summary.csv",
    ranking_summary
)

# ============================================================
# 5. PROBABILITY DISTRIBUTION
# ============================================================

log("\n5. PROBABILITY DISTRIBUTION")

distribution = []

for model_id, p in probabilities.items():

    for level, indices in [
        ("parent", np.arange(9)),
        ("child", np.arange(9, 49))
    ]:

        indices = indices[mask[indices]]

        scores = p[:, indices]
        gold = y[:, indices]

        maximum = scores.max(axis=1)

        distribution.append({
            "model_id": model_id,
            "level": level,
            "mean_probability": scores.mean(),
            "maximum_probability": scores.max(),
            "median_record_max_probability":
                np.median(maximum),
            "p95_record_max_probability":
                np.percentile(maximum, 95),
            "mean_positive_probability":
                scores[gold == 1].mean(),
            "mean_negative_probability":
                scores[gold == 0].mean(),
            "empty_prediction_rate_at_05":
                (maximum < 0.5).mean()
        })

distribution_df = pd.DataFrame(distribution)

log(distribution_df.round(4).to_string(index=False))

save_table(
    "08A_probability_distribution.csv",
    distribution_df
)

# ============================================================
# 6. LOSS DECOMPOSITION
# ============================================================

log("\n6. POSITIVE AND NEGATIVE LOSS DECOMPOSITION")

loss_rows = []

for model_id, p in probabilities.items():

    # Restrict the analysis to trainable dimensions,
    # matching the pilot loss mask.

    gold = y[:, mask]

    clipped = np.clip(
        p[:, mask], 1e-12, 1 - 1e-12
    )

    positive_loss = -np.log(clipped[gold == 1])
    negative_loss = -np.log(1 - clipped[gold == 0])

    total_cells = gold.size

    loss_rows.append({
        "model_id": model_id,
        "positive_cells": len(positive_loss),
        "negative_cells": len(negative_loss),
        "positive_cell_fraction":
            len(positive_loss) / total_cells,
        "mean_positive_loss": positive_loss.mean(),
        "mean_negative_loss": negative_loss.mean(),
        "positive_loss_contribution":
            positive_loss.sum() / total_cells,
        "negative_loss_contribution":
            negative_loss.sum() / total_cells,
        "masked_bce": (
            positive_loss.sum() + negative_loss.sum()
        ) / total_cells
    })

loss_df = pd.DataFrame(loss_rows)

log(loss_df.round(4).to_string(index=False))

save_table(
    "08A_masked_loss_decomposition.csv",
    loss_df
)

# ============================================================
# 7. EXPLORATORY THRESHOLD DIAGNOSTICS
# ============================================================

log("\n7. EXPLORATORY THRESHOLD DIAGNOSTICS")

# Diagnostic only. These thresholds must not be selected
# using this crossfit holdout.

thresholds = [
    0.01, 0.025, 0.05, 0.075,
    0.10, 0.15, 0.20, 0.25,
    0.30, 0.40, 0.50
]

threshold_rows = []

for model_id, p in probabilities.items():

    for threshold in thresholds:

        prediction = (
            p[:, 9:] >= threshold
        ).astype(int)

        gold = y[:, 9:]

        threshold_rows.append({
            "model_id": model_id,
            "diagnostic_threshold": threshold,
            "child_micro_f1": f1_score(
                gold,
                prediction,
                average="micro",
                zero_division=0
            ),
            "child_macro_f1": f1_score(
                gold,
                prediction,
                average="macro",
                zero_division=0
            ),
            "empty_child_prediction_rate": (
                prediction.sum(axis=1) == 0
            ).mean(),
            "mean_predicted_cardinality":
                prediction.sum(axis=1).mean(),
            "exact_set_error_rate":
                np.any(prediction != gold, axis=1).mean()
        })

threshold_df = pd.DataFrame(threshold_rows)

log(
    threshold_df.loc[
        threshold_df["model_id"].eq("B03_pilot")
    ].round(4).to_string(index=False)
)

save_table(
    "08A_exploratory_threshold_diagnostics.csv",
    threshold_df
)

log("\nNo threshold selected.")
log("Registered prediction threshold remains 0.5.")

# ============================================================
# 8. FINAL PRESERVATION
# ============================================================

log("\n8. ARTIFACT PRESERVATION")

for relative, expected in verified.items():
    assert sha256(ROOT / relative) == expected

for artifact in release["artifacts"]:
    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

assert sha256(release_path) == release_hash

log("Inherited artifacts preserved: PASS")
log("Frozen artifacts preserved: PASS")

# ============================================================
# 9. FINAL DIAGNOSTIC MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",
    "phase": 4,
    "script": "08A",
    "diagnostic_records": len(y),
    "classification_dimensions": len(targets),
    "models_compared": list(probabilities),
    "label_diagnostic_records": len(label_df),
    "threshold_diagnostic_records": len(threshold_df),
    "frozen_artifacts_verified": len(release["artifacts"]),
    "verified_inherited_artifacts": len(verified),
    "all_validation_checks_passed": True,
    "diagnostics_completed": True,
    "threshold_selected": False,
    "registered_threshold_modified": False,
    "training_loss_modified": False,
    "model_retraining_performed": False,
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

(
    VALIDATED /
    "08A_transformer_collapse_diagnostics_manifest.json"
).write_text(
    json.dumps(manifest, indent=2)
)

log("\n" + "=" * 78)
log("08A | TRANSFORMER COLLAPSE DIAGNOSTICS COMPLETED")
log("=" * 78)

log("Prediction diagnostics: COMPLETED")
log("Threshold modification: NO")
log("Model retraining: NO")
log("Full transformer budget: NOT APPROVED")
log("Outer test access: BLOCKED")

(
    REPORTS /
    "08A_transformer_collapse_diagnostics_report.txt"
).write_text("\n".join(REPORT) + "\n")
