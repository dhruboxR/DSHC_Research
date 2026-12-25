from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from dshc_dataset_loader import FrozenDatasetLoader
from dshc_training_preprocessing import training_target_profile

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
WORK = ROOT / "experiments/baselines"
OUT = WORK / "outputs"
FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

TABLES = OUT / "tables"
VALIDATED = OUT / "validated"
REPORTS = OUT / "reports"

REPORT = []
SAVED = []


def log(message=""):
    print(message)
    REPORT.append(str(message))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


log("=" * 76)
log("DSHC RESEARCH")
log("PHASE 4 | BASELINE IMPLEMENTATION")
log("08B | IMBALANCE WEIGHT FEASIBILITY")
log("=" * 76)

# 1. Artifact integrity

verified = {}

for path in sorted(VALIDATED.glob("*manifest.json")):

    manifest = json.loads(path.read_text())

    if "exported_artifacts" not in manifest:
        continue

    assert manifest["all_validation_checks_passed"]

    for artifact in manifest["exported_artifacts"]:

        relative = artifact["path"]

        assert sha256(ROOT / relative) == artifact["sha256"]

        verified[relative] = artifact["sha256"]

release_path = FREEZE / "DSHC_v1_release_manifest.json"
release = json.loads(release_path.read_text())
release_hash = sha256(release_path)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

log(f"\nInherited artifacts verified: {len(verified)}")
log(f"Frozen artifacts verified: {len(release['artifacts'])}")

# 2. Training-only weight construction

loader = FrozenDatasetLoader()

records = []

for outer_fold in [1, 2, 3]:

    for crossfit_fold in [1, 2, 3]:

        for tuning_fold in [1, 2, 3]:

            batch = loader.load(
                outer_fold=outer_fold,
                stage="nested_tuning",
                role="tuning_fit",
                crossfit_fold=crossfit_fold,
                tuning_fold=tuning_fold
            )

            batch.require_fit()

            profile = training_target_profile(batch)

            for j, row in profile.iterrows():

                trainable = bool(row["trainable"])

                positive = int(row["positive_records"])
                negative = int(row["negative_records"])

                if trainable:

                    ratio = negative / positive

                    weight_w1 = min(10.0, np.sqrt(ratio))
                    weight_w2 = min(10.0, ratio)

                else:

                    ratio = np.nan
                    weight_w1 = 1.0
                    weight_w2 = 1.0

                records.append({
                    "outer_fold": outer_fold,
                    "crossfit_fold": crossfit_fold,
                    "tuning_fold": tuning_fold,
                    "target": row["target"],
                    "level": "parent" if j < 9 else "child",
                    "training_records": batch.size,
                    "positive_records": positive,
                    "negative_records": negative,
                    "trainable": trainable,
                    "imbalance_ratio": ratio,
                    "B03_weight": 1.0,
                    "B03_W1_weight": weight_w1,
                    "B03_W2_weight": weight_w2
                })

weights = pd.DataFrame(records)

assert len(weights) == 27 * 49

active = weights.loc[weights["trainable"]].copy()

for column in ["B03_W1_weight", "B03_W2_weight"]:

    assert np.isfinite(active[column]).all()
    assert active[column].gt(0).all()
    assert active[column].le(10).all()

assert weights.loc[
    ~weights["trainable"],
    ["B03_W1_weight", "B03_W2_weight"]
].eq(1.0).all().all()

# 3. Weight distribution

log("\nTRAINING-ONLY WEIGHT DISTRIBUTION")

summary = active.groupby("level").agg(
    trainable_targets=("target", "count"),
    median_W1=("B03_W1_weight", "median"),
    mean_W1=("B03_W1_weight", "mean"),
    maximum_W1=("B03_W1_weight", "max"),
    median_W2=("B03_W2_weight", "median"),
    mean_W2=("B03_W2_weight", "mean"),
    maximum_W2=("B03_W2_weight", "max")
).reset_index()

log(summary.round(4).to_string(index=False))

log("\nCAPPING DIAGNOSTICS")

for level in ["parent", "child"]:

    subset = active.loc[active["level"].eq(level)]

    for column in ["B03_W1_weight", "B03_W2_weight"]:

        capped = int(subset[column].eq(10).sum())

        log(
            f"{level} | {column} | "
            f"Capped={capped}/{len(subset)} | "
            f"{100 * capped / len(subset):.2f}%"
        )

# 4. Save weight audit

for filename, frame in [
    ("08B_training_only_weight_audit.csv", weights),
    ("08B_weight_distribution_summary.csv", summary)
]:

    path = TABLES / filename

    frame.to_csv(path, index=False)
    SAVED.append(path)

# 5. Proposed experimental amendment

proposal = {
    "research_name": "DSHC",
    "script": "08B",
    "status": "PROPOSED_NOT_APPROVED",

    "original_baseline_preserved": True,

    "candidates": {
        "B03": "Unweighted masked BCE",
        "B03_W1": "Square-root positive weighting capped at 10",
        "B03_W2": "Inverse-frequency positive weighting capped at 10"
    },

    "weight_source": "Current training partition only",
    "constant_target_policy": "Original masked fallback policy",

    "fixed_parameters": {
        "epochs": 5,
        "learning_rate": 2e-5,
        "batch_size": 8,
        "gradient_accumulation": 2,
        "max_sequence_length": 256,
        "precision": "bf16",
        "seed": 42,
        "threshold": 0.5
    },

    "proposed_initial_experiment": {
        "outer_fold": 1,
        "crossfit_fold": 1,
        "evaluation_scope": "Nested development validation",
        "tuning_folds": [1, 2, 3],
        "candidates": 3,
        "total_training_jobs": 9
    },

    "primary_diagnostic_metric": "Child micro-F1",

    "secondary_diagnostic_metrics": [
        "Child macro-F1",
        "Child macro AP",
        "Empty child prediction rate",
        "Child exact-set error rate"
    ],

    "exploratory_amendment": True,
    "loss_configuration_selected": False,
    "threshold_selected": False,
    "outer_test_access": False,
    "reserved_calibration_access": False,
    "full_transformer_budget_authorized": False
}

proposal_path = (
    WORK / "configs/08B_imbalance_training_proposal.json"
)

proposal_path.write_text(
    json.dumps(proposal, indent=2)
)

SAVED.append(proposal_path)

# 6. Artifact preservation

for relative, expected in verified.items():

    assert sha256(ROOT / relative) == expected

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

assert sha256(release_path) == release_hash

log("\nInherited artifact preservation: PASS")
log("Frozen artifact preservation: PASS")

# 7. Final manifest

manifest = {
    "research_name": "DSHC",
    "phase": 4,
    "script": "08B",

    "verified_inherited_artifacts": len(verified),
    "frozen_artifacts_verified": len(release["artifacts"]),

    "nested_training_designs_audited": 27,
    "weight_audit_records": len(weights),
    "trainable_target_records": len(active),

    "all_validation_checks_passed": True,
    "imbalance_weight_audit_completed": True,

    "protocol_amendment_proposed": True,
    "protocol_amendment_approved": False,

    "model_training_performed": False,
    "loss_configuration_selected": False,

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
    VALIDATED / "08B_imbalance_weight_feasibility_manifest.json"
).write_text(json.dumps(manifest, indent=2))

log("\n" + "=" * 76)
log("08B | FINAL IMBALANCE WEIGHT FEASIBILITY SUMMARY")
log("=" * 76)

log("Nested training designs audited : 27")
log(f"Weight audit records            : {len(weights)}")
log(f"Trainable target records        : {len(active)}")
log("Candidate loss configurations   : 3")
log("Proposed pilot training jobs    : 9")
log("Original B03 preserved          : YES")
log("Protocol amendment              : PROPOSED")
log("Model retraining                : NO")
log("Outer test access               : BLOCKED")

(
    REPORTS / "08B_imbalance_weight_feasibility_report.txt"
).write_text("\n".join(REPORT) + "\n")
