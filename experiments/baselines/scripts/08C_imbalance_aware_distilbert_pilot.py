from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import math
import random
import time
import gc

import numpy as np
import pandas as pd
import psutil
import torch

from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

from sklearn.metrics import (
    f1_score,
    average_precision_score,
    roc_auc_score
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dshc_dataset_loader import FrozenDatasetLoader
from dshc_training_preprocessing import training_target_profile


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
WORK = ROOT / "experiments/baselines"
OUT = WORK / "outputs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

VALIDATED = OUT / "validated"
TABLES = OUT / "tables"
METRICS = OUT / "metrics"
FIGURES = OUT / "figures"
REPORTS = OUT / "reports"
PREDICTIONS = OUT / "predictions"

SEED = 42
EPOCHS = 5
BATCH_SIZE = 8
ACCUMULATION = 2
MAX_LENGTH = 256
LR = 2e-5
THRESHOLD = 0.5

CANDIDATES = ["B03", "B03_W1", "B03_W2"]

REPORT = []
SAVED = []
HISTORY = []
RESULTS = []
WEIGHTS = []
PREDICTION_ROWS = []

START = time.perf_counter()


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


def save_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)
    SAVED.append(path)


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False)
    )
    SAVED.append(path)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


parser = argparse.ArgumentParser()

parser.add_argument(
    "--approve-exploratory",
    action="store_true"
)

args = parser.parse_args()

require(
    args.approve_exploratory,
    "Explicit exploratory experiment approval required."
)

log("=" * 78)
log("DSHC RESEARCH")
log("PHASE 4 | BASELINE IMPLEMENTATION")
log("08C | CONTROLLED IMBALANCE-AWARE DISTILBERT PILOT")
log("=" * 78)
log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. ARTIFACT VERIFICATION
# ============================================================

log("\n1. ARTIFACT VERIFICATION")

verified = {}

for path in sorted(VALIDATED.glob("*manifest.json")):

    if path.name.startswith("08C_"):
        continue

    manifest = read_json(path)

    if "exported_artifacts" not in manifest:
        continue

    require(
        manifest["all_validation_checks_passed"],
        f"Invalid inherited manifest: {path.name}"
    )

    for artifact in manifest["exported_artifacts"]:

        relative = artifact["path"]

        require(
            sha256(ROOT / relative) == artifact["sha256"],
            f"Modified artifact: {relative}"
        )

        verified[relative] = artifact["sha256"]

release_path = FREEZE / "DSHC_v1_release_manifest.json"
release = read_json(release_path)

release_hash = sha256(release_path)

initialization = read_json(
    VALIDATED /
    "00_baseline_workspace_initialization_manifest.json"
)

require(
    release_hash ==
    initialization["frozen_release_manifest_sha256"],
    "Frozen release manifest changed."
)

for artifact in release["artifacts"]:

    require(
        sha256(FREEZE / artifact["path"])
        == artifact["sha256"],
        artifact["path"]
    )

log(f"Inherited artifacts verified: {len(verified)}")
log(f"Frozen artifacts verified: {len(release['artifacts'])}")

proposal = read_json(
    WORK / "configs/08B_imbalance_training_proposal.json"
)

require(
    proposal["status"] == "PROPOSED_NOT_APPROVED",
    "Unexpected proposal status."
)

require(
    proposal["proposed_initial_experiment"]
    ["total_training_jobs"] == 9,
    "Unexpected experiment budget."
)

# ============================================================
# 2. CHECKPOINT AND HARDWARE
# ============================================================

log("\n2. CHECKPOINT AND HARDWARE")

checkpoint = read_json(
    VALIDATED / "07_checkpoint_manifest.json"
)

checkpoint_path = Path(checkpoint["local_path"])

for artifact in checkpoint["files"]:

    require(
        sha256(checkpoint_path / artifact["filename"])
        == artifact["sha256"],
        "Pretrained checkpoint changed."
    )

require(torch.cuda.is_available(), "CUDA unavailable.")
require(torch.cuda.is_bf16_supported(), "BF16 unavailable.")

torch.set_num_threads(2)

DEVICE = torch.device("cuda")

tokenizer = AutoTokenizer.from_pretrained(
    checkpoint_path,
    local_files_only=True,
    trust_remote_code=False
)

loader = FrozenDatasetLoader()
TARGETS = loader.classification_columns

weight_audit = pd.read_csv(
    TABLES / "08B_training_only_weight_audit.csv"
)

log(f"GPU: {torch.cuda.get_device_name(0)}")
log(f"Checkpoint revision: {checkpoint['revision']}")

# ============================================================
# 3. TRAINING UTILITIES
# ============================================================

def reset_seed():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def make_dataset(batch):

    encoded = tokenizer(
        batch.text.tolist(),
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    labels = torch.tensor(
        batch.targets.to_numpy(dtype=np.float32)
    )

    return TensorDataset(
        encoded["input_ids"],
        encoded["attention_mask"],
        labels
    )


def evaluate_metrics(y, p, mask):

    require(
        np.isfinite(p).all()
        and np.all((p >= 0) & (p <= 1)),
        "Invalid probabilities."
    )

    pred = (p >= THRESHOLD).astype(int)

    gc = y[:, 9:]
    pc = pred[:, 9:]

    aps = []
    aucs = []

    for j in range(9, 49):

        if mask[j] and len(np.unique(y[:, j])) == 2:

            aps.append(
                average_precision_score(y[:, j], p[:, j])
            )

            aucs.append(
                roc_auc_score(y[:, j], p[:, j])
            )

    clipped = np.clip(
        p[:, mask].astype(np.float64),
        1e-12,
        1 - 1e-12
    )

    gold_masked = y[:, mask]

    bce = -np.mean(
        gold_masked * np.log(clipped)
        + (1 - gold_masked) * np.log1p(-clipped)
    )

    return {
        "parent_micro_f1": float(
            f1_score(
                y[:, :9], pred[:, :9],
                average="micro", zero_division=0
            )
        ),
        "child_micro_f1": float(
            f1_score(
                gc, pc,
                average="micro", zero_division=0
            )
        ),
        "child_macro_f1": float(
            f1_score(
                gc, pc,
                average="macro", zero_division=0
            )
        ),
        "child_macro_ap": (
            float(np.mean(aps)) if aps else np.nan
        ),
        "child_macro_auroc": (
            float(np.mean(aucs)) if aucs else np.nan
        ),
        "ranking_labels_evaluated": len(aps),
        "child_exact_set_error_rate": float(
            np.any(gc != pc, axis=1).mean()
        ),
        "empty_child_prediction_rate": float(
            (pc.sum(axis=1) == 0).mean()
        ),
        "mean_predicted_child_cardinality": float(
            pc.sum(axis=1).mean()
        ),
        "unweighted_masked_bce": float(bce)
    }


# ============================================================
# 4. CONTROLLED TRAINING JOB
# ============================================================

def run_job(candidate, tuning_fold, fit, validation):

    reset_seed()

    fit.require_fit()

    for column in [
        "requirementID", "projectID", "leakage_group"
    ]:

        require(
            set(fit.metadata[column]).isdisjoint(
                validation.metadata[column]
            ),
            f"Partition overlap: {column}"
        )

    profile = training_target_profile(fit)

    positive = profile[
        "positive_records"
    ].to_numpy(dtype=float)

    negative = profile[
        "negative_records"
    ].to_numpy(dtype=float)

    mask = profile["trainable"].to_numpy(dtype=bool)

    prevalence = profile[
        "training_prevalence"
    ].to_numpy(dtype=float)

    require(mask.any(), "No trainable targets.")

    weights = np.ones(len(TARGETS))

    ratio = negative[mask] / positive[mask]

    if candidate == "B03_W1":

        weights[mask] = np.minimum(
            10.0, np.sqrt(ratio)
        )

    elif candidate == "B03_W2":

        weights[mask] = np.minimum(
            10.0, ratio
        )

    # Reconcile weights against Script 08B.

    audit = weight_audit.loc[
        weight_audit["outer_fold"].eq(1)
        & weight_audit["crossfit_fold"].eq(1)
        & weight_audit["tuning_fold"].eq(tuning_fold)
    ].set_index("target").loc[TARGETS]

    require(
        np.allclose(
            weights,
            audit[f"{candidate}_weight"].to_numpy()
        ),
        "Weight audit mismatch."
    )

    for j, target in enumerate(TARGETS):

        WEIGHTS.append({
            "candidate": candidate,
            "tuning_fold": tuning_fold,
            "target": target,
            "trainable": bool(mask[j]),
            "positive_records": int(positive[j]),
            "negative_records": int(negative[j]),
            "positive_weight": float(weights[j])
        })

    mask_tensor = torch.tensor(
        mask, dtype=torch.bool, device=DEVICE
    )

    weight_tensor = torch.tensor(
        weights[mask],
        dtype=torch.float32,
        device=DEVICE
    )

    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=weight_tensor
    )

    train_dataset = make_dataset(fit)
    validation_dataset = make_dataset(validation)

    generator = torch.Generator().manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=True
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    total_steps = (
        math.ceil(len(train_loader) / ACCUMULATION)
        * EPOCHS
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint_path,
        num_labels=49,
        problem_type="multi_label_classification",
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=0.01
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=math.ceil(total_steps * 0.1),
        num_training_steps=total_steps
    )

    torch.cuda.reset_peak_memory_stats()

    job_start = time.perf_counter()
    optimizer_steps = 0

    for epoch in range(1, EPOCHS + 1):

        model.train()
        optimizer.zero_grad(set_to_none=True)

        train_loss = 0.0

        for step, (ids, attention, labels) in enumerate(
            train_loader
        ):

            ids = ids.to(DEVICE)
            attention = attention.to(DEVICE)
            labels = labels.to(DEVICE)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16
            ):

                logits = model(
                    input_ids=ids,
                    attention_mask=attention
                ).logits

                loss = criterion(
                    logits[:, mask_tensor].float(),
                    labels[:, mask_tensor].float()
                )

            require(
                torch.isfinite(loss).item(),
                "Nonfinite training loss."
            )

            group_start = (
                step // ACCUMULATION
            ) * ACCUMULATION

            group_end = min(
                group_start + ACCUMULATION,
                len(train_loader)
            )

            group_records = min(
                group_end * BATCH_SIZE,
                len(train_dataset)
            ) - group_start * BATCH_SIZE

            (
                loss * len(labels) / group_records
            ).backward()

            train_loss += loss.item() * len(labels)

            if (
                (step + 1) % ACCUMULATION == 0
                or step + 1 == len(train_loader)
            ):

                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                require(
                    torch.isfinite(norm).item(),
                    "Nonfinite gradients."
                )

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                optimizer_steps += 1

            require(
                psutil.virtual_memory().available
                >= 384 * 1024**2,
                "System RAM safety threshold reached."
            )

        # Evaluation uses a fixed epoch schedule.
        # No early stopping or best-epoch selection.

        model.eval()

        probability_parts = []
        gold_parts = []

        with torch.inference_mode():

            for ids, attention, labels in validation_loader:

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16
                ):

                    logits = model(
                        input_ids=ids.to(DEVICE),
                        attention_mask=attention.to(DEVICE)
                    ).logits

                p = torch.sigmoid(
                    logits.float()
                ).cpu().numpy()

                p[:, ~mask] = prevalence[~mask]

                probability_parts.append(p)
                gold_parts.append(labels.numpy())

        p = np.concatenate(probability_parts)
        y = np.concatenate(gold_parts).astype(int)

        require(
            p.shape == (validation.size, 49),
            "Prediction shape mismatch."
        )

        require(
            np.array_equal(
                y, validation.targets.to_numpy(dtype=int)
            ),
            "Gold alignment failure."
        )

        metrics = evaluate_metrics(y, p, mask)

        row = {
            "candidate": candidate,
            "tuning_fold": tuning_fold,
            "epoch": epoch,
            "training_records": fit.size,
            "validation_records": validation.size,
            "training_objective_loss":
                train_loss / fit.size,
            **metrics
        }

        HISTORY.append(row)

        log(
            f"{candidate} | Fold={tuning_fold} | "
            f"Epoch={epoch} | "
            f"Child F1={metrics['child_micro_f1']:.4f} | "
            f"AP={metrics['child_macro_ap']:.4f} | "
            f"Empty={metrics['empty_child_prediction_rate']:.4f}"
        )

    require(
        optimizer_steps == total_steps,
        "Optimizer step count mismatch."
    )

    require(
        np.allclose(
            p[:, ~mask],
            prevalence[~mask]
        ),
        "Constant target fallback failure."
    )

    elapsed = time.perf_counter() - job_start

    result = {
        **HISTORY[-1],
        "optimizer_steps": optimizer_steps,
        "execution_seconds": elapsed,
        "peak_allocated_vram_mib":
            torch.cuda.max_memory_allocated() / 1024**2,
        "peak_reserved_vram_mib":
            torch.cuda.max_memory_reserved() / 1024**2
    }

    RESULTS.append(result)

    # Store diagnostic final-epoch predictions separately.

    frame = validation.metadata.copy()

    frame.insert(0, "tuning_fold", tuning_fold)
    frame.insert(0, "crossfit_fold", 1)
    frame.insert(0, "outer_fold", 1)
    frame.insert(0, "candidate", candidate)

    frame = pd.concat(
        [
            frame,
            pd.DataFrame(
                p,
                columns=[f"prob__{t}" for t in TARGETS]
            )
        ],
        axis=1
    )

    PREDICTION_ROWS.append(frame)

    del model, optimizer, scheduler
    del train_loader, validation_loader
    del train_dataset, validation_dataset

    gc.collect()
    torch.cuda.empty_cache()


# ============================================================
# 5. EXECUTE NINE EXPLORATORY JOBS
# ============================================================

log("\n3. CONTROLLED NESTED PILOT EXPERIMENTS")

for tuning_fold in [1, 2, 3]:

    context = {
        "outer_fold": 1,
        "crossfit_fold": 1,
        "stage": "nested_tuning",
        "tuning_fold": tuning_fold
    }

    fit = loader.load(
        **context,
        role="tuning_fit"
    )

    validation = loader.load(
        **context,
        role="tuning_validation"
    )

    log(
        f"\nNested fold {tuning_fold} | "
        f"Train={fit.size} | Validation={validation.size}"
    )

    for candidate in CANDIDATES:

        run_job(
            candidate,
            tuning_fold,
            fit,
            validation
        )

        pd.DataFrame(HISTORY).to_csv(
            TABLES / "08C_partial_epoch_history.csv",
            index=False
        )

require(len(RESULTS) == 9, "Missing training jobs.")
require(len(HISTORY) == 45, "Missing training epochs.")

# ============================================================
# 6. MATCHED CONFIGURATION COMPARISON
# ============================================================

log("\n4. FINAL-EPOCH CONFIGURATION COMPARISON")

results = pd.DataFrame(RESULTS)

metric_columns = [
    "parent_micro_f1",
    "child_micro_f1",
    "child_macro_f1",
    "child_macro_ap",
    "child_macro_auroc",
    "child_exact_set_error_rate",
    "empty_child_prediction_rate",
    "unweighted_masked_bce"
]

summary = results.groupby(
    "candidate"
)[metric_columns].mean().reset_index()

log(summary.round(4).to_string(index=False))

log("\nPer-fold child micro-F1:")

log(
    results.pivot(
        index="tuning_fold",
        columns="candidate",
        values="child_micro_f1"
    ).round(4).to_string()
)

# No automatic loss configuration selection.

# ============================================================
# 7. SAVE RESULTS AND FIGURES
# ============================================================

save_csv(
    TABLES / "08C_imbalance_pilot_epoch_history.csv",
    HISTORY
)

save_csv(
    TABLES / "08C_training_weight_reconciliation.csv",
    WEIGHTS
)

save_csv(
    METRICS / "08C_final_epoch_pilot_results.csv",
    results
)

save_csv(
    METRICS / "08C_mean_configuration_comparison.csv",
    summary
)

prediction_df = pd.concat(
    PREDICTION_ROWS,
    ignore_index=True
)

require(
    not prediction_df.duplicated(
        ["candidate", "tuning_fold", "requirementID"]
    ).any(),
    "Duplicate diagnostic predictions."
)

save_csv(
    PREDICTIONS / "08C_nested_pilot_predictions.csv",
    prediction_df
)

for metric, title, filename in [
    (
        "child_micro_f1",
        "Child Micro-F1",
        "08C_imbalance_child_micro_f1.png"
    ),
    (
        "child_macro_ap",
        "Child Macro Average Precision",
        "08C_imbalance_child_macro_ap.png"
    ),
    (
        "empty_child_prediction_rate",
        "Empty Child Prediction Rate",
        "08C_imbalance_empty_prediction_rate.png"
    )
]:

    fig, ax = plt.subplots(figsize=(8, 5))

    pivot = results.pivot(
        index="tuning_fold",
        columns="candidate",
        values=metric
    )

    pivot.plot.bar(ax=ax, rot=0)

    ax.set_title(f"Nested Pilot: {title}")
    ax.set_ylabel(title)
    ax.set_xlabel("Nested validation fold")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.2)

    path = FIGURES / filename

    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)

    SAVED.append(path)

# ============================================================
# 8. EXPLORATORY EXPERIMENT RECORD
# ============================================================

save_json(
    WORK / "configs/08C_exploratory_experiment_record.json",
    {
        "exploratory_training_approved": True,
        "primary_protocol_amendment_approved": False,
        "candidates": CANDIDATES,
        "checkpoint_revision": checkpoint["revision"],
        "outer_fold": 1,
        "crossfit_fold": 1,
        "tuning_folds": [1, 2, 3],
        "epochs": EPOCHS,
        "learning_rate": LR,
        "precision": "bf16",
        "seed": SEED,
        "threshold": THRESHOLD,
        "best_epoch_selection": False,
        "loss_configuration_selected": False,
        "weighted_scores_assumed_calibrated": False,
        "eligible_for_primary_oof_integration": False,
        "outer_test_access": False
    }
)

# ============================================================
# 9. FINAL PRESERVATION
# ============================================================

for relative, expected in verified.items():

    require(
        sha256(ROOT / relative) == expected,
        f"Modified artifact: {relative}"
    )

for artifact in release["artifacts"]:

    require(
        sha256(FREEZE / artifact["path"])
        == artifact["sha256"],
        "Frozen artifact modified."
    )

require(
    sha256(release_path) == release_hash,
    "Frozen release manifest modified."
)

log("\nInherited artifacts preserved: PASS")
log("Frozen artifacts preserved: PASS")

# ============================================================
# 10. FINAL MANIFEST
# ============================================================

save_json(
    VALIDATED / "08C_imbalance_pilot_manifest.json",
    {
        "research_name": "DSHC",
        "phase": 4,
        "script": "08C",
        "verified_inherited_artifacts": len(verified),
        "frozen_artifacts_verified": len(release["artifacts"]),
        "training_jobs_completed": len(RESULTS),
        "epochs_completed": len(HISTORY),
        "candidate_configurations": CANDIDATES,
        "all_validation_checks_passed": True,
        "exploratory_training_completed": True,
        "original_B03_preserved": True,
        "loss_configuration_selected": False,
        "primary_protocol_amendment_approved": False,
        "full_transformer_budget_authorized": False,
        "outer_test_execution_authorized": False,
        "empirical_hypotheses_tested": False,
        "frozen_artifacts_modified": False,
        "execution_seconds": time.perf_counter() - START,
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
log("08C | FINAL IMBALANCE-AWARE PILOT SUMMARY")
log("=" * 78)

log(f"Training jobs completed : {len(RESULTS)}")
log(f"Training epochs         : {len(HISTORY)}")
log(f"Configurations compared : {len(CANDIDATES)}")
log("Original B03 preserved  : YES")
log("Loss selection          : PENDING")
log("Protocol amendment      : NOT APPROVED")
log("Full transformer budget : NOT APPROVED")
log("Outer test access       : BLOCKED")
log(f"Execution seconds       : {time.perf_counter()-START:.2f}")

(
    REPORTS / "08C_imbalance_aware_pilot_report.txt"
).write_text("\n".join(REPORT) + "\n")
