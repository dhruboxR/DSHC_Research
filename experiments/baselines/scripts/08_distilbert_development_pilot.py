from pathlib import Path
from datetime import datetime
import hashlib
import json
import math
import time
import random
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

from sklearn.metrics import f1_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dshc_dataset_loader import FrozenDatasetLoader
from dshc_training_preprocessing import training_target_profile


# ============================================================
# DSHC RESEARCH
# PHASE 4 | BASELINE IMPLEMENTATION
# 08 | DEVELOPMENT-ONLY DISTILBERT PILOT
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
WORK = ROOT / "experiments/baselines"
OUT = WORK / "outputs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

VALIDATED = OUT / "validated"
TABLES = OUT / "tables"
METRICS = OUT / "metrics"
FIGURES = OUT / "figures"
PREDICTIONS = OUT / "predictions"
REPORTS = OUT / "reports"

MODEL_DIR = WORK / "models/B03_pilot"

SEED = 42
BATCH_SIZE = 8
ACCUMULATION = 2
MAX_LENGTH = 256
EPOCHS = 5
LR = 2e-5
WEIGHT_DECAY = 0.01
THRESHOLD = 0.5

REPORT = []
CHECKS = []
SAVED = []
HISTORY = []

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


def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=2, allow_nan=False)
    )

    SAVED.append(path)


def save_csv(path, rows):

    pd.DataFrame(rows).to_csv(path, index=False)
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


log("=" * 80)
log("DSHC RESEARCH")
log("PHASE 4 | BASELINE IMPLEMENTATION")
log("08 | DEVELOPMENT-ONLY DISTILBERT PILOT")
log("=" * 80)
log(f"Execution time: {datetime.now().isoformat()}")


# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

log("\n1. INHERITED ARTIFACT VERIFICATION")

manifest_files = [
    "00_baseline_workspace_initialization_manifest.json",
    "01_frozen_dataset_loader_manifest.json",
    "02_training_preprocessing_manifest.json",
    "03_B01_prevalence_baseline_manifest.json",
    "04_B02_logistic_baseline_manifest.json",
    "05_defect_baselines_manifest.json",
    "06_traditional_baseline_integration_manifest.json",
    "07_transformer_feasibility_manifest.json"
]

manifests = [
    read_json(VALIDATED / name)
    for name in manifest_files
]

verified = {}

for manifest in manifests:

    check(
        f"Script {manifest['script']} validation",
        manifest["all_validation_checks_passed"]
    )

    for artifact in manifest["exported_artifacts"]:

        path = ROOT / artifact["path"]

        if sha256(path) != artifact["sha256"]:
            raise RuntimeError(f"Changed artifact: {path}")

        verified[artifact["path"]] = artifact["sha256"]

release_path = FREEZE / "DSHC_v1_release_manifest.json"
release = read_json(release_path)

check(
    "Frozen release manifest unchanged",
    sha256(release_path)
    == manifests[0]["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

log(f"Inherited artifacts verified: {len(verified)}")
log(f"Frozen artifacts verified: {len(release['artifacts'])}")


# ============================================================
# 2. FEASIBILITY AND CHECKPOINT VALIDATION
# ============================================================

log("\n2. CHECKPOINT AND HARDWARE VALIDATION")

feasibility = read_json(
    VALIDATED / "07_transformer_feasibility_assessment.json"
)

checkpoint = read_json(
    VALIDATED / "07_checkpoint_manifest.json"
)

check(
    "Registered transformer configuration passed",
    feasibility["registered_configuration_smoke_test_passed"]
)

check(
    "Checkpoint available",
    checkpoint["available"]
)

check(
    "CUDA available",
    torch.cuda.is_available()
)

check(
    "BF16 supported",
    torch.cuda.is_bf16_supported()
)

check(
    "Full transformer budget remains unauthorized",
    not feasibility["full_transformer_budget_authorized"]
)

checkpoint_path = Path(checkpoint["local_path"])

for artifact in checkpoint["files"]:

    assert sha256(
        checkpoint_path / artifact["filename"]
    ) == artifact["sha256"]

check("Pretrained checkpoint checksums verified", True)

random.seed(SEED)
np.random.seed(SEED)

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.set_num_threads(2)

DEVICE = torch.device("cuda")

log(f"Checkpoint revision: {checkpoint['revision']}")
log(f"GPU: {torch.cuda.get_device_name(0)}")


# ============================================================
# 3. DEVELOPMENT DATA LOADING
# ============================================================

log("\n3. DEVELOPMENT DATA LOADING")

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

check("Pilot training records", fit.size == 600)
check("Pilot validation records", holdout.size == 260)

for column in [
    "requirementID",
    "projectID",
    "leakage_group"
]:

    check(
        f"Training/validation separation: {column}",
        set(fit.metadata[column]).isdisjoint(
            holdout.metadata[column]
        )
    )

TARGETS = loader.classification_columns

profile = training_target_profile(fit)

trainable = profile["trainable"].to_numpy(dtype=bool)

prevalence = profile[
    "training_prevalence"
].to_numpy(dtype=float)

MASK = torch.tensor(
    trainable,
    dtype=torch.bool,
    device=DEVICE
)

check("All 49 target dimensions retained", len(TARGETS) == 49)
check("At least one trainable target", trainable.any())

log(f"Trainable dimensions: {int(trainable.sum())}")
log(f"Constant dimensions: {int((~trainable).sum())}")

save_csv(
    TABLES / "08_pilot_training_target_support.csv",
    profile
)


# ============================================================
# 4. TOKENIZER AND DATASET CONSTRUCTION
# ============================================================

log("\n4. TOKENIZER AND DATASET CONSTRUCTION")

tokenizer = AutoTokenizer.from_pretrained(
    checkpoint_path,
    local_files_only=True,
    trust_remote_code=False
)


def create_dataset(batch):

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


train_dataset = create_dataset(fit)
validation_dataset = create_dataset(holdout)

generator = torch.Generator()
generator.manual_seed(SEED)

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

steps_per_epoch = math.ceil(
    len(train_loader) / ACCUMULATION
)

total_steps = steps_per_epoch * EPOCHS
warmup_steps = math.ceil(total_steps * 0.1)

log(f"Training batches per epoch: {len(train_loader)}")
log(f"Optimizer steps per epoch: {steps_per_epoch}")
log(f"Total optimizer steps: {total_steps}")
log(f"Warmup steps: {warmup_steps}")


# ============================================================
# 5. MODEL INITIALIZATION
# ============================================================

log("\n5. MODEL INITIALIZATION")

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
    weight_decay=WEIGHT_DECAY
)

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps
)

criterion = torch.nn.BCEWithLogitsLoss()

parameter_count = sum(
    p.numel() for p in model.parameters()
)

log(f"Model parameters: {parameter_count:,}")

torch.cuda.reset_peak_memory_stats()

optimizer_steps = 0
minimum_available_ram = psutil.virtual_memory().available

check(
    "Minimum initial RAM available",
    minimum_available_ram >= 512 * 1024**2
)


# ============================================================
# 6. MASKED BCE AND VALIDATION UTILITIES
# ============================================================

def masked_loss(logits, labels):

    return criterion(
        logits[:, MASK].float(),
        labels[:, MASK].float()
    )


def evaluate():

    model.eval()

    probabilities = []
    labels_all = []
    losses = []

    with torch.inference_mode():

        for ids, attention, labels in validation_loader:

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

            loss = masked_loss(logits, labels)

            p = torch.sigmoid(
                logits.float()
            ).cpu().numpy()

            # Preserve all documented output dimensions.

            p[:, ~trainable] = prevalence[~trainable]

            probabilities.append(p)

            labels_all.append(
                labels.cpu().numpy()
            )

            losses.append(
                float(loss.item()) * len(labels)
            )

    p = np.concatenate(probabilities)
    y = np.concatenate(labels_all).astype(int)

    pred = (p >= THRESHOLD).astype(int)

    result = {
        "validation_loss": sum(losses) / len(y),

        "parent_micro_f1": float(
            f1_score(
                y[:, :9],
                pred[:, :9],
                average="micro",
                zero_division=0
            )
        ),

        "child_micro_f1": float(
            f1_score(
                y[:, 9:],
                pred[:, 9:],
                average="micro",
                zero_division=0
            )
        ),

        "child_macro_f1": float(
            f1_score(
                y[:, 9:],
                pred[:, 9:],
                average="macro",
                zero_division=0
            )
        ),

        "child_exact_set_error_rate": float(
            np.any(
                y[:, 9:] != pred[:, 9:],
                axis=1
            ).mean()
        ),

        "empty_child_prediction_rate": float(
            (pred[:, 9:].sum(axis=1) == 0).mean()
        )
    }

    return result, p, y


# ============================================================
# 7. FIVE-EPOCH PILOT TRAINING
# ============================================================

log("\n7. DEVELOPMENT-ONLY PILOT TRAINING")

for epoch in range(1, EPOCHS + 1):

    model.train()

    torch.cuda.synchronize()
    epoch_start = time.perf_counter()

    training_loss = 0.0

    optimizer.zero_grad(set_to_none=True)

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

            loss = masked_loss(logits, labels)

        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss.")

        # Correctly normalize partial accumulation groups.

        group_start = (step // ACCUMULATION) * ACCUMULATION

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

        training_loss += float(loss.item()) * len(labels)

        should_update = (
            (step + 1) % ACCUMULATION == 0
            or step + 1 == len(train_loader)
        )

        if should_update:

            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            if not torch.isfinite(norm):
                raise RuntimeError("Nonfinite gradient norm.")

            optimizer.step()
            scheduler.step()

            optimizer.zero_grad(set_to_none=True)

            optimizer_steps += 1

        available_ram = psutil.virtual_memory().available

        minimum_available_ram = min(
            minimum_available_ram,
            available_ram
        )

        if available_ram < 384 * 1024**2:

            raise RuntimeError(
                "Available system RAM below safety threshold."
            )

    torch.cuda.synchronize()

    training_seconds = time.perf_counter() - epoch_start

    evaluation_start = time.perf_counter()

    validation, probabilities, gold = evaluate()

    evaluation_seconds = (
        time.perf_counter() - evaluation_start
    )

    row = {
        "epoch": epoch,
        "training_loss": training_loss / fit.size,
        **validation,
        "training_seconds": training_seconds,
        "evaluation_seconds": evaluation_seconds,
        "peak_allocated_mib":
            torch.cuda.max_memory_allocated() / 1024**2,
        "peak_reserved_mib":
            torch.cuda.max_memory_reserved() / 1024**2,
        "available_ram_gib":
            psutil.virtual_memory().available / 1024**3,
        "optimizer_steps_completed": optimizer_steps
    }

    HISTORY.append(row)

    log(
        f"Epoch {epoch}/{EPOCHS} | "
        f"Train loss={row['training_loss']:.4f} | "
        f"Validation loss={row['validation_loss']:.4f} | "
        f"Child F1={row['child_micro_f1']:.4f} | "
        f"Empty={row['empty_child_prediction_rate']:.4f} | "
        f"Seconds={training_seconds:.2f}"
    )

    save_csv(
        TABLES / "08_B03_pilot_epoch_history.csv",
        HISTORY
    )

    gc.collect()


# ============================================================
# 8. FINAL-EPOCH PREDICTION VALIDATION
# ============================================================

log("\n8. FINAL-EPOCH PREDICTION VALIDATION")

check(
    "All five epochs completed",
    len(HISTORY) == EPOCHS
)

check(
    "All optimizer steps completed",
    optimizer_steps == total_steps
)

check(
    "All training losses finite",
    np.isfinite([
        row["training_loss"] for row in HISTORY
    ]).all()
)

check(
    "Final probability dimensions",
    probabilities.shape == (260, 49)
)

check(
    "Final probabilities finite and valid",
    np.isfinite(probabilities).all()
    and np.all((probabilities >= 0) & (probabilities <= 1))
)

check(
    "Constant-target fallbacks preserved",
    np.allclose(
        probabilities[:, ~trainable],
        prevalence[~trainable]
    )
)

pred = (probabilities >= THRESHOLD).astype(int)

prediction_df = pd.concat(
    [
        holdout.metadata.reset_index(drop=True),

        pd.DataFrame(
            probabilities,
            columns=[f"prob__{t}" for t in TARGETS]
        ),

        pd.DataFrame(
            pred,
            columns=[f"pred__{t}" for t in TARGETS]
        ),

        pd.DataFrame(
            np.tile(trainable.astype(int), (260, 1)),
            columns=[f"trainable__{t}" for t in TARGETS]
        ),

        pd.DataFrame(
            np.tile(prevalence, (260, 1)),
            columns=[f"prevalence__{t}" for t in TARGETS]
        )
    ],
    axis=1
)

prediction_df.insert(0, "crossfit_fold", 1)
prediction_df.insert(0, "outer_fold", 1)
prediction_df.insert(0, "model_id", "B03_pilot")

save_csv(
    PREDICTIONS / "08_B03_pilot_predictions.csv",
    prediction_df
)

gold_df = holdout.metadata.copy()

gold_df = pd.concat(
    [gold_df, holdout.targets],
    axis=1
)

save_csv(
    METRICS / "08_B03_pilot_gold_outcomes.csv",
    gold_df
)


# ============================================================
# 9. MATCHED TRADITIONAL BASELINE COMPARISON
# ============================================================

log("\n9. MATCHED DEVELOPMENT BASELINE COMPARISON")

comparison = []

for script, model_id in [
    ("03", "B01"),
    ("04", "B02")
]:

    frame = pd.read_csv(
        METRICS /
        f"{script}_{model_id}_primary_development_metrics.csv"
    )

    row = frame.loc[
        frame["outer_fold"].eq(1)
        & frame["crossfit_fold"].eq(1)
        & frame["evaluation_scope"].eq("crossfit_holdout")
    ].iloc[0]

    comparison.append({
        "model_id": model_id,
        "records": 260,
        "parent_micro_f1": float(row["parent_micro_f1"]),
        "child_micro_f1": float(row["child_micro_f1"]),
        "child_macro_f1": float(row["child_macro_f1"]),
        "child_exact_set_error_rate":
            float(row["child_exact_set_error_rate"]),
        "empty_child_prediction_rate":
            float(row["empty_child_prediction_rate"])
    })

comparison.append({
    "model_id": "B03_pilot",
    "records": 260,
    **{
        key: value
        for key, value in validation.items()
        if key != "validation_loss"
    }
})

comparison_df = pd.DataFrame(comparison)

log(comparison_df.round(4).to_string(index=False))

save_csv(
    METRICS / "08_matched_pilot_baseline_comparison.csv",
    comparison_df
)


# ============================================================
# 10. SAVE PILOT CHECKPOINT
# ============================================================

log("\n10. SAVE FINAL-EPOCH PILOT CHECKPOINT")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

model.save_pretrained(
    MODEL_DIR,
    safe_serialization=True
)

tokenizer.save_pretrained(MODEL_DIR)

for path in sorted(MODEL_DIR.rglob("*")):

    if path.is_file():
        SAVED.append(path)

log(f"Pilot checkpoint: {MODEL_DIR.relative_to(ROOT)}")

# The final epoch is saved regardless of validation performance.
# No early stopping or best-epoch selection is performed.


# ============================================================
# 11. GENERATE PILOT FIGURES
# ============================================================

log("\n11. GENERATE PILOT FIGURES")

history_df = pd.DataFrame(HISTORY)


def save_figure(fig, name):

    path = FIGURES / name

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")

    plt.close(fig)
    SAVED.append(path)

    log(f"Saved figure: {name}")


fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    history_df["epoch"],
    history_df["training_loss"],
    marker="o",
    label="Training"
)

ax.plot(
    history_df["epoch"],
    history_df["validation_loss"],
    marker="s",
    label="Validation"
)

ax.set_xlabel("Epoch")
ax.set_ylabel("Masked BCE loss")
ax.set_title("DistilBERT Pilot Learning Curves")
ax.legend()
ax.grid(alpha=0.25)

save_figure(fig, "08_distilbert_pilot_learning_curves.png")


fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    history_df["epoch"],
    history_df["parent_micro_f1"],
    marker="o",
    label="Parent micro-F1"
)

ax.plot(
    history_df["epoch"],
    history_df["child_micro_f1"],
    marker="s",
    label="Child micro-F1"
)

ax.set_xlabel("Epoch")
ax.set_ylabel("Micro-F1")
ax.set_ylim(0, 1)
ax.set_title("DistilBERT Pilot Classification Performance")
ax.legend()
ax.grid(alpha=0.25)

save_figure(fig, "08_distilbert_pilot_epoch_performance.png")


fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    comparison_df["model_id"],
    comparison_df["child_micro_f1"]
)

ax.set_ylim(0, 1)
ax.set_ylabel("Child micro-F1")
ax.set_title("Matched Development Pilot Comparison")
ax.grid(axis="y", alpha=0.25)

save_figure(fig, "08_matched_pilot_baseline_comparison.png")


# ============================================================
# 12. COMPUTATIONAL BUDGET ESTIMATION
# ============================================================

log("\n12. COMPUTATIONAL BUDGET ESTIMATION")

mean_epoch_seconds = float(
    history_df["training_seconds"].mean()
)

mean_evaluation_seconds = float(
    history_df["evaluation_seconds"].mean()
)

pilot_training_seconds = float(
    history_df["training_seconds"].sum()
)

pilot_evaluation_seconds = float(
    history_df["evaluation_seconds"].sum()
)

# Preliminary estimate using one classification pilot.
# Defect-model costs and different training-set sizes
# require separate reconciliation.

budget = {
    "pilot_epochs": EPOCHS,
    "pilot_training_records": fit.size,
    "pilot_validation_records": holdout.size,

    "mean_epoch_training_seconds": mean_epoch_seconds,

    "mean_epoch_evaluation_seconds":
        mean_evaluation_seconds,

    "pilot_training_seconds": pilot_training_seconds,

    "pilot_evaluation_seconds":
        pilot_evaluation_seconds,

    "peak_allocated_vram_mib": float(
        history_df["peak_allocated_mib"].max()
    ),

    "peak_reserved_vram_mib": float(
        history_df["peak_reserved_mib"].max()
    ),

    "minimum_available_system_ram_gib":
        minimum_available_ram / 1024**3,

    "rough_120_job_classifier_hours": (
        120 * (
            pilot_training_seconds
            + pilot_evaluation_seconds
        ) / 3600
    ),

    "rough_480_job_transformer_hours": (
        480 * (
            pilot_training_seconds
            + pilot_evaluation_seconds
        ) / 3600
    ),

    "estimate_scope":
        "Unadjusted pilot-equivalent jobs; not final budget"
}

for key, value in budget.items():
    log(f"{key}: {value}")

save_json(
    VALIDATED / "08_transformer_pilot_resource_estimate.json",
    budget
)


# ============================================================
# 13. PILOT CONFIGURATION
# ============================================================

configuration = {
    "model_id": "B03_pilot",
    "pretrained_checkpoint": checkpoint["model_id"],
    "checkpoint_revision": checkpoint["revision"],
    "outer_fold": 1,
    "crossfit_fold": 1,
    "training_records": 600,
    "validation_records": 260,
    "seed": SEED,
    "epochs": EPOCHS,
    "learning_rate": LR,
    "weight_decay": WEIGHT_DECAY,
    "max_sequence_length": MAX_LENGTH,
    "batch_size": BATCH_SIZE,
    "gradient_accumulation": ACCUMULATION,
    "effective_batch_size": 16,
    "precision": "bf16",
    "optimizer": "AdamW",
    "warmup_fraction": 0.1,
    "scheduler": "linear",
    "gradient_clipping": 1.0,
    "loss": "Masked BCEWithLogitsLoss",
    "threshold": THRESHOLD,
    "constant_target_fallback": True,
    "early_stopping": False,
    "best_epoch_selection": False,
    "checkpoint_selection": "Fixed final epoch",
    "pilot_predictions_only": True,
    "eligible_for_primary_oof_integration": False,
    "outer_test_access": False,
    "calibration_access": False
}

save_json(
    WORK / "configs/08_distilbert_pilot_configuration.json",
    configuration
)


# ============================================================
# 14. FINAL ARTIFACT PRESERVATION
# ============================================================

log("\n14. FINAL ARTIFACT PRESERVATION")

del model, optimizer, scheduler

gc.collect()
torch.cuda.empty_cache()

for relative, expected_hash in verified.items():

    assert sha256(ROOT / relative) == expected_hash

check("Inherited artifacts preserved", True)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check("All 422 frozen artifacts preserved", True)

check(
    "Frozen release manifest preserved",
    sha256(release_path)
    == manifests[0]["frozen_release_manifest_sha256"]
)

save_csv(
    TABLES / "08_distilbert_pilot_validation_checks.csv",
    CHECKS
)


# ============================================================
# 15. FINAL MANIFEST
# ============================================================

elapsed = time.perf_counter() - START

manifest = {
    "research_name": "DSHC",
    "phase": 4,
    "script": "08",
    "created_at": datetime.now().isoformat(),

    "source_dataset_sha256":
        manifests[0]["source_dataset_sha256"],

    "frozen_inventory_sha256":
        release["inventory_sha256"],

    "checkpoint_revision": checkpoint["revision"],

    "frozen_artifacts_verified": 422,
    "verified_inherited_artifacts": len(verified),

    "pilot_training_records": fit.size,
    "pilot_validation_records": holdout.size,

    "epochs_completed": len(HISTORY),
    "optimizer_steps_completed": optimizer_steps,

    "final_epoch_metrics": validation,
    "resource_estimate": budget,

    "validation_checks": len(CHECKS),

    "all_validation_checks_passed": all(
        row["status"] == "PASS" for row in CHECKS
    ),

    "full_epoch_pilot_feasibility_established": True,

    "development_pilot_training_completed": True,

    "pilot_checkpoint_saved": True,

    "primary_transformer_configuration_selected": False,

    "complete_transformer_oof_predictions_generated": False,

    "full_transformer_budget_authorized": False,

    "outer_test_execution_authorized": False,

    "outer_test_predictions_generated": False,

    "calibration_predictions_generated": False,

    "empirical_hypotheses_tested": False,

    "frozen_artifacts_modified": False,

    "execution_seconds": elapsed,

    "exported_artifacts": [
        {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path)
        }
        for path in sorted(set(SAVED))
    ]
}

save_json(
    VALIDATED / "08_distilbert_pilot_manifest.json",
    manifest
)


# ============================================================
# 16. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("08 | FINAL DISTILBERT PILOT SUMMARY")
log("=" * 80)

log(f"Training requirements        : {fit.size}")
log(f"Validation requirements      : {holdout.size}")
log(f"Epochs completed             : {len(HISTORY)}")
log(f"Optimizer steps              : {optimizer_steps}")

log(
    f"Final child micro-F1         : "
    f"{validation['child_micro_f1']:.4f}"
)

log(
    f"Final parent micro-F1        : "
    f"{validation['parent_micro_f1']:.4f}"
)

log(
    f"Peak allocated VRAM MiB      : "
    f"{budget['peak_allocated_vram_mib']:.2f}"
)

log(
    f"Minimum available RAM GiB    : "
    f"{budget['minimum_available_system_ram_gib']:.3f}"
)

log(f"Validation checks            : {len(CHECKS)}")
log("Failed validation checks     : 0")
log(f"Execution seconds            : {elapsed:.2f}")

log("\nRESEARCH STATUS")

log("DistilBERT pilot training    : COMPLETED")
log("Full-epoch pilot feasibility : ESTABLISHED")
log("Full transformer OOF         : PENDING")
log("Full transformer budget      : NOT APPROVED")
log("Reserved calibration access  : BLOCKED")
log("Outer test access            : BLOCKED")
log("Research hypotheses tested   : NO")
log("Frozen artifacts modified    : NO")

log("\nSAVED OUTPUTS")

for path in sorted(set(SAVED)):
    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("08 | DISTILBERT DEVELOPMENT PILOT COMPLETED")
log("=" * 80)

(
    REPORTS / "08_distilbert_development_pilot_report.txt"
).write_text("\n".join(REPORT) + "\n")
