from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

import hashlib
import importlib.metadata
import json
import os
import gc

import numpy as np
import pandas as pd

# Prevent model downloads during the experiment.

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch

from transformers import AutoTokenizer, AutoModel


# ============================================================
# 06A | CONTEXTUAL ENCODER PREFLIGHT
# ============================================================

ROOT = Path.cwd()

WORK = ROOT / "experiments/research_extension"
BASE = ROOT / "experiments/baselines"
ROBUST = ROOT / "experiments/robustness"
IND = ROOT / "experiments/independent_evaluation"

T = WORK / "outputs/tables"
V = WORK / "outputs/validated"
C = WORK / "configs"

for directory in [T, V, C]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

MODEL_ID = "distilbert/distilbert-base-uncased"

EXPECTED_REVISION = (
    "12040accade4e8a0f71eabdb258fecc2e7e948be"
)

MAX_LENGTH = 256
BATCH_SIZE = 8
EMBEDDING_DIMENSIONS = 768

SEED = 42

CHECKS = []
SOURCES = {}
SAVED = []

START = perf_counter()

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("06A | CONTEXTUAL ENCODER PREFLIGHT")
print("=" * 72)


# ============================================================
# 1. Integrity utilities
# ============================================================

def sha256(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):

            h.update(chunk)

    return h.hexdigest()


def resolve(path):

    path = Path(path)

    if not path.is_absolute():
        path = ROOT / path

    return path.resolve()


def relative(path):

    return str(
        Path(path).resolve().relative_to(ROOT.resolve())
    )


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed
    })

    if not passed:
        raise RuntimeError(name)


def read_json(path):

    return json.loads(
        Path(path).read_text()
    )


def register(path):

    path = resolve(path)

    check(
        f"Source exists: {relative(path)}",
        path.is_file()
    )

    SOURCES[relative(path)] = sha256(path)

    return path


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2
        ) + "\n"
    )

    SAVED.append(path)


def save_csv(path, frame):

    frame.to_csv(
        path,
        index=False
    )

    SAVED.append(path)


def inventory_from(document):

    inventory = {}

    def walk(value):

        if isinstance(value, dict):

            if (
                isinstance(value.get("path"), str)
                and isinstance(value.get("sha256"), str)
            ):

                inventory[
                    resolve(value["path"])
                ] = value["sha256"]

            for key, item in value.items():

                if (
                    isinstance(item, str)
                    and len(item) == 64
                    and key.startswith(
                        ("experiments/", "dataset/")
                    )
                ):

                    inventory[resolve(key)] = item

                elif isinstance(item, (dict, list)):

                    walk(item)

        elif isinstance(value, list):

            for item in value:
                walk(item)

    walk(document)

    return inventory


def verify_manifest(path, expected=None):

    register(path)

    if expected is not None:

        check(
            f"Manifest checksum: {path.name}",
            sha256(path) == expected
        )

    document = read_json(path)

    inventory = inventory_from(
        document
    )

    check(
        f"Manifest inventory available: {path.name}",
        len(inventory) > 0
    )

    for artifact, digest in inventory.items():

        check(
            f"Artifact verified: {relative(artifact)}",
            artifact.is_file()
            and sha256(artifact) == digest
        )

    return document, inventory


def verified_source(path, inventories):

    path = resolve(path)

    expected = {
        inventory[path]
        for inventory in inventories
        if path in inventory
    }

    check(
        f"Registered artifact: {relative(path)}",
        len(expected) == 1
    )

    check(
        f"Registered checksum: {relative(path)}",
        path.is_file()
        and sha256(path) == next(iter(expected))
    )

    return register(path)


# ============================================================
# 2. Verify inherited research
# ============================================================

closure, closure_inventory = verify_manifest(
    IND / "outputs/validated/"
    "phase10_06_scientific_closure_manifest.json",
    "2968afebc1fc318c4548d101d42b08ccb"
    "3bdffc7a6bae5338d262a3a16699e12"
)

previous, previous_inventory = verify_manifest(
    V / "05C_coverage_aware_evaluation_manifest.json",
    "977191e3345a5916dad2ebb7ac35c2c370"
    "49a655c277174f241514370c1fef2d"
)

feasibility, feasibility_inventory = verify_manifest(
    BASE / "outputs/validated/"
    "07_transformer_feasibility_manifest.json"
)

pilot, pilot_inventory = verify_manifest(
    BASE / "outputs/validated/"
    "08D_matched_transformer_assessment_manifest.json"
)

inventories = [
    closure_inventory,
    previous_inventory,
    feasibility_inventory,
    pilot_inventory
]

for path in [
    BASE / "outputs/validated/"
    "08A_transformer_collapse_diagnostics_manifest.json",

    BASE / "outputs/validated/"
    "09_transformer_budget_assessment.json"
]:

    register(path)

check(
    "Original transformer checkpoint verified",
    feasibility["checkpoint_revision_verified"]
    is True
)

check(
    "Original checkpoint revision preserved",
    feasibility["checkpoint_revision"]
    == EXPECTED_REVISION
)

print("Inherited research integrity: PASS")


# ============================================================
# 3. Recover original transformer findings
# ============================================================

collapse_report = (
    BASE / "outputs/reports/"
    "08A_transformer_collapse_diagnostics_report.txt"
)

assessment_report = (
    BASE / "outputs/reports/"
    "08D_matched_transformer_baseline_assessment_report.txt"
)

budget_path = (
    BASE / "outputs/validated/"
    "09_transformer_budget_assessment.json"
)

for path in [
    collapse_report,
    assessment_report,
    budget_path
]:

    register(path)

budget = read_json(budget_path)

check(
    "Historical full transformer budget not approved",
    budget["full_transformer_budget_authorized"]
    is False
)

# Preserve the supplied historical evidence without
# treating the earlier pilot as independent test evidence.

historical = pd.DataFrame([
    {
        "configuration": "B02_C10",
        "child_micro_f1": 0.2240,
        "child_macro_f1": 0.0148,
        "empty_child_prediction_rate": 0.7667
    },
    {
        "configuration": "B03",
        "child_micro_f1": 0.0000,
        "child_macro_f1": 0.0000,
        "empty_child_prediction_rate": 1.0000
    },
    {
        "configuration": "B03_W1",
        "child_micro_f1": 0.0486,
        "child_macro_f1": 0.0038,
        "empty_child_prediction_rate": 0.9628
    },
    {
        "configuration": "B03_W2",
        "child_micro_f1": 0.3237,
        "child_macro_f1": 0.0189,
        "empty_child_prediction_rate": 0.0341
    }
])

historical[
    "evaluation_role"
] = "HISTORICAL_DEVELOPMENT_PILOT"

save_csv(
    T / "06A_historical_transformer_profiles.csv",
    historical
)


# ============================================================
# 4. Verify exact local pretrained checkpoint
# ============================================================

checkpoint_path = (
    BASE / "outputs/validated/"
    "07_checkpoint_manifest.json"
)

verified_source(
    checkpoint_path,
    [feasibility_inventory]
)

checkpoint = read_json(
    checkpoint_path
)

check(
    "Original model identifier",
    checkpoint["model_id"] == MODEL_ID
)

check(
    "Original model revision",
    checkpoint["revision"] == EXPECTED_REVISION
)

check(
    "Checkpoint availability registered",
    checkpoint["available"] is True
)

local_path = Path(
    checkpoint["local_path"]
)

check(
    "Local checkpoint directory available",
    local_path.is_dir()
)

checkpoint_files = []

for item in checkpoint["files"]:

    path = local_path / item["filename"]

    check(
        f"Checkpoint file available: {item['filename']}",
        path.is_file()
    )

    check(
        f"Checkpoint file size: {item['filename']}",
        path.stat().st_size == item["size_bytes"]
    )

    check(
        f"Checkpoint file checksum: {item['filename']}",
        sha256(path) == item["sha256"]
    )

    checkpoint_files.append({
        "filename": item["filename"],
        "size_bytes": item["size_bytes"],
        "sha256": item["sha256"]
    })

print("Original DistilBERT checkpoint: VERIFIED")
print("Checkpoint revision:", EXPECTED_REVISION)


# ============================================================
# 5. Recover threshold selection contract
# ============================================================

policy_path = (
    ROBUST / "configs/"
    "02A_threshold_selection_contract.json"
)

register(policy_path)

policy = read_json(policy_path)

thresholds = [
    float(value)
    for value in policy["threshold_grid"]
]

priority = [
    float(value)
    for value in policy["threshold_priority"]
]

tie_tolerance = float(
    policy["metric_tie_tolerance"]
)

check(
    "Original 17-value threshold grid",
    len(thresholds) == 17
    and len(set(thresholds)) == 17
)

check(
    "Original threshold priority preserved",
    set(thresholds) == set(priority)
    and priority[0] == 0.5
)

check(
    "Original tie tolerance preserved",
    tie_tolerance == 1e-12
)


# ============================================================
# 6. Hardware and software preflight
# ============================================================

check(
    "CUDA available",
    torch.cuda.is_available()
)

device = torch.device("cuda:0")

gpu = torch.cuda.get_device_properties(
    device
)

free_vram, total_vram = (
    torch.cuda.mem_get_info(device)
)

memory = {}

with Path("/proc/meminfo").open() as handle:

    for line in handle:

        key, value = line.split(":", 1)

        memory[key] = int(
            value.strip().split()[0]
        )

available_ram_mib = (
    memory["MemAvailable"] / 1024
)

free_vram_mib = (
    free_vram / 1024**2
)

check(
    "Minimum free GPU memory",
    free_vram_mib >= 1536
)

check(
    "Minimum available system memory",
    available_ram_mib >= 1024
)

packages = {}

for package in [
    "torch",
    "transformers",
    "tokenizers",
    "scikit-learn",
    "numpy"
]:

    packages[package] = (
        importlib.metadata.version(package)
    )

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.set_num_threads(2)

print("GPU:", gpu.name)

print(
    "Available VRAM (MiB):",
    round(free_vram_mib, 2)
)

print(
    "Available system RAM (MiB):",
    round(available_ram_mib, 2)
)


# ============================================================
# 7. Frozen encoder synthetic smoke test
# ============================================================

torch.cuda.empty_cache()

torch.cuda.reset_peak_memory_stats(device)

load_start = perf_counter()

tokenizer = AutoTokenizer.from_pretrained(
    str(local_path),
    local_files_only=True,
    trust_remote_code=False
)

encoder = AutoModel.from_pretrained(
    str(local_path),
    local_files_only=True,
    trust_remote_code=False,
    use_safetensors=True
)

encoder.requires_grad_(False)

encoder.eval()

encoder.to(device)

torch.cuda.synchronize()

load_seconds = (
    perf_counter() - load_start
)

parameter_count = sum(
    parameter.numel()
    for parameter in encoder.parameters()
)

trainable_parameters = sum(
    parameter.numel()
    for parameter in encoder.parameters()
    if parameter.requires_grad
)

check(
    "Encoder fully frozen",
    trainable_parameters == 0
)

check(
    "Encoder in evaluation mode",
    not encoder.training
)

# Entirely synthetic requirements.
# No empirical requirement text is loaded.

synthetic = [
    "The system shall authenticate authorized users.",
    "The application shall respond within two seconds.",
    "The service shall recover after an interruption.",
    "The interface shall provide accessible navigation.",
    "The software shall record changes to user settings.",
    "The application shall preserve stored information.",
    "The system shall support simultaneous requests.",
    "The service shall report unsuccessful operations."
]

check(
    "Synthetic batch matches planned batch size",
    len(synthetic) == BATCH_SIZE
)

inputs = tokenizer(
    synthetic,
    padding="max_length",
    truncation=True,
    max_length=MAX_LENGTH,
    return_tensors="pt"
)

check(
    "Fixed-length smoke test input",
    tuple(inputs["input_ids"].shape)
    == (BATCH_SIZE, MAX_LENGTH)
)

inputs = {
    name: value.to(device)
    for name, value in inputs.items()
}


def encode(batch):

    with torch.inference_mode():

        hidden = encoder(
            **batch
        ).last_hidden_state

        mask = batch[
            "attention_mask"
        ].unsqueeze(-1).to(
            dtype=hidden.dtype
        )

        pooled = (
            hidden * mask
        ).sum(dim=1)

        pooled = pooled / mask.sum(
            dim=1
        ).clamp(min=1)

        pooled = torch.nn.functional.normalize(
            pooled.float(),
            p=2,
            dim=1
        )

    return pooled.cpu().numpy()


# Warm-up and repeated deterministic inference.

first = encode(inputs)

torch.cuda.synchronize()

inference_start = perf_counter()

second = encode(inputs)

torch.cuda.synchronize()

inference_seconds = (
    perf_counter() - inference_start
)

check(
    "Contextual embedding dimensions",
    first.shape == (
        BATCH_SIZE,
        EMBEDDING_DIMENSIONS
    )
)

check(
    "Contextual embedding values finite",
    np.isfinite(first).all()
    and np.isfinite(second).all()
)

check(
    "Contextual embeddings L2 normalized",
    np.allclose(
        np.linalg.norm(first, axis=1),
        1.0,
        atol=1e-6,
        rtol=0
    )
)

difference = float(
    np.max(
        np.abs(first - second)
    )
)

check(
    "Repeated contextual inference reproduced",
    difference <= 1e-6
)

peak_allocated = (
    torch.cuda.max_memory_allocated(device)
    / 1024**2
)

peak_reserved = (
    torch.cuda.max_memory_reserved(device)
    / 1024**2
)

smoke = pd.DataFrame([{
    "model_id": MODEL_ID,
    "revision": EXPECTED_REVISION,
    "synthetic_records": len(synthetic),
    "batch_size": BATCH_SIZE,
    "sequence_length": MAX_LENGTH,
    "embedding_dimensions": EMBEDDING_DIMENSIONS,
    "precision": "float32",
    "encoder_parameters": parameter_count,
    "trainable_encoder_parameters": trainable_parameters,
    "model_loading_seconds": load_seconds,
    "batch_inference_seconds": inference_seconds,
    "peak_allocated_vram_mib": peak_allocated,
    "peak_reserved_vram_mib": peak_reserved,
    "repeat_maximum_difference": difference,
    "status": "PASS"
}])

save_csv(
    T / "06A_contextual_encoder_smoke_test.csv",
    smoke
)

del encoder, inputs, first, second

gc.collect()

torch.cuda.empty_cache()


# ============================================================
# 8. Register contextual classifier protocol
# ============================================================

protocol = {
    "research_name": "DSHC",
    "phase": 11,
    "script": "06A",
    "analysis_role": "EXPLORATORY",
    "model_id": MODEL_ID,
    "checkpoint_revision": EXPECTED_REVISION,
    "local_checkpoint_path": str(local_path),
    "checkpoint_files": checkpoint_files,
    "encoder_trainable": False,
    "encoder_mode": "eval",
    "encoder_precision": "float32",
    "maximum_sequence_length": MAX_LENGTH,
    "batch_size": BATCH_SIZE,
    "embedding_dimensions": EMBEDDING_DIMENSIONS,
    "pooling": "attention_masked_mean",
    "special_tokens_included_in_pooling": True,
    "normalization": "L2",
    "learned_embedding_normalization": False,
    "classifier": "one_binary_logistic_model_per_target",
    "regularization_C": 10.0,
    "solver": "lbfgs",
    "max_iter": 2000,
    "classifier_random_state": 42,
    "constant_target_restoration": True,
    "target_dimensions": 49,
    "parent_dimensions": 9,
    "child_dimensions": 40,
    "weighting": {
        "UNWEIGHTED": None,
        "BALANCED": "balanced"
    },
    "configurations": {
        "X06_U05": {
            "weighting": "UNWEIGHTED",
            "threshold": 0.5
        },
        "X06_B05": {
            "weighting": "BALANCED",
            "threshold": 0.5
        },
        "X06_UT": {
            "weighting": "UNWEIGHTED",
            "threshold": "DEVELOPMENT_TUNED"
        },
        "X06_BT": {
            "weighting": "BALANCED",
            "threshold": "DEVELOPMENT_TUNED"
        }
    },
    "threshold_grid": thresholds,
    "threshold_priority": priority,
    "threshold_tie_tolerance": tie_tolerance,
    "selection_metric": "mean_child_micro_f1",
    "selection_aggregation": "mean_across_three_tuning_folds",
    "outer_folds": 3,
    "development_only_tuning": True,
    "planned_tuning_classifier_fits": 18,
    "planned_final_classifier_fits": 6,
    "development_embeddings_extracted_first": True,
    "heldout_embeddings_after_tuning_lock": True,
    "gold_operational_inputs": False,
    "pretrained_model_downloads_allowed": False,
    "end_to_end_fine_tuning_authorized": False,
    "primary_classifier_changed": False,
    "original_hypotheses_revised": False
}

save_json(
    C / "06A_contextual_encoder_contract.json",
    protocol
)

save_json(
    V / "06A_contextual_hardware_profile.json",
    {
        "gpu": gpu.name,
        "gpu_total_memory_mib": (
            total_vram / 1024**2
        ),
        "gpu_initial_free_memory_mib": free_vram_mib,
        "system_available_memory_mib": (
            available_ram_mib
        ),
        "package_versions": packages,
        "smoke_test_peak_allocated_mib": peak_allocated,
        "smoke_test_peak_reserved_mib": peak_reserved,
        "full_epoch_feasibility_established": False
    }
)


# ============================================================
# 9. Verify preservation and save manifest
# ============================================================

for item in checkpoint_files:

    path = local_path / item["filename"]

    check(
        f"Checkpoint preserved: {item['filename']}",
        sha256(path) == item["sha256"]
    )

for path, digest in SOURCES.items():

    check(
        f"Inherited source preserved: {path}",
        sha256(ROOT / path) == digest
    )

for path, digest in closure_inventory.items():

    check(
        f"Original scientific closure preserved: {relative(path)}",
        sha256(path) == digest
    )

save_csv(
    V / "06A_contextual_encoder_validation_checks.csv",
    pd.DataFrame(CHECKS)
)

manifest = {
    "research_name": "DSHC",
    "phase": 11,
    "script": "06A",
    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),
    "analysis_role": "EXPLORATORY",
    "model_id": MODEL_ID,
    "checkpoint_revision": EXPECTED_REVISION,
    "checkpoint_files_verified": len(checkpoint_files),
    "encoder_parameters": parameter_count,
    "trainable_encoder_parameters": trainable_parameters,
    "synthetic_records": len(synthetic),
    "embedding_dimensions": EMBEDDING_DIMENSIONS,
    "synthetic_inference_validated": True,
    "empirical_embeddings_extracted": False,
    "research_classifier_training": False,
    "model_downloads_performed": False,
    "heldout_content_loaded": False,
    "gold_outcomes_loaded": False,
    "end_to_end_fine_tuning_authorized": False,
    "original_phase10_preserved": True,
    "frozen_artifacts_modified": False,
    "validation_checks": len(CHECKS),
    "failed_validation_checks": sum(
        not item["passed"]
        for item in CHECKS
    ),
    "execution_seconds": perf_counter() - START,
    "source_artifacts": SOURCES,
    "exported_artifacts": [
        {
            "path": relative(path),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]
}

manifest_path = (
    V / "06A_contextual_encoder_preflight_manifest.json"
)

manifest_path.write_text(
    json.dumps(
        manifest,
        indent=2
    ) + "\n"
)


# ============================================================
# 10. Terminal summary
# ============================================================

print("\n" + "=" * 72)
print("06A | FINAL CONTEXTUAL ENCODER PREFLIGHT SUMMARY")
print("=" * 72)

print("Checkpoint verified            : YES")
print("Checkpoint revision            :", EXPECTED_REVISION)
print("Encoder parameters             :", parameter_count)
print("Trainable encoder parameters   :", trainable_parameters)
print("Synthetic requirements         :", len(synthetic))
print("Embedding dimensions           :", EMBEDDING_DIMENSIONS)

print(
    "Peak allocated GPU memory      :",
    f"{peak_allocated:.2f} MiB"
)

print(
    "Peak reserved GPU memory       :",
    f"{peak_reserved:.2f} MiB"
)

print(
    "Synthetic batch inference      :",
    f"{inference_seconds:.4f} seconds"
)

print(
    "Maximum repeated difference    :",
    f"{difference:.3e}"
)

print(
    "Validation checks              :",
    len(CHECKS)
)

print(
    "Failed validation checks       :",
    manifest["failed_validation_checks"]
)

print("\nRESEARCH STATUS")
print("Previous transformer pilots    : RECONCILED")
print("Frozen encoder protocol        : REGISTERED")
print("Synthetic contextual inference : PASS")
print("Empirical embedding extraction  : PENDING")
print("New classifier training        : NO")
print("End-to-end fine-tuning          : NOT AUTHORIZED")
print("Model downloads                : NO")
print("Research role                  : EXPLORATORY")
print("Frozen artifacts modified      : NO")

print("\nManifest checksum:")
print(sha256(manifest_path))

print("\n" + "=" * 72)
print("06A | CONTEXTUAL ENCODER PREFLIGHT COMPLETED")
print("=" * 72)
