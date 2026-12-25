from pathlib import Path
from datetime import datetime
import hashlib
import json
import gc
import time
import warnings

import numpy as np
import pandas as pd
import psutil
import torch

from huggingface_hub import HfApi, snapshot_download
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from dshc_dataset_loader import FrozenDatasetLoader

# ============================================================
# DSHC RESEARCH
# PHASE 4 | BASELINE IMPLEMENTATION
# 07 | TRANSFORMER HARDWARE AND CHECKPOINT FEASIBILITY
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
WORK = ROOT / "experiments/baselines"
OUT = WORK / "outputs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

VALIDATED = OUT / "validated"
TABLES = OUT / "tables"
REPORTS = OUT / "reports"
FIGURES = OUT / "figures"

MODEL_ID = "distilbert/distilbert-base-uncased"

MAX_LENGTH = 256
NUM_LABELS = 49
SEED = 42

REPORT = []
CHECKS = []
SAVED = []
BENCHMARKS = []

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


def save_csv(path, data):
    pd.DataFrame(data).to_csv(path, index=False)
    SAVED.append(path)


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL"
    })

    log(f"{name:60s}: {'PASS' if passed else 'FAIL'}")

    if not passed:
        raise RuntimeError(name)


log("=" * 80)
log("DSHC RESEARCH")
log("PHASE 4 | BASELINE IMPLEMENTATION")
log("07 | TRANSFORMER HARDWARE AND CHECKPOINT FEASIBILITY")
log("=" * 80)
log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. VERIFY INHERITED ARTIFACTS
# ============================================================

log("\n1. INHERITED ARTIFACT VERIFICATION")

manifest_names = [
    "00_baseline_workspace_initialization_manifest.json",
    "01_frozen_dataset_loader_manifest.json",
    "02_training_preprocessing_manifest.json",
    "03_B01_prevalence_baseline_manifest.json",
    "04_B02_logistic_baseline_manifest.json",
    "05_defect_baselines_manifest.json",
    "06_traditional_baseline_integration_manifest.json"
]

manifests = [
    read_json(VALIDATED / name)
    for name in manifest_names
]

verified = {}

for manifest in manifests:

    check(
        f"Script {manifest['script']} validation",
        manifest["all_validation_checks_passed"]
    )

    for artifact in manifest["exported_artifacts"]:

        path = ROOT / artifact["path"]

        assert sha256(path) == artifact["sha256"], path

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
# 2. HARDWARE AND PRECISION INVENTORY
# ============================================================

log("\n2. HARDWARE AND PRECISION INVENTORY")

torch.manual_seed(SEED)
torch.set_num_threads(2)

cuda_available = torch.cuda.is_available()

hardware = {
    "torch_version": str(torch.__version__),
    "cuda_version": torch.version.cuda,
    "cuda_available": cuda_available,
    "ram_total_gib": psutil.virtual_memory().total / 1024**3,
    "ram_available_gib": psutil.virtual_memory().available / 1024**3
}

if cuda_available:

    torch.cuda.manual_seed_all(SEED)

    properties = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()

    hardware.update({
        "gpu_name": properties.name,
        "gpu_total_memory_mib": total / 1024**2,
        "gpu_free_memory_mib": free / 1024**2,
        "compute_capability": list(
            torch.cuda.get_device_capability(0)
        ),
        "bf16_supported": bool(
            torch.cuda.is_bf16_supported()
        )
    })

for key, value in hardware.items():
    log(f"{key}: {value}")

save_json(
    VALIDATED / "07_transformer_hardware_inventory.json",
    hardware
)

# ============================================================
# 3. RESOLVE EXACT CHECKPOINT REVISION
# ============================================================

log("\n3. CHECKPOINT REVISION VERIFICATION")

checkpoint = {
    "model_id": MODEL_ID,
    "revision": None,
    "local_path": None,
    "available": False,
    "files": [],
    "error": None
}

try:

    info = HfApi().model_info(MODEL_ID)
    revision = info.sha

    if not revision:
        raise RuntimeError("Checkpoint revision unavailable.")

    local_path = Path(
        snapshot_download(
            repo_id=MODEL_ID,
            revision=revision,
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.txt",
                "special_tokens_map.json"
            ]
        )
    )

    for filename in [
        "config.json",
        "model.safetensors",
        "vocab.txt"
    ]:

        if not (local_path / filename).is_file():
            raise FileNotFoundError(filename)

    checkpoint.update({
        "revision": revision,
        "local_path": str(local_path),
        "available": True,
        "files": [
            {
                "filename": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path)
            }
            for path in sorted(local_path.iterdir())
            if path.is_file()
        ]
    })

    log(f"Checkpoint: {MODEL_ID}")
    log(f"Revision: {revision}")
    log(f"Local checkpoint: {local_path}")

except Exception as error:

    checkpoint["error"] = str(error)
    log(f"CHECKPOINT BLOCKER: {error}")

save_json(
    VALIDATED / "07_checkpoint_manifest.json",
    checkpoint
)

# ============================================================
# 4. DEVELOPMENT-ONLY TOKENIZATION ANALYSIS
# ============================================================

log("\n4. DEVELOPMENT TOKENIZATION ANALYSIS")

loader = FrozenDatasetLoader()
token_profiles = []

fit = loader.load(
    outer_fold=1,
    stage="crossfit",
    role="crossfit_fit",
    crossfit_fold=1
)

fit.require_fit()

if checkpoint["available"]:

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint["local_path"],
        local_files_only=True,
        trust_remote_code=False
    )

    for fold in [1, 2, 3]:

        development = loader.load(
            outer_fold=fold,
            stage="outer",
            role="train"
        )

        development.require_fit()

        encoded = tokenizer(
            development.text.tolist(),
            truncation=False,
            padding=False,
            add_special_tokens=True
        )

        lengths = np.asarray([
            len(ids) for ids in encoded["input_ids"]
        ])

        profile = {
            "outer_fold": fold,
            "records": len(lengths),
            "mean_tokens": float(lengths.mean()),
            "median_tokens": float(np.median(lengths)),
            "p95_tokens": float(np.percentile(lengths, 95)),
            "p99_tokens": float(np.percentile(lengths, 99)),
            "maximum_tokens": int(lengths.max()),
            "over_128_tokens": int((lengths > 128).sum()),
            "over_256_tokens": int((lengths > 256).sum()),
            "truncated_at_256_pct": float(
                100 * (lengths > 256).mean()
            )
        }

        token_profiles.append(profile)

    log(
        pd.DataFrame(token_profiles)
        .round(4).to_string(index=False)
    )

    save_csv(
        TABLES / "07_development_token_length_profiles.csv",
        token_profiles
    )

# ============================================================
# 5. SYNTHETIC TRAINING-STEP BENCHMARK
# ============================================================

log("\n5. SYNTHETIC TRAINING-STEP BENCHMARK")

# Actual development text is used for tokenization.
# Synthetic targets are used for hardware testing.
# No research classifier is trained or saved.


def cleanup():

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def benchmark(batch_size, precision):

    cleanup()

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    model = None
    optimizer = None
    inputs = None
    labels = None
    output = None
    loss = None
    logits = None
    scaler = None

    result = {
        "batch_size": batch_size,
        "sequence_length": MAX_LENGTH,
        "precision": precision,
        "gradient_accumulation_steps": 2,
        "status": "FAILED",
        "peak_allocated_mib": None,
        "peak_reserved_mib": None,
        "optimizer_step_seconds": None,
        "loss": None,
        "error": None
    }

    try:

        torch.cuda.reset_peak_memory_stats()

        model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint["local_path"],
            num_labels=NUM_LABELS,
            problem_type="multi_label_classification",
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True
        ).to("cuda")

        model.train()

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=2e-5,
            weight_decay=0.01
        )

        inputs = tokenizer(
            fit.text.iloc[:batch_size].tolist(),
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        inputs = {
            key: value.to("cuda")
            for key, value in inputs.items()
        }

        labels = torch.randint(
            0, 2,
            (batch_size, NUM_LABELS),
            device="cuda"
        ).float()

        dtype = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16
        }[precision]

        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(precision == "fp16")
        )

        # First step initializes optimizer state.
        # Second step provides a timed measurement.

        step_times = []

        for step in range(2):

            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()

            started = time.perf_counter()

            for micro_step in range(2):

                with torch.autocast(
                    device_type="cuda",
                    dtype=dtype,
                    enabled=(precision != "fp32")
                ):

                    output = model(**inputs)
                    logits = output.logits

                    loss = (
                        torch.nn.functional
                        .binary_cross_entropy_with_logits(
                            logits.float(),
                            labels
                        ) / 2
                    )

                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss.")

                scaler.scale(loss).backward()

            scaler.unscale_(optimizer)

            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            if not torch.isfinite(gradient_norm):
                raise RuntimeError("Nonfinite gradients.")

            scaler.step(optimizer)
            scaler.update()

            torch.cuda.synchronize()

            step_times.append(
                time.perf_counter() - started
            )

        result.update({
            "status": "PASS",
            "peak_allocated_mib": (
                torch.cuda.max_memory_allocated() / 1024**2
            ),
            "peak_reserved_mib": (
                torch.cuda.max_memory_reserved() / 1024**2
            ),
            "optimizer_step_seconds": step_times[-1],
            "loss": float(loss.detach().item() * 2)
        })

    except torch.cuda.OutOfMemoryError as error:

        result["status"] = "CUDA_OOM"
        result["error"] = str(error)

    except Exception as error:

        result["error"] = str(error)

    finally:

        model = optimizer = inputs = labels = None
        output = loss = logits = scaler = None

        cleanup()

    return result


if cuda_available and checkpoint["available"]:

    configurations = [
        (2, "fp32"),
        (2, "fp16"),
        (4, "fp16"),
        (8, "fp16")
    ]

    if hardware.get("bf16_supported"):

        configurations.extend([
            (4, "bf16"),
            (8, "bf16")
        ])

    for batch_size, precision in configurations:

        if psutil.virtual_memory().available < 512 * 1024**2:

            log("RAM safety threshold reached.")
            log("Remaining benchmarks skipped.")
            break

        result = benchmark(batch_size, precision)

        BENCHMARKS.append(result)

        log(
            f"Batch={batch_size} | "
            f"Precision={precision} | "
            f"Status={result['status']} | "
            f"Peak VRAM={result['peak_allocated_mib']} MiB"
        )

        if result["error"]:
            log(f"  Detail: {result['error']}")

else:

    log("GPU benchmark skipped: CUDA or checkpoint unavailable.")

benchmark_columns = [
    "batch_size",
    "sequence_length",
    "precision",
    "gradient_accumulation_steps",
    "status",
    "peak_allocated_mib",
    "peak_reserved_mib",
    "optimizer_step_seconds",
    "loss",
    "error"
]

benchmark_df = pd.DataFrame(
    BENCHMARKS,
    columns=benchmark_columns
)

save_csv(
    TABLES / "07_transformer_training_step_benchmarks.csv",
    benchmark_df
)

# ============================================================
# 6. FEASIBILITY ASSESSMENT
# ============================================================

log("\n6. FEASIBILITY ASSESSMENT")

successful = [
    result for result in BENCHMARKS
    if result["status"] == "PASS"
]

registered_candidates = [
    result for result in successful
    if result["batch_size"] == 8
    and result["gradient_accumulation_steps"] == 2
    and result["sequence_length"] == 256
]

registered_configuration_feasible = bool(
    registered_candidates
)

recommendation = None

if registered_candidates:

    recommendation = min(
        registered_candidates,
        key=lambda row: row["optimizer_step_seconds"]
    )

    log("Registered batch configuration passed smoke testing.")

elif successful:

    log(
        "Smaller batches passed, but the registered "
        "batch configuration remains unverified."
    )

    log(
        "Any batch-size amendment requires explicit "
        "development-stage review."
    )

else:

    log("Transformer training feasibility not established.")

log(
    "Smoke-test success does not establish "
    "full-epoch or full-budget feasibility."
)

feasibility = {
    "checkpoint_available": checkpoint["available"],
    "checkpoint_revision": checkpoint["revision"],
    "cuda_available": cuda_available,
    "benchmark_configurations_tested": len(BENCHMARKS),
    "successful_configurations": len(successful),
    "registered_batch_size": 8,
    "registered_gradient_accumulation": 2,
    "registered_effective_batch_size": 16,
    "registered_sequence_length": 256,
    "registered_configuration_smoke_test_passed":
        registered_configuration_feasible,
    "candidate_pilot_configuration": recommendation,
    "full_epoch_feasibility_established": False,
    "full_transformer_budget_authorized": False,
    "research_model_saved": False,
    "research_hypotheses_tested": False
}

save_json(
    VALIDATED / "07_transformer_feasibility_assessment.json",
    feasibility
)

# ============================================================
# 7. ARTIFACT PRESERVATION
# ============================================================

log("\n7. ARTIFACT PRESERVATION")

for relative, expected_hash in verified.items():
    assert sha256(ROOT / relative) == expected_hash

check("Inherited artifacts preserved", True)

for artifact in release["artifacts"]:
    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check(
    "All 422 frozen artifacts preserved",
    len(release["artifacts"]) == 422
)

check(
    "Frozen release manifest unchanged",
    sha256(release_path)
    == manifests[0]["frozen_release_manifest_sha256"]
)

save_csv(
    TABLES / "07_transformer_feasibility_validation_checks.csv",
    CHECKS
)

# ============================================================
# 8. FINAL MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",
    "phase": 4,
    "script": "07",
    "created_at": datetime.now().isoformat(),
    "source_dataset_sha256":
        manifests[0]["source_dataset_sha256"],
    "frozen_inventory_sha256":
        release["inventory_sha256"],
    "frozen_artifacts_verified": 422,
    "verified_inherited_artifacts": len(verified),
    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": all(
        row["status"] == "PASS" for row in CHECKS
    ),
    "hardware_inventory_completed": True,
    "checkpoint_revision_verified": checkpoint["available"],
    "checkpoint_revision": checkpoint["revision"],
    "tokenization_profiles": len(token_profiles),
    "benchmark_configurations": len(BENCHMARKS),
    "successful_benchmarks": len(successful),
    "registered_configuration_smoke_test_passed":
        registered_configuration_feasible,
    "synthetic_optimizer_steps_performed": bool(successful),
    "research_model_training_performed": False,
    "transformer_research_models_saved": False,
    "full_transformer_budget_authorized": False,
    "outer_test_execution_authorized": False,
    "calibration_predictions_generated": False,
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

save_json(
    VALIDATED / "07_transformer_feasibility_manifest.json",
    manifest
)

log("\n" + "=" * 80)
log("07 | FINAL TRANSFORMER FEASIBILITY SUMMARY")
log("=" * 80)

log(f"Inherited artifacts verified : {len(verified)}")
log("Frozen artifacts verified    : 422")
log(f"Checkpoint available         : {checkpoint['available']}")
log(f"Checkpoint revision          : {checkpoint['revision']}")
log(f"CUDA available               : {cuda_available}")
log(f"Benchmark configurations     : {len(BENCHMARKS)}")
log(f"Successful configurations    : {len(successful)}")
log(f"Registered configuration     : {registered_configuration_feasible}")
log(f"Validation checks            : {len(CHECKS)}")
log(f"Execution seconds            : {time.perf_counter() - START:.2f}")

log("\nRESEARCH STATUS")

log("Hardware inventory           : COMPLETED")
log("Full-epoch feasibility       : PENDING")
log("Transformer research training: NO")
log("Full transformer budget      : NOT APPROVED")
log("Reserved calibration access  : BLOCKED")
log("Outer test access            : BLOCKED")
log("Frozen artifacts modified    : NO")

log("\nSAVED OUTPUTS")

for path in SAVED:
    log(str(path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("07 | TRANSFORMER FEASIBILITY ASSESSMENT COMPLETED")
log("=" * 80)

(
    REPORTS / "07_transformer_feasibility_report.txt"
).write_text("\n".join(REPORT) + "\n")
