import os
import sys
import json
import math
import hashlib
import argparse
import tempfile
import subprocess
import importlib.util
import shutil

from pathlib import Path
from time import perf_counter
from datetime import datetime, timezone

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import pandas as pd


# ============================================================
# 11A1 | CONFIGURATION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

ADV = ROOT / "experiments/advanced_research"

SCRIPTS = ADV / "scripts"
VALIDATED = ADV / "outputs/validated"
TABLES = ADV / "outputs/tables"

PREDICTIONS = (
    ADV
    / "outputs/predictions/A06/tuning"
)

ENGINE_PATH = (
    SCRIPTS
    / "10E_transformer_training_engine.py"
)

ENGINE_MANIFEST = (
    VALIDATED
    / "10E_transformer_training_engine_manifest.json"
)

ENGINE_HASH = (
    "f42f72be84835b63832a0ec7c6e4578349"
    "01da10277a60f9d5b0f12ee6430139"
)

ENGINE_MANIFEST_HASH = (
    "b34cec80d7bae4fafd8cf101e3eda7db5"
    "9b128c9fed6a5351a7b835d63fff377"
)

CONFIGURATION = {

    "model_id": "A06",

    "outer_fold": 1,

    "crossfit_fold": 1,

    "tuning_fold": 1,

    "stage": "nested_tuning",

    "learning_rate": 1e-5,

    "weighting": "UNWEIGHTED",

    "seed": 42,

    "expected_training_records": 383,

    "expected_validation_records": 217,

    "epochs": 3,

    "effective_batch_size": 8
}

PROBABILITY_PATH = (
    PREDICTIONS
    / "11A1_A06_pilot_probabilities.npz"
)

ALIGNMENT_PATH = (
    PREDICTIONS
    / "11A1_A06_pilot_alignment.csv"
)

DIAGNOSTIC_PATH = (
    TABLES
    / "11A1_A06_pilot_training_diagnostics.json"
)

ATTEMPT_PATH = (
    TABLES
    / "11A1_A06_pilot_memory_attempts.csv"
)

LOCK_PATH = (
    VALIDATED
    / "11A1_A06_pilot_prediction_lock.json"
)

MANIFEST_PATH = (
    VALIDATED
    / "11A1_distilbert_empirical_training_pilot_manifest.json"
)

CHECKS = 0


# ============================================================
# VALIDATION UTILITIES
# ============================================================

def require(name, condition):

    global CHECKS

    CHECKS += 1

    if not condition:

        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:

        for block in iter(
            lambda: stream.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def verify(path, expected):

    require(

        f"File available: {path.name}",

        path.is_file()
    )

    require(

        f"Checksum verified: {path.name}",

        sha256(path) == expected
    )


def artifact(path):

    return {

        "path": str(path.relative_to(ROOT)),

        "sha256": sha256(path),

        "size_bytes": path.stat().st_size
    }


def save_json(path, document):

    with path.open(
        "x",
        encoding="utf-8"
    ) as stream:

        json.dump(
            document,
            stream,
            indent=2
        )

        stream.write("\n")


def publish(source, destination):

    with source.open("rb") as reader:

        with destination.open("xb") as writer:

            shutil.copyfileobj(
                reader,
                writer
            )

    require(

        "Published artifact reproduced",

        sha256(source)
        == sha256(destination)
    )


# ============================================================
# VERIFIED ENGINE IMPORT
# ============================================================

def load_engine():

    verify(
        ENGINE_PATH,
        ENGINE_HASH
    )

    verify(
        ENGINE_MANIFEST,
        ENGINE_MANIFEST_HASH
    )

    spec = importlib.util.spec_from_file_location(

        "dshc_transformer_engine",

        ENGINE_PATH
    )

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[spec.name] = module

    spec.loader.exec_module(module)

    return module


# ============================================================
# ISOLATED EMPIRICAL TRAINING WORKER
# ============================================================

def worker(staging_dir, micro_batch_size):

    import torch

    started = perf_counter()

    engine_module = load_engine()

    require(

        "Approved memory configuration",

        micro_batch_size in [1, 2]
    )

    config = CONFIGURATION

    engine = (
        engine_module.TransformerTrainingEngine(
            outer_fold=config["outer_fold"]
        )
    )

    print(

        f"\nA06 | Micro-batch={micro_batch_size} | "

        f"Accumulation={8 // micro_batch_size}",

        flush=True
    )

    free_memory, total_memory = (
        torch.cuda.mem_get_info()
    )

    print(

        f"Initial free VRAM: "

        f"{free_memory / 1024 ** 3:.3f} GiB",

        flush=True
    )

    print(

        "Starting empirical DistilBERT training...",

        flush=True
    )

    try:

        fitted = engine.fit(

            stage=config["stage"],

            learning_rate=config["learning_rate"],

            weighting=config["weighting"],

            seed=config["seed"],

            crossfit_fold=config["crossfit_fold"],

            tuning_fold=config["tuning_fold"],

            micro_batch_size=micro_batch_size
        )

        diagnostics = fitted["diagnostics"]

        expected_updates = (

            math.ceil(

                config["expected_training_records"]

                / config["effective_batch_size"]
            )

            * config["epochs"]
        )

        require(

            "Expected pilot training population",

            diagnostics["training_records"]
            == config["expected_training_records"]
        )

        require(

            "Optimizer step reconciliation",

            diagnostics["optimizer_updates"]
            == expected_updates
        )

        require(

            "Complete epoch profiles",

            len(diagnostics["epoch_profiles"]) == 3
        )

        require(

            "Trainability reconciliation",

            diagnostics["trainable_targets"]

            + diagnostics["constant_targets"]

            == 49
        )

        for row in diagnostics["epoch_profiles"]:

            require(

                "Finite empirical epoch loss",

                np.isfinite(row["mean_loss"])
            )

            print(

                f"Epoch {row['epoch']}/3 | "

                f"Loss={row['mean_loss']:.6f} | "

                f"Updates={row['optimizer_updates']}",

                flush=True
            )

        print(

            "\nGenerating tuning-validation predictions...",

            flush=True
        )

        result = engine.predict_validation(
            fitted
        )

        probabilities = np.asarray(

            result["probabilities"],

            dtype=np.float32
        )

        metadata = result["metadata"]

        target_columns = fitted[
            "target_columns"
        ]

        statistics = fitted[
            "statistics"
        ]

        require(

            "Expected validation probability shape",

            probabilities.shape == (
                217,
                49
            )
        )

        require(

            "Complete validation alignment",

            len(metadata) == 217
        )

        require(

            "Unique validation IDs",

            metadata["requirementID"].is_unique
        )

        require(

            "Original target dimensions",

            len(target_columns) == 49
        )

        require(

            "Finite probability matrix",

            np.isfinite(probabilities).all()
        )

        require(

            "Valid probability range",

            (

                (probabilities >= 0)

                & (probabilities <= 1)

            ).all()
        )

        constant = (
            ~statistics["trainable"]
        )

        require(

            "Constant target probabilities reproduced",

            np.all(

                probabilities[:, constant]

                == statistics["prevalence"][constant]
            )
        )

        # No validation labels are exported.
        # Threshold selection remains for 11A2.

        alignment = metadata[[

            "requirementID",

            "projectID",

            "leakage_group"

        ]].copy().reset_index(drop=True)

        alignment.insert(

            0,

            "prediction_row_index",

            np.arange(len(alignment))
        )

        alignment["outer_fold"] = 1

        alignment["crossfit_fold"] = 1

        alignment["tuning_fold"] = 1

        alignment["role"] = "tuning_validation"

        token_path = (
            staging_dir
            / "probabilities.npz"
        )

        with token_path.open("xb") as stream:

            np.savez_compressed(

                stream,

                probabilities=probabilities,

                target_columns=np.asarray(
                    target_columns,
                    dtype=str
                ),

                trainable=statistics["trainable"],

                training_prevalence=(
                    statistics["prevalence"]
                ),

                positive_weights=(
                    statistics["positive_weights"]
                )
            )

        alignment.to_csv(

            staging_dir / "alignment.csv",

            index=False,

            mode="x"
        )

        diagnostics.update({

            "validation_records": len(metadata),

            "gpu_name": (
                torch.cuda.get_device_name(0)
            ),

            "initial_free_vram_gib": (
                free_memory / 1024 ** 3
            ),

            "total_vram_gib": (
                total_memory / 1024 ** 3
            ),

            "end_to_end_peak_reserved_vram_gib": (

                torch.cuda.max_memory_reserved()

                / 1024 ** 3
            ),

            "worker_execution_seconds": (
                perf_counter() - started
            ),

            "worker_validation_checks": CHECKS,

            "engine_validation_checks": (
                engine_module.CHECKS
            ),

            "validation_gold_exported": False,

            "threshold_selection_performed": False,

            "model_weights_saved": False
        })

        save_json(

            staging_dir / "diagnostics.json",

            diagnostics
        )

        print(

            "Empirical training and inference: PASS",

            flush=True
        )

        return 0

    except torch.cuda.OutOfMemoryError:

        print(

            "CUDA OUT OF MEMORY: "

            "complete fit must restart",

            flush=True
        )

        return 75


# ============================================================
# MAIN PILOT CONTROLLER
# ============================================================

def main():

    started = perf_counter()

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 13 | ADVANCED DSHC RESEARCH")
    print("11A1 | DISTILBERT EMPIRICAL TRAINING PILOT")
    print("=" * 72)

    verify(
        ENGINE_PATH,
        ENGINE_HASH
    )

    verify(
        ENGINE_MANIFEST,
        ENGINE_MANIFEST_HASH
    )

    print("\nReusable training engine: VERIFIED")

    print("Empirical training authorization: VERIFIED")

    destinations = [

        PROBABILITY_PATH,

        ALIGNMENT_PATH,

        DIAGNOSTIC_PATH,

        ATTEMPT_PATH,

        LOCK_PATH,

        MANIFEST_PATH
    ]

    for path in destinations:

        require(

            f"New output artifact: {path.name}",

            not path.exists()
        )

        path.parent.mkdir(

            parents=True,

            exist_ok=True
        )

    attempts = []

    completed = False

    diagnostics = None

    # Each attempt runs in a fresh process.
    # Only an explicit CUDA OOM permits memory fallback.

    for attempt, micro_batch_size in enumerate(

        [2, 1],

        start=1
    ):

        print(

            f"\nStarting training attempt {attempt}",

            flush=True
        )

        with tempfile.TemporaryDirectory(

            prefix="11A1_distilbert_"

        ) as temporary:

            staging = Path(temporary)

            attempt_start = perf_counter()

            command = [

                sys.executable,

                "-u",

                str(Path(__file__).resolve()),

                "--worker",

                "--staging-dir",

                str(staging),

                "--micro-batch-size",

                str(micro_batch_size)
            ]

            result = subprocess.run(
                command,
                check=False
            )

            elapsed = (
                perf_counter() - attempt_start
            )

            status = (

                "PASS"

                if result.returncode == 0

                else "CUDA_OOM"

                if result.returncode == 75

                else "FAILED"
            )

            attempts.append({

                "attempt": attempt,

                "micro_batch_size": micro_batch_size,

                "gradient_accumulation": (
                    8 // micro_batch_size
                ),

                "status": status,

                "return_code": result.returncode,

                "execution_seconds": elapsed
            })

            if result.returncode == 75:

                if attempt == 1:

                    print(

                        "Approved memory fallback: "

                        "micro-batch 1, accumulation 8"
                    )

                    continue

                break

            if result.returncode != 0:

                raise RuntimeError(

                    "Empirical worker failed for a "

                    "non-CUDA-OOM reason. "

                    "No automatic fallback permitted."
                )

            diagnostics = json.loads(

                (
                    staging / "diagnostics.json"
                ).read_text()
            )

            with np.load(

                staging / "probabilities.npz",

                allow_pickle=False

            ) as data:

                probabilities = data["probabilities"]

                require(

                    "Pilot probability dimensions",

                    probabilities.shape == (217, 49)
                )

                require(

                    "Pilot probabilities finite",

                    np.isfinite(probabilities).all()
                )

                require(

                    "Pilot probability range",

                    (

                        (probabilities >= 0)

                        & (probabilities <= 1)

                    ).all()
                )

            alignment = pd.read_csv(

                staging / "alignment.csv",

                dtype=str,

                keep_default_na=False
            )

            require(

                "Pilot alignment dimensions",

                len(alignment) == 217
            )

            require(

                "Prediction row index alignment",

                np.array_equal(

                    alignment[
                        "prediction_row_index"
                    ].astype(int).to_numpy(),

                    np.arange(217)
                )
            )

            require(

                "Unique pilot validation requirements",

                alignment[
                    "requirementID"
                ].is_unique
            )

            require(

                "Pilot validation scope",

                alignment["role"].eq(
                    "tuning_validation"
                ).all()
            )

            require(

                "Pilot training population",

                diagnostics["training_records"] == 383
            )

            require(

                "Pilot optimizer updates",

                diagnostics["optimizer_updates"] == 144
            )

            require(

                "No tuning model weights saved",

                diagnostics["model_weights_saved"]
                is False
            )

            publish(

                staging / "probabilities.npz",

                PROBABILITY_PATH
            )

            publish(

                staging / "alignment.csv",

                ALIGNMENT_PATH
            )

            publish(

                staging / "diagnostics.json",

                DIAGNOSTIC_PATH
            )

            completed = True

            break

    require(

        "Empirical pilot completed",

        completed
    )

    with ATTEMPT_PATH.open(

        "x",

        encoding="utf-8"

    ) as stream:

        pd.DataFrame(attempts).to_csv(

            stream,

            index=False
        )

    # ========================================================
    # REUSABLE TUNING PREDICTION LOCK
    # ========================================================

    lock = {

        "research_name": "DSHC",

        "phase": 13,

        "stage": "11A1",

        "analysis_role": "EXPLORATORY",

        "configuration": CONFIGURATION,

        "successful_micro_batch_size": (
            diagnostics["micro_batch_size"]
        ),

        "training_engine_sha256": ENGINE_HASH,

        "probabilities": artifact(
            PROBABILITY_PATH
        ),

        "alignment": artifact(
            ALIGNMENT_PATH
        ),

        "diagnostics": artifact(
            DIAGNOSTIC_PATH
        ),

        "memory_attempts": artifact(
            ATTEMPT_PATH
        ),

        "reusable_for_11A2_tuning": True,

        "threshold_selection_performed": False,

        "validation_gold_exported": False
    }

    save_json(
        LOCK_PATH,
        lock
    )

    # ========================================================
    # FINAL RESEARCH MANIFEST
    # ========================================================

    manifest = {

        "research_name": "DSHC",

        "phase": 13,

        "stage": "11A1",

        "script": Path(__file__).name,

        "script_sha256": sha256(
            Path(__file__)
        ),

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "analysis_role": "EXPLORATORY",

        "configuration": CONFIGURATION,

        "successful_empirical_fits": 1,

        "training_attempts": len(attempts),

        "memory_fallback_used": (
            diagnostics["micro_batch_size"] == 1
        ),

        "training_records": 383,

        "validation_records": 217,

        "optimizer_updates": 144,

        "prediction_lock_sha256": sha256(
            LOCK_PATH
        ),

        "remaining_A06_tuning_fits": 143,

        "remaining_A06_total_planned_fits": 179,

        "empirical_training_performed": True,

        "threshold_selection_performed": False,

        "model_weights_saved": False,

        "validation_gold_exported": False,

        "outer_test_content_loaded": False,

        "outer_test_outcomes_accessed": False,

        "reserved_calibration_accessed": False,

        "primary_classifier_selected": False,

        "frozen_artifacts_modified": False,

        "controller_validation_checks": CHECKS,

        "worker_validation_checks": (

            diagnostics["worker_validation_checks"]
        ),

        "engine_validation_checks": (

            diagnostics["engine_validation_checks"]
        ),

        "failed_validation_checks": 0,

        "execution_seconds": (
            perf_counter() - started
        ),

        "verified_inputs": {

            str(
                ENGINE_PATH.relative_to(ROOT)
            ): ENGINE_HASH,

            str(
                ENGINE_MANIFEST.relative_to(ROOT)
            ): ENGINE_MANIFEST_HASH
        },

        "exported_artifacts": [

            artifact(path)

            for path in destinations

            if path != MANIFEST_PATH
        ]
    }

    save_json(

        MANIFEST_PATH,

        manifest
    )

    # ========================================================
    # COMPACT FINAL REPORT
    # ========================================================

    print("\n" + "=" * 72)
    print("11A1 | FINAL EMPIRICAL PILOT SUMMARY")
    print("=" * 72)

    print("Model                           : A06")
    print("Training requirements           : 383")
    print("Validation requirements         : 217")

    print(

        "Trainable targets               :",

        diagnostics["trainable_targets"]
    )

    print(

        "Constant targets                :",

        diagnostics["constant_targets"]
    )

    print("Epochs completed                : 3")
    print("Optimizer updates               : 144")

    print(

        "Warmup steps                    :",

        diagnostics["warmup_steps"]
    )

    print(

        "Micro-batch size                :",

        diagnostics["micro_batch_size"]
    )

    print(

        "Gradient accumulation           :",

        diagnostics["gradient_accumulation"]
    )

    print(

        "Initial epoch loss              :",

        f"{diagnostics['epoch_profiles'][0]['mean_loss']:.6f}"
    )

    print(

        "Final epoch loss                :",

        f"{diagnostics['epoch_profiles'][-1]['mean_loss']:.6f}"
    )

    print(

        "Peak allocated VRAM GiB         :",

        f"{diagnostics['peak_allocated_vram_gib']:.4f}"
    )

    print(

        "Peak reserved VRAM GiB          :",

        f"{diagnostics['peak_reserved_vram_gib']:.4f}"
    )

    print(

        "End-to-end reserved VRAM GiB    :",

        f"{diagnostics['end_to_end_peak_reserved_vram_gib']:.4f}"
    )

    print(

        "Minimum sampled available RAM   :",

        f"{diagnostics['minimum_sampled_available_ram_gib']:.4f} GiB"
    )

    print(

        "Training seconds                :",

        f"{diagnostics['execution_seconds']:.2f}"
    )

    print(

        "Worker seconds                  :",

        f"{diagnostics['worker_execution_seconds']:.2f}"
    )

    print("Successful planned fits         : 1/180")
    print("Remaining tuning fits           : 143")

    print(

        "Memory fallback used            :",

        "YES"

        if diagnostics["micro_batch_size"] == 1

        else "NO"
    )

    print(

        "Validation checks               :",

        CHECKS

        + diagnostics["worker_validation_checks"]

        + diagnostics["engine_validation_checks"]
    )

    print("Failed validation checks        : 0")

    print("\nRESEARCH STATUS")
    print("Empirical DistilBERT training    : PASS")
    print("Validation predictions           : LOCKED")
    print("Pilot reuse for tuning           : READY")
    print("Threshold selection              : PENDING")
    print("Model weights saved              : NO")
    print("Outer test outcomes accessed     : NO")
    print("Frozen artifacts modified        : NO")

    print("\nPREDICTION LOCK CHECKSUM")
    print(sha256(LOCK_PATH))

    print("\nMANIFEST CHECKSUM")
    print(sha256(MANIFEST_PATH))

    print("=" * 72)
    print("11A1 | EMPIRICAL DISTILBERT PILOT COMPLETED")
    print("=" * 72)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--worker",

        action="store_true"
    )

    parser.add_argument(

        "--staging-dir",

        type=Path
    )

    parser.add_argument(

        "--micro-batch-size",

        type=int,

        default=2
    )

    args = parser.parse_args()

    if args.worker:

        if args.staging_dir is None:

            raise ValueError(
                "Worker staging directory required"
            )

        sys.exit(

            worker(

                args.staging_dir,

                args.micro_batch_size
            )
        )

    main()
