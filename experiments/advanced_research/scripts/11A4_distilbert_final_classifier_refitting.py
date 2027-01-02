import os
import sys
import gc
import json
import math
import fcntl
import shutil
import hashlib
import argparse
import tempfile
import subprocess
import importlib.util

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
# 11A4 | CONFIGURATION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
ADV = ROOT / "experiments/advanced_research"

SCRIPTS = ADV / "scripts"
VALIDATED = ADV / "outputs/validated"
TABLES = ADV / "outputs/tables"

MODEL_DIR = (
    ADV / "models/classification/A06/11A4_final_models"
)

ENGINE_PATH = (
    SCRIPTS / "10E_transformer_training_engine.py"
)

SELECTION_LOCK = (
    VALIDATED / "11A2B_A06_configuration_selection_lock.json"
)

EVALUATION_LOCK = (
    VALIDATED / "11A3B_A06_oof_evaluation_lock.json"
)

EVALUATION_MANIFEST = (
    VALIDATED
    / "11A3B_distilbert_oof_evaluation_manifest.json"
)

TRAINING_LOCK = (
    VALIDATED / "11A4_A06_final_training_lock.json"
)

MANIFEST_PATH = (
    VALIDATED
    / "11A4_distilbert_final_classifier_refitting_manifest.json"
)

PROFILE_PATH = (
    TABLES / "11A4_A06_final_refit_profiles.csv"
)

ENGINE_HASH = (
    "f42f72be84835b63832a0ec7c6e4578349"
    "01da10277a60f9d5b0f12ee6430139"
)

EXPECTED_HASHES = {

    ENGINE_PATH: ENGINE_HASH,

    SELECTION_LOCK:

        "ecf24c9a4d6be9c5e53e5affac0cc595"
        "eaf874f6eca038a012854d700fafd781",

    EVALUATION_LOCK:

        "27e55a604e0dc42930f17017c8d51c3fe"
        "2c55bca6e70427beb6eda13a5768500",

    EVALUATION_MANIFEST:

        "e5f72ddcbeab8cc0d9567f541bb63862"
        "d2afb22cf1d0192ff562e9f0ce482c1b"
}

EXPECTED_COUNTS = {

    1: 860,

    2: 934,

    3: 779
}

SEEDS = [42, 123, 2026]

STRATEGIES = {

    "F05": "FIXED_0_5",

    "GT": "GLOBAL_TUNED",

    "LT": "LEVEL_SPECIFIC_TUNED",

    "PL": "REGULARIZED_PER_LABEL"
}

TOLERANCE = 1e-6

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


def verify(path, checksum):

    require(
        f"Available file: {path.name}",
        path.is_file()
    )

    require(
        f"Verified checksum: {path.name}",
        sha256(path) == checksum
    )


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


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


def artifact(path):

    return {

        "path": str(path.relative_to(ROOT)),

        "sha256": sha256(path),

        "size_bytes": path.stat().st_size
    }


def verify_artifact(record):

    path = ROOT / record["path"]

    verify(
        path,
        record["sha256"]
    )

    require(

        "Original artifact size",

        path.stat().st_size == record["size_bytes"]
    )

    return path


# ============================================================
# VERIFY ORIGINAL SELECTION AND EVALUATION
# ============================================================

def load_registers():

    for path, checksum in EXPECTED_HASHES.items():

        verify(path, checksum)

    selection = read_json(
        SELECTION_LOCK
    )

    evaluation = read_json(
        EVALUATION_LOCK
    )

    manifest = read_json(
        EVALUATION_MANIFEST
    )

    require(

        "Original OOF evaluation lock",

        manifest["evaluation_lock_sha256"]

        == sha256(EVALUATION_LOCK)
    )

    require(

        "Original configuration selection lock",

        evaluation["source_selection_lock_sha256"]

        == sha256(SELECTION_LOCK)
    )

    require(

        "No retrospective seed selection",

        evaluation["best_seed_selected"]
        is False
    )

    require(

        "No threshold reselection",

        evaluation["threshold_reselection_performed"]
        is False
    )

    selected = pd.read_csv(

        verify_artifact(

            selection["selected_configurations"]
        )
    )

    thresholds = pd.read_csv(

        verify_artifact(

            selection["selected_thresholds"]
        )
    )

    require(
        "Complete selected configurations",
        len(selected) == 12
    )

    require(
        "Complete threshold register",
        len(thresholds) == 2352
    )

    return selected, thresholds


# ============================================================
# REGISTER NINE FINAL TRAINING JOBS
# ============================================================

def build_jobs(selected):

    jobs = []

    for outer, records in EXPECTED_COUNTS.items():

        rows = selected.loc[

            selected["outer_fold"].eq(outer)

            & selected["scope"].eq(
                "final_refit_tuning"
            )
        ]

        require(

            "Unique final-refit configuration",

            len(rows) == 1
        )

        row = rows.iloc[0]

        require(

            "Original selected configuration",

            row["configuration_id"] == "C04"

            and float(row["learning_rate"]) == 2e-5

            and row["weighting"]

            == "CLIPPED_NEGATIVE_TO_POSITIVE_RATIO"
        )

        for seed in SEEDS:

            jobs.append({

                "job_id": f"O{outer}_S{seed}",

                "model_id": "A06",

                "outer_fold": outer,

                "stage": "outer",

                "configuration_id": str(
                    row["configuration_id"]
                ),

                "learning_rate": float(
                    row["learning_rate"]
                ),

                "weighting": str(
                    row["weighting"]
                ),

                "seed": seed,

                "expected_training_records": records
            })

    require(
        "Nine registered final refits",
        len(jobs) == 9
    )

    return jobs


# ============================================================
# RECOVER FINAL-REFIT THRESHOLDS
# ============================================================

def recover_thresholds(job, register):

    rows = register.loc[

        register["outer_fold"].eq(
            job["outer_fold"]
        )

        & register["scope"].eq(
            "final_refit_tuning"
        )
    ]

    require(

        "Complete final threshold register",

        len(rows) == 196
    )

    require(

        "Original selected configuration",

        rows["configuration_id"].eq(

            job["configuration_id"]

        ).all()
    )

    require(

        "Original threshold selection seed",

        rows["selection_seed"].eq(42).all()
    )

    targets = None

    trainable = None

    positive_support = None

    negative_support = None

    vectors = []

    for strategy in STRATEGIES.values():

        subset = rows.loc[

            rows["strategy"].eq(strategy)

        ].sort_values(
            "target_index"
        )

        names = subset["target"].tolist()

        mask = (

            subset["trainable"]

            .astype(str)

            .str.lower()

            .eq("true")

            .to_numpy()
        )

        positive = subset[

            "development_positive_support"

        ].to_numpy(dtype=int)

        negative = subset[

            "development_negative_support"

        ].to_numpy(dtype=int)

        vector = subset[

            "threshold"

        ].to_numpy(dtype=float)

        require(

            "Complete original target positions",

            subset["target_index"].tolist()

            == list(range(49))
        )

        require(

            "Valid final thresholds",

            np.isfinite(vector).all()

            and (

                (vector > 0)

                & (vector < 1)

            ).all()
        )

        if targets is None:

            targets = names

            trainable = mask

            positive_support = positive

            negative_support = negative

        else:

            require(

                "Consistent target order",

                targets == names
            )

            require(

                "Consistent trainability",

                np.array_equal(
                    trainable,
                    mask
                )
            )

            require(

                "Consistent target support",

                np.array_equal(

                    positive_support,

                    positive
                )

                and np.array_equal(

                    negative_support,

                    negative
                )
            )

        vectors.append(vector)

    return {

        "target_columns": targets,

        "trainable": trainable,

        "positive_support": positive_support,

        "negative_support": negative_support,

        "thresholds": np.stack(vectors)
    }


# ============================================================
# VERIFIED TRANSFORMER ENGINE IMPORT
# ============================================================

def load_engine():

    verify(
        ENGINE_PATH,
        ENGINE_HASH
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
# SYNTHETIC SERIALIZATION VERIFICATION
# ============================================================

def synthetic_inputs():

    ids = np.zeros(

        (3, 128),

        dtype=np.int64
    )

    masks = np.zeros_like(ids)

    # Valid synthetic DistilBERT token IDs.
    # No requirement text or dataset outcome is used.

    sequences = [

        [101, 2000, 2001, 102],

        [101, 3000, 4000, 5000, 102],

        [101, 1000, 2000, 3000, 4000, 102]
    ]

    for index, sequence in enumerate(sequences):

        ids[index, :len(sequence)] = sequence

        masks[index, :len(sequence)] = 1

    return ids, masks


def synthetic_logits(model, ids, masks):

    import torch

    model.eval()

    device = next(
        model.parameters()
    ).device

    input_ids = torch.as_tensor(

        ids,

        dtype=torch.long,

        device=device
    )

    attention_mask = torch.as_tensor(

        masks,

        dtype=torch.long,

        device=device
    )

    with torch.inference_mode():

        with torch.autocast(

            device_type="cuda",

            dtype=torch.bfloat16
        ):

            logits = model(

                input_ids,

                attention_mask
            )

    values = logits.float().cpu().numpy()

    require(

        "Synthetic output dimensions",

        values.shape == (3, 49)
    )

    require(

        "Finite synthetic logits",

        np.isfinite(values).all()
    )

    return values


# ============================================================
# FINAL TRAINING AND SERIALIZATION WORKER
# ============================================================

def worker(
    job,
    register,
    staging,
    micro_batch_size
):

    import torch

    from safetensors.torch import (

        save_file,

        load_file
    )

    started = perf_counter()

    module = load_engine()

    engine = module.TransformerTrainingEngine(

        outer_fold=job["outer_fold"]
    )

    approved = recover_thresholds(

        job,

        register
    )

    try:

        fitted = engine.fit(

            stage="outer",

            learning_rate=job["learning_rate"],

            weighting=job["weighting"],

            seed=job["seed"],

            micro_batch_size=micro_batch_size
        )

        diagnostics = fitted["diagnostics"]

        statistics = fitted["statistics"]

        require(

            "Final training population",

            diagnostics["training_records"]

            == job["expected_training_records"]
        )

        require(

            "Original target taxonomy",

            fitted["target_columns"]

            == approved["target_columns"]
        )

        require(

            "Final scope trainability",

            np.array_equal(

                statistics["trainable"],

                approved["trainable"]
            )
        )

        require(

            "Positive target support reproduced",

            np.array_equal(

                statistics["positive"],

                approved["positive_support"]
            )
        )

        require(

            "Negative target support reproduced",

            np.array_equal(

                statistics["negative"],

                approved["negative_support"]
            )
        )

        model = fitted.pop("model")

        ids, masks = synthetic_inputs()

        original_logits = synthetic_logits(

            model,

            ids,

            masks
        )

        parameter_count = sum(

            parameter.numel()

            for parameter in model.parameters()
        )

        # Serialize learned weights on CPU.
        state = {

            name: value.detach().cpu().contiguous()

            for name, value in model.state_dict().items()
        }

        weight_path = (

            staging / "model.safetensors"
        )

        save_file(

            state,

            str(weight_path)
        )

        model.encoder.config.to_json_file(

            staging / "encoder_config.json"
        )

        del state, model

        gc.collect()

        torch.cuda.empty_cache()

        # Reconstruct the original architecture and load
        # the serialized fine-tuned model weights.

        restored = module.DSHCTransformer()

        restored_state = load_file(

            str(weight_path),

            device="cpu"
        )

        result = restored.load_state_dict(

            restored_state,

            strict=True
        )

        require(

            "Complete model state restoration",

            not result.missing_keys

            and not result.unexpected_keys
        )

        del restored_state

        restored = restored.to("cuda")

        reloaded_logits = synthetic_logits(

            restored,

            ids,

            masks
        )

        difference = float(

            np.max(

                np.abs(

                    original_logits

                    - reloaded_logits
                )
            )
        )

        require(

            "Synthetic serialization equivalence",

            difference <= TOLERANCE
        )

        del restored

        gc.collect()

        torch.cuda.empty_cache()

        with (

            staging / "synthetic_verification.npz"

        ).open("xb") as stream:

            np.savez_compressed(

                stream,

                input_ids=ids,

                attention_mask=masks,

                original_logits=original_logits,

                reloaded_logits=reloaded_logits
            )

        training_metadata = fitted[
            "training_metadata"
        ][[

            "requirementID",

            "projectID",

            "leakage_group"
        ]].copy()

        training_metadata.to_csv(

            staging / "training_alignment.csv",

            index=False,

            mode="x"
        )

        model_metadata = {

            "model_id": "A06",

            "outer_fold": job["outer_fold"],

            "seed": job["seed"],

            "configuration_id": job["configuration_id"],

            "learning_rate": job["learning_rate"],

            "weighting": job["weighting"],

            "checkpoint_revision": (

                module.REVISION
            ),

            "architecture": (

                "DISTILBERT_FIRST_TOKEN_LINEAR_768_TO_49"
            ),

            "maximum_sequence_length": 128,

            "target_columns": (

                fitted["target_columns"]
            ),

            "trainable": (

                statistics["trainable"].tolist()
            ),

            "training_prevalence": (

                statistics["prevalence"].tolist()
            ),

            "positive_support": (

                statistics["positive"].astype(int).tolist()
            ),

            "negative_support": (

                statistics["negative"].astype(int).tolist()
            ),

            "positive_weights": (

                statistics["positive_weights"].tolist()
            ),

            "threshold_selection_seed": 42,

            "thresholds": {

                strategy: approved[

                    "thresholds"

                ][index].tolist()

                for index, strategy in enumerate(
                    STRATEGIES
                )
            },

            "parameter_count": parameter_count,

            "weights_format": "SAFETENSORS",

            "engine_sha256": ENGINE_HASH,

            "model_weights_sha256": (

                sha256(weight_path)
            ),

            "synthetic_reproduction_difference": (

                difference
            ),

            "outer_test_inference_performed": False,

            "threshold_reselection_performed": False
        }

        save_json(

            staging / "model_metadata.json",

            model_metadata
        )

        diagnostics.update({

            "configuration_id": job["configuration_id"],

            "parameter_count": parameter_count,

            "model_size_bytes": (

                weight_path.stat().st_size
            ),

            "synthetic_reproduction_difference": (

                difference
            ),

            "synthetic_reproduction_passed": True,

            "worker_execution_seconds": (

                perf_counter() - started
            ),

            "threshold_reselection_performed": False,

            "outer_test_inference_performed": False,

            "worker_validation_checks": CHECKS,

            "engine_validation_checks": module.CHECKS
        })

        save_json(

            staging / "diagnostics.json",

            diagnostics
        )

        return 0

    except torch.cuda.OutOfMemoryError:

        print(
            "CUDA_OUT_OF_MEMORY",
            flush=True
        )

        return 75


# ============================================================
# VALIDATE SERIALIZED FINAL MODEL BUNDLE
# ============================================================

def validate_bundle(
    directory,
    job,
    register
):

    metadata = read_json(

        directory / "model_metadata.json"
    )

    diagnostics = read_json(

        directory / "diagnostics.json"
    )

    weights = (

        directory / "model.safetensors"
    )

    verify(

        weights,

        metadata["model_weights_sha256"]
    )

    for field in [

        "model_id",

        "outer_fold",

        "seed",

        "configuration_id",

        "learning_rate",

        "weighting"
    ]:

        require(

            f"Final model identity: {field}",

            metadata[field]

            == diagnostics[field]

            == job[field]
        )

    approved = recover_thresholds(

        job,

        register
    )

    require(

        "Serialized target order",

        metadata["target_columns"]

        == approved["target_columns"]
    )

    require(

        "Serialized target training mask",

        np.array_equal(

            metadata["trainable"],

            approved["trainable"]
        )
    )

    require(

        "Serialized positive support",

        np.array_equal(

            metadata["positive_support"],

            approved["positive_support"]
        )
    )

    require(

        "Serialized negative support",

        np.array_equal(

            metadata["negative_support"],

            approved["negative_support"]
        )
    )

    for index, strategy in enumerate(
        STRATEGIES
    ):

        require(

            "Original locked threshold vector",

            np.array_equal(

                metadata["thresholds"][strategy],

                approved["thresholds"][index]
            )
        )

    require(

        "Original threshold selection seed",

        metadata["threshold_selection_seed"] == 42
    )

    alignment = pd.read_csv(

        directory / "training_alignment.csv",

        dtype=str,

        keep_default_na=False
    )

    require(

        "Complete final training alignment",

        len(alignment)

        == diagnostics["training_records"]

        == job["expected_training_records"]
    )

    require(

        "Unique final training identifiers",

        alignment["requirementID"].is_unique
    )

    require(

        "Complete optimizer update count",

        diagnostics["optimizer_updates"]

        == 3 * math.ceil(

            job["expected_training_records"] / 8
        )
    )

    require(

        "Three completed training epochs",

        len(diagnostics["epoch_profiles"]) == 3
    )

    with np.load(

        directory / "synthetic_verification.npz",

        allow_pickle=False

    ) as archive:

        original = archive["original_logits"]

        restored = archive["reloaded_logits"]

        require(

            "Synthetic inference matrix shape",

            original.shape == restored.shape == (3, 49)
        )

        require(

            "Finite synthetic verification values",

            np.isfinite(original).all()

            and np.isfinite(restored).all()
        )

        difference = float(

            np.abs(

                original - restored

            ).max()
        )

        require(

            "Serialized model reproduction",

            difference <= TOLERANCE

            and difference

            == diagnostics[
                "synthetic_reproduction_difference"
            ]
        )

    require(

        "No final test predictions generated",

        metadata["outer_test_inference_performed"]

        is False
    )

    require(

        "No threshold reselection",

        metadata["threshold_reselection_performed"]

        is False
    )

    return diagnostics


# ============================================================
# RESUMABLE BUNDLE LOCK VERIFICATION
# ============================================================

def verify_bundle_lock(
    directory,
    job,
    register
):

    lock = read_json(

        directory / "bundle_lock.json"
    )

    require(

        "Original final model job",

        lock["job"] == job
    )

    require(

        "Unchanged training engine",

        lock["engine_sha256"] == ENGINE_HASH
    )

    require(

        "Unchanged refitting controller",

        lock["controller_sha256"]

        == sha256(Path(__file__))
    )

    require(

        "Original selection provenance",

        lock["selection_lock_sha256"]

        == sha256(SELECTION_LOCK)
    )

    for record in lock["artifacts"]:

        path = directory / record["filename"]

        verify(

            path,

            record["sha256"]
        )

        require(

            "Bundle artifact size",

            path.stat().st_size

            == record["size_bytes"]
        )

    return validate_bundle(

        directory,

        job,

        register
    )


# ============================================================
# EXECUTE ONE FINAL REFIT
# ============================================================

def execute_job(job, register):

    destination = MODEL_DIR / job["job_id"]

    require(

        "New final model destination",

        not destination.exists()
    )

    staging = Path(

        tempfile.mkdtemp(

            prefix=".staging_",

            dir=MODEL_DIR
        )
    )

    attempts = []

    try:

        diagnostics = None

        for attempt, micro in enumerate(

            [2, 1],

            start=1
        ):

            started = perf_counter()

            log_path = (

                staging

                / f"attempt_{attempt}.log"
            )

            command = [

                sys.executable,

                "-u",

                str(Path(__file__).resolve()),

                "--worker",

                "--job-id",

                job["job_id"],

                "--staging-dir",

                str(staging),

                "--micro-batch-size",

                str(micro)
            ]

            with log_path.open("x") as log:

                result = subprocess.run(

                    command,

                    stdout=log,

                    stderr=subprocess.STDOUT,

                    check=False
                )

            attempts.append({

                "attempt": attempt,

                "micro_batch_size": micro,

                "return_code": result.returncode,

                "execution_seconds": (

                    perf_counter() - started
                )
            })

            if result.returncode == 75:

                print(

                    f"{job['job_id']} | "

                    f"CUDA OOM | Micro-batch={micro}"
                )

                for path in staging.iterdir():

                    if path.is_file() and not (

                        path.name.startswith("attempt_")
                    ):

                        path.unlink()

                continue

            if result.returncode != 0:

                print(
                    log_path.read_text()[-5000:]
                )

                raise RuntimeError(

                    f"Non-OOM worker failure: "

                    f"{job['job_id']}"
                )

            diagnostics = validate_bundle(

                staging,

                job,

                register
            )

            break

        require(

            "Successful final model training",

            diagnostics is not None
        )

        files = [

            {

                "filename": path.name,

                "sha256": sha256(path),

                "size_bytes": path.stat().st_size
            }

            for path in sorted(staging.iterdir())

            if path.is_file()
        ]

        save_json(

            staging / "bundle_lock.json",

            {

                "job": job,

                "engine_sha256": ENGINE_HASH,

                "controller_sha256": (

                    sha256(Path(__file__))
                ),

                "selection_lock_sha256": (

                    sha256(SELECTION_LOCK)
                ),

                "attempts": attempts,

                "artifacts": files
            }
        )

        os.rename(

            staging,

            destination
        )

        return diagnostics

    finally:

        if staging.exists():

            shutil.rmtree(staging)


# ============================================================
# MAIN FINAL-REFIT CONTROLLER
# ============================================================

def controller(max_new_fits=None):

    started = perf_counter()

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 13 | ADVANCED DSHC RESEARCH")
    print("11A4 | DISTILBERT FINAL CLASSIFIER REFITTING")
    print("=" * 72)

    selected, register = load_registers()

    jobs = build_jobs(
        selected
    )

    print("\nDevelopment outcome evaluation: VERIFIED")
    print("Original configuration selection: VERIFIED")
    print("Original final-refit thresholds: VERIFIED")

    MODEL_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    with (

        MODEL_DIR / ".controller.lock"

    ).open("a") as handle:

        fcntl.flock(

            handle,

            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        finished = 0

        for job in jobs:

            directory = MODEL_DIR / job["job_id"]

            if directory.exists():

                verify_bundle_lock(

                    directory,

                    job,

                    register
                )

                finished += 1

        if MANIFEST_PATH.exists():

            previous = read_json(
                MANIFEST_PATH
            )

            require(

                "Completed model population",

                finished == 9
            )

            verify(

                TRAINING_LOCK,

                previous["training_lock_sha256"]
            )

            print("\nAll nine final models already completed.")

            return

        for path in [

            TRAINING_LOCK,

            PROFILE_PATH
        ]:

            require(

                f"New final artifact: {path.name}",

                not path.exists()
            )

        print("Scheduled final refits: 9")

        print(
            "Verified completed models:",
            finished
        )

        new_fits = 0

        print("\nStarting final classifier training")

        for job in jobs:

            directory = MODEL_DIR / job["job_id"]

            if directory.exists():

                continue

            if (

                max_new_fits is not None

                and new_fits >= max_new_fits
            ):

                break

            diagnostics = execute_job(

                job,

                register
            )

            finished += 1

            new_fits += 1

            print(

                f"[{finished}/9] "

                f"{job['job_id']} | "

                f"Records={diagnostics['training_records']} | "

                f"Loss={diagnostics['epoch_profiles'][-1]['mean_loss']:.5f} | "

                f"Reproduction={diagnostics['synthetic_reproduction_difference']:.2e} | "

                f"{diagnostics['worker_execution_seconds']:.2f}s | PASS",

                flush=True
            )

        if finished != 9:

            print("\n11A4 | PARTIAL REFITTING CHECKPOINT")

            print("Completed final models:", finished)

            print("Remaining final models:", 9 - finished)

            print("Serialized artifacts: PRESERVED")

            return

        registered = []

        profiles = []

        for job in jobs:

            directory = MODEL_DIR / job["job_id"]

            diagnostics = verify_bundle_lock(

                directory,

                job,

                register
            )

            profiles.append({

                **job,

                "training_records": (

                    diagnostics["training_records"]
                ),

                "trainable_targets": (

                    diagnostics["trainable_targets"]
                ),

                "constant_targets": (

                    diagnostics["constant_targets"]
                ),

                "optimizer_updates": (

                    diagnostics["optimizer_updates"]
                ),

                "micro_batch_size": (

                    diagnostics["micro_batch_size"]
                ),

                "peak_reserved_vram_gib": (

                    diagnostics["peak_reserved_vram_gib"]
                ),

                "training_seconds": (

                    diagnostics["execution_seconds"]
                ),

                "worker_seconds": (

                    diagnostics["worker_execution_seconds"]
                ),

                "model_size_bytes": (

                    diagnostics["model_size_bytes"]
                ),

                "synthetic_reproduction_difference": (

                    diagnostics[
                        "synthetic_reproduction_difference"
                    ]
                )
            })

            registered.append({

                "job": job,

                "bundle_lock": artifact(

                    directory / "bundle_lock.json"
                ),

                "weights": artifact(

                    directory / "model.safetensors"
                ),

                "metadata": artifact(

                    directory / "model_metadata.json"
                ),

                "encoder_config": artifact(

                    directory / "encoder_config.json"
                ),

                "training_alignment": artifact(

                    directory / "training_alignment.csv"
                ),

                "synthetic_verification": artifact(

                    directory / "synthetic_verification.npz"
                )
            })

        frame = pd.DataFrame(profiles)

        require(

            "Complete final model population",

            len(frame) == 9
        )

        require(

            "Complete training record slots",

            frame["training_records"].sum() == 7719
        )

        require(

            "All synthetic reproductions passed",

            frame[

                "synthetic_reproduction_difference"

            ].le(TOLERANCE).all()
        )

        with PROFILE_PATH.open(

            "x",

            encoding="utf-8"

        ) as stream:

            frame.to_csv(

                stream,

                index=False
            )

        lock = {

            "research_name": "DSHC",

            "phase": 13,

            "stage": "11A4",

            "model_id": "A06",

            "analysis_role": "EXPLORATORY",

            "final_model_bundles": 9,

            "training_seeds": SEEDS,

            "threshold_selection_seed": 42,

            "reference_seed": 42,

            "threshold_strategies": STRATEGIES,

            "source_selection_lock_sha256": (

                sha256(SELECTION_LOCK)
            ),

            "source_evaluation_lock_sha256": (

                sha256(EVALUATION_LOCK)
            ),

            "engine_sha256": ENGINE_HASH,

            "registered_models": registered,

            "outer_test_inference_performed": False,

            "primary_classifier_selected": False
        }

        save_json(

            TRAINING_LOCK,

            lock
        )

        manifest = {

            "research_name": "DSHC",

            "phase": 13,

            "stage": "11A4",

            "model_id": "A06",

            "analysis_role": "EXPLORATORY",

            "script_sha256": (

                sha256(Path(__file__))
            ),

            "created_at": datetime.now(

                timezone.utc

            ).isoformat(),

            "successful_final_refits": 9,

            "total_completed_A06_fits": 180,

            "training_seeds": SEEDS,

            "serialized_model_bundles": 9,

            "registered_configurations": 36,

            "registered_thresholds": 1764,

            "training_record_slots": 7719,

            "optimizer_updates": int(

                frame["optimizer_updates"].sum()
            ),

            "total_training_seconds": float(

                frame["training_seconds"].sum()
            ),

            "total_model_size_bytes": int(

                frame["model_size_bytes"].sum()
            ),

            "maximum_reserved_vram_gib": float(

                frame["peak_reserved_vram_gib"].max()
            ),

            "maximum_reproduction_difference": float(

                frame[
                    "synthetic_reproduction_difference"
                ].max()
            ),

            "synthetic_reproduction_passed": 9,

            "training_lock_sha256": (

                sha256(TRAINING_LOCK)
            ),

            "threshold_reselection_performed": False,

            "outer_test_inference_performed": False,

            "outer_test_outcomes_accessed": False,

            "best_seed_selected": False,

            "primary_classifier_selected": False,

            "frozen_artifacts_modified": False,

            "validation_checks": CHECKS,

            "failed_validation_checks": 0,

            "current_session_seconds": (

                perf_counter() - started
            ),

            "verified_inputs": {

                str(path.relative_to(ROOT)): checksum

                for path, checksum in (
                    EXPECTED_HASHES.items()
                )
            },

            "exported_artifacts": [

                artifact(PROFILE_PATH),

                artifact(TRAINING_LOCK)
            ]
        }

        save_json(

            MANIFEST_PATH,

            manifest
        )

        print("\n" + "=" * 72)

        print("11A4 | FINAL DISTILBERT REFITTING SUMMARY")

        print("=" * 72)

        print("Outer development folds         : 3")
        print("Training seeds                  : 3")
        print("Successful final refits         : 9")
        print("Serialized model bundles        : 9")
        print("Registered configurations       : 36")
        print("Registered target thresholds    : 1764")
        print("Training record slots           : 7719")

        print(

            "Optimizer updates               :",

            manifest["optimizer_updates"]
        )

        print(

            "Training minutes                :",

            f"{manifest['total_training_seconds'] / 60:.2f}"
        )

        print(

            "Total model storage GiB         :",

            f"{manifest['total_model_size_bytes'] / 1024**3:.3f}"
        )

        print("Synthetic reproduction          : 9/9 PASS")

        print(

            "Maximum reproduction difference :",

            f"{manifest['maximum_reproduction_difference']:.3e}"
        )

        print(

            "Validation checks                :",

            CHECKS
        )

        print("Failed validation checks         : 0")

        print("\nRESEARCH STATUS")
        print("All A06 planned fits completed   : 180/180")
        print("Final trained model bundles      : LOCKED")
        print("Final model threshold vectors    : LOCKED")
        print("Threshold reselection            : NO")
        print("Best seed selected               : NO")
        print("Outer test predictions generated : NO")
        print("Outer test outcomes accessed      : NO")
        print("Primary classifier selected       : NO")
        print("Frozen artifacts modified        : NO")

        print("\nTRAINING LOCK CHECKSUM")

        print(
            sha256(TRAINING_LOCK)
        )

        print("\nMANIFEST CHECKSUM")

        print(
            sha256(MANIFEST_PATH)
        )

        print("=" * 72)
        print("11A4 | DISTILBERT FINAL REFITTING COMPLETED")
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
        "--job-id",
        type=str
    )

    parser.add_argument(
        "--staging-dir",
        type=Path
    )

    parser.add_argument(

        "--micro-batch-size",

        choices=[1, 2],

        type=int,

        default=2
    )

    parser.add_argument(

        "--max-new-fits",

        type=int,

        default=None
    )

    args = parser.parse_args()

    if args.worker:

        selected, register = load_registers()

        jobs = {

            job["job_id"]: job

            for job in build_jobs(selected)
        }

        require(

            "Registered final training job",

            args.job_id in jobs
        )

        require(

            "Valid worker staging directory",

            args.staging_dir is not None

            and args.staging_dir.is_dir()
        )

        sys.exit(

            worker(

                jobs[args.job_id],

                register,

                args.staging_dir,

                args.micro_batch_size
            )
        )

    require(

        "Valid optional job limit",

        args.max_new_fits is None

        or args.max_new_fits >= 0
    )

    controller(
        args.max_new_fits
    )
