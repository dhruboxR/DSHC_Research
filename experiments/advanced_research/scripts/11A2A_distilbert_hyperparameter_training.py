import os
import sys
import json
import fcntl
import math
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
# 11A2A | CONFIGURATION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
ADV = ROOT / "experiments/advanced_research"

SCRIPTS = ADV / "scripts"
VALIDATED = ADV / "outputs/validated"
TABLES = ADV / "outputs/tables"

JOB_DIR = (
    ADV
    / "outputs/predictions/A06/tuning/11A2A_jobs"
)

ENGINE_PATH = (
    SCRIPTS
    / "10E_transformer_training_engine.py"
)

ENGINE_MANIFEST = (
    VALIDATED
    / "10E_transformer_training_engine_manifest.json"
)

PILOT_LOCK = (
    VALIDATED
    / "11A1_A06_pilot_prediction_lock.json"
)

PILOT_MANIFEST = (
    VALIDATED
    / "11A1_distilbert_empirical_training_pilot_manifest.json"
)

MANIFEST_PATH = (
    VALIDATED
    / "11A2A_distilbert_hyperparameter_training_manifest.json"
)

TRAINING_LOCK = (
    VALIDATED
    / "11A2A_distilbert_tuning_prediction_lock.json"
)

PROFILE_PATH = (
    TABLES
    / "11A2A_distilbert_training_profiles.csv"
)

ENGINE_HASH = (
    "f42f72be84835b63832a0ec7c6e4578349"
    "01da10277a60f9d5b0f12ee6430139"
)

EXPECTED_HASHES = {

    ENGINE_PATH: ENGINE_HASH,

    ENGINE_MANIFEST:

        "b34cec80d7bae4fafd8cf101e3eda7db5"
        "9b128c9fed6a5351a7b835d63fff377",

    PILOT_LOCK:

        "417a7aaa18ceb20f62427ca100448d62f"
        "98feef7f3293225b33df434c1594cd3",

    PILOT_MANIFEST:

        "3090ddfa352050a2a419bdd73b4dcb9bd"
        "44e57f8850683c4d1d7351fbf6b9b03"
}

CONFIGURATIONS = [

    ("C01", 1e-5, "UNWEIGHTED"),

    ("C02", 1e-5,
     "CLIPPED_NEGATIVE_TO_POSITIVE_RATIO"),

    ("C03", 2e-5, "UNWEIGHTED"),

    ("C04", 2e-5,
     "CLIPPED_NEGATIVE_TO_POSITIVE_RATIO")
]

FOLDS = [1, 2, 3]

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


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_json(path, data):

    with path.open(
        "x",
        encoding="utf-8"
    ) as stream:

        json.dump(
            data,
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


def verify_inputs():

    for path, expected in EXPECTED_HASHES.items():

        verify(path, expected)


# ============================================================
# REGISTER ALL 144 PLANNED FITS
# ============================================================

def build_jobs():

    jobs = []

    for outer in FOLDS:

        for crossfit in [1, 2, 3, None]:

            scope = (

                "final_refit_tuning"

                if crossfit is None

                else "nested_tuning"
            )

            scope_name = (

                "FINAL"

                if crossfit is None

                else f"CF{crossfit}"
            )

            for tuning in FOLDS:

                for config_id, rate, weighting in CONFIGURATIONS:

                    job_id = (

                        f"O{outer}_{scope_name}_"
                        f"T{tuning}_{config_id}"
                    )

                    jobs.append({

                        "job_id": job_id,

                        "model_id": "A06",

                        "outer_fold": outer,

                        "crossfit_fold": crossfit,

                        "tuning_fold": tuning,

                        "stage": scope,

                        "configuration_id": config_id,

                        "learning_rate": rate,

                        "weighting": weighting,

                        "seed": 42
                    })

    require(
        "Exactly 144 scheduled tuning fits",
        len(jobs) == 144
    )

    require(

        "Unique tuning job identities",

        len({
            item["job_id"]
            for item in jobs
        }) == 144
    )

    return jobs


# ============================================================
# WORKER ENGINE IMPORT
# ============================================================

def load_engine():

    verify_inputs()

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

def worker(job, staging, micro_batch_size):

    import torch

    started = perf_counter()

    module = load_engine()

    engine = module.TransformerTrainingEngine(

        outer_fold=job["outer_fold"]
    )

    try:

        fitted = engine.fit(

            stage=job["stage"],

            learning_rate=job["learning_rate"],

            weighting=job["weighting"],

            seed=job["seed"],

            crossfit_fold=job["crossfit_fold"],

            tuning_fold=job["tuning_fold"],

            micro_batch_size=micro_batch_size
        )

        result = engine.predict_validation(
            fitted
        )

        diagnostics = fitted["diagnostics"]

        probabilities = np.asarray(

            result["probabilities"],

            dtype=np.float32
        )

        metadata = result["metadata"]

        statistics = fitted["statistics"]

        targets = fitted["target_columns"]

        require(

            "Complete probability matrix",

            probabilities.shape == (
                len(metadata),
                49
            )
        )

        require(

            "Valid probability range",

            np.isfinite(probabilities).all()

            and (

                (probabilities >= 0)

                & (probabilities <= 1)

            ).all()
        )

        require(

            "49 registered target names",

            len(targets) == 49
        )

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

        alignment["outer_fold"] = job["outer_fold"]

        alignment["crossfit_fold"] = job["crossfit_fold"]

        alignment["tuning_fold"] = job["tuning_fold"]

        alignment["role"] = (

            "refit_tuning_validation"

            if job["stage"] == "final_refit_tuning"

            else "tuning_validation"
        )

        with (
            staging / "probabilities.npz"
        ).open("xb") as stream:

            np.savez_compressed(

                stream,

                probabilities=probabilities,

                target_columns=np.asarray(
                    targets,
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

            staging / "alignment.csv",

            index=False,

            mode="x"
        )

        diagnostics.update({

            "validation_records": len(metadata),

            "worker_execution_seconds": (

                perf_counter() - started
            ),

            "end_to_end_peak_reserved_vram_gib": (

                torch.cuda.max_memory_reserved()

                / 1024 ** 3
            ),

            "worker_validation_checks": CHECKS,

            "engine_validation_checks": module.CHECKS,

            "validation_gold_exported": False,

            "threshold_selection_performed": False,

            "model_weights_saved": False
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
# PER-FIT ARTIFACT VALIDATION
# ============================================================

def validate_result(directory, job):

    diagnostics = read_json(

        directory / "diagnostics.json"
    )

    for key in [

        "model_id",

        "outer_fold",

        "crossfit_fold",

        "tuning_fold",

        "stage",

        "learning_rate",

        "weighting",

        "seed"
    ]:

        require(

            f"Job configuration alignment: {key}",

            diagnostics[key] == job[key]
        )

    metadata = pd.read_csv(

        directory / "alignment.csv",

        dtype=str,

        keep_default_na=False
    )

    with np.load(

        directory / "probabilities.npz",

        allow_pickle=False

    ) as data:

        probabilities = data["probabilities"]

        targets = data["target_columns"]

        trainable = data["trainable"]

        prevalence = data["training_prevalence"]

        require(

            "Complete target taxonomy",

            targets.shape == (49,)

            and len(set(targets.tolist())) == 49
        )

        require(

            "Prediction row alignment",

            probabilities.shape == (
                len(metadata),
                49
            )
        )

        require(

            "Valid prediction probabilities",

            np.isfinite(probabilities).all()

            and (

                (probabilities >= 0)

                & (probabilities <= 1)

            ).all()
        )

        require(

            "Training profile dimensions",

            trainable.shape == prevalence.shape == (49,)
        )

        constant = ~trainable.astype(bool)

        require(

            "Constant target fallback reproduction",

            np.all(

                probabilities[:, constant]

                == prevalence[constant]
            )
        )

    require(

        "Unique validation requirement IDs",

        metadata["requirementID"].is_unique
    )

    require(

        "Validation row index order",

        np.array_equal(

            metadata[
                "prediction_row_index"
            ].astype(int).to_numpy(),

            np.arange(len(metadata))
        )
    )

    require(

        "Validation population size",

        len(metadata) == diagnostics["validation_records"]
    )

    require(

        "Optimizer update reconciliation",

        diagnostics["optimizer_updates"]

        == 3 * math.ceil(

            diagnostics["training_records"] / 8
        )
    )

    require(

        "Completed three training epochs",

        len(diagnostics["epoch_profiles"]) == 3
    )

    require(

        "Finite epoch losses",

        all(

            np.isfinite(row["mean_loss"])

            for row in diagnostics["epoch_profiles"]
        )
    )

    require(

        "No exported gold labels",

        diagnostics["validation_gold_exported"] is False
    )

    require(

        "No saved tuning model weights",

        diagnostics["model_weights_saved"] is False
    )

    require(

        "No premature threshold selection",

        diagnostics["threshold_selection_performed"]
        is False
    )

    return diagnostics


# ============================================================
# PER-FIT LOCK
# ============================================================

def create_job_lock(
    directory,
    job,
    attempts,
    origin
):

    files = [

        {

            "filename": path.name,

            "sha256": sha256(path),

            "size_bytes": path.stat().st_size
        }

        for path in sorted(directory.iterdir())

        if path.is_file()
    ]

    document = {

        "job": job,

        "origin": origin,

        "engine_sha256": ENGINE_HASH,

        "controller_sha256": sha256(
            Path(__file__)
        ),

        "attempts": attempts,

        "artifacts": files
    }

    save_json(

        directory / "job_lock.json",

        document
    )


def verify_job(directory, job):

    lock = read_json(

        directory / "job_lock.json"
    )

    require(

        "Registered job identity",

        lock["job"] == job
    )

    require(

        "Original engine checksum",

        lock["engine_sha256"] == ENGINE_HASH
    )

    require(

        "Controller source consistency",

        lock["controller_sha256"]

        == sha256(Path(__file__))
    )

    for item in lock["artifacts"]:

        verify(

            directory / item["filename"],

            item["sha256"]
        )

    diagnostics = validate_result(
        directory,
        job
    )

    return lock, diagnostics


# ============================================================
# REUSE THE COMPLETED 11A1 PILOT
# ============================================================

def reuse_pilot(job, directory):

    pilot = read_json(PILOT_LOCK)

    for key in [

        "model_id",

        "outer_fold",

        "crossfit_fold",

        "tuning_fold",

        "stage",

        "learning_rate",

        "weighting",

        "seed"
    ]:

        require(

            f"Pilot configuration: {key}",

            pilot["configuration"][key] == job[key]
        )

    mapping = {

        "probabilities": "probabilities.npz",

        "alignment": "alignment.csv",

        "diagnostics": "diagnostics.json",

        "memory_attempts": "pilot_memory_attempts.csv"
    }

    for field, filename in mapping.items():

        record = pilot[field]

        source = ROOT / record["path"]

        verify(source, record["sha256"])

        shutil.copyfile(

            source,

            directory / filename
        )

    diagnostics = validate_result(
        directory,
        job
    )

    attempts = pd.read_csv(

        directory / "pilot_memory_attempts.csv"

    ).to_dict(orient="records")

    create_job_lock(

        directory,

        job,

        attempts,

        "REUSED_11A1_PILOT"
    )

    return diagnostics


# ============================================================
# EXECUTE ONE RESUMABLE TRAINING JOB
# ============================================================

def execute_job(job):

    destination = JOB_DIR / job["job_id"]

    require(

        "New job destination",

        not destination.exists()
    )

    staging = Path(

        tempfile.mkdtemp(

            prefix=".staging_",

            dir=JOB_DIR
        )
    )

    attempts = []

    try:

        if job["job_id"] == "O1_CF1_T1_C01":

            diagnostics = reuse_pilot(
                job,
                staging
            )

            origin = "REUSED_11A1_PILOT"

        else:

            diagnostics = None

            origin = "NEW_EMPIRICAL_FIT"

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

                        f"CUDA OOM | Micro-batch={micro}",

                        flush=True
                    )

                    for filename in [

                        "probabilities.npz",

                        "alignment.csv",

                        "diagnostics.json"
                    ]:

                        path = staging / filename

                        if path.exists():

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

                diagnostics = validate_result(

                    staging,

                    job
                )

                break

            require(

                "Successful approved training attempt",

                diagnostics is not None
            )

            create_job_lock(

                staging,

                job,

                attempts,

                origin
            )

        # Commit completed results as one directory.
        os.rename(
            staging,
            destination
        )

        return origin, diagnostics

    finally:

        if staging.exists():

            shutil.rmtree(staging)


# ============================================================
# CONTROLLER
# ============================================================

def controller(max_new_fits=None):

    started = perf_counter()

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 13 | ADVANCED DSHC RESEARCH")
    print("11A2A | DISTILBERT HYPERPARAMETER TRAINING")
    print("=" * 72)

    verify_inputs()

    print("\nApproved training engine: VERIFIED")
    print("Empirical pilot prediction lock: VERIFIED")

    JOB_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    TABLES.mkdir(
        parents=True,
        exist_ok=True
    )

    controller_lock = (

        JOB_DIR / ".controller.lock"
    )

    with controller_lock.open("a") as handle:

        fcntl.flock(

            handle,

            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        jobs = build_jobs()

        existing = []

        for job in jobs:

            directory = JOB_DIR / job["job_id"]

            if directory.exists():

                verify_job(
                    directory,
                    job
                )

                existing.append(job["job_id"])

        if MANIFEST_PATH.exists():

            manifest = read_json(MANIFEST_PATH)

            require(
                "Completed training job reconciliation",
                len(existing) == 144
            )

            require(
                "Existing training manifest identity",
                manifest["successful_tuning_fits"] == 144
            )

            verify(
                TRAINING_LOCK,
                manifest["training_lock_sha256"]
            )

            print("\nAll 144 tuning fits already completed.")
            return

        require(

            "New final training lock",

            not TRAINING_LOCK.exists()
        )

        require(

            "New final profile table",

            not PROFILE_PATH.exists()
        )

        print("Scheduled tuning fits: 144")

        print(
            "Verified completed jobs:",
            len(existing)
        )

        print(
            "Remaining jobs:",
            144 - len(existing)
        )

        print("\nStarting sequential transformer training")

        completed = len(existing)

        new_fits = 0

        for job in jobs:

            directory = JOB_DIR / job["job_id"]

            if directory.exists():

                continue

            is_pilot = (

                job["job_id"]
                == "O1_CF1_T1_C01"
            )

            if (

                not is_pilot

                and max_new_fits is not None

                and new_fits >= max_new_fits
            ):

                break

            origin, diagnostics = execute_job(job)

            completed += 1

            if origin == "NEW_EMPIRICAL_FIT":

                new_fits += 1

            print(

                f"[{completed:03d}/144] "

                f"{job['job_id']} | "

                f"Train={diagnostics['training_records']} | "

                f"Val={diagnostics['validation_records']} | "

                f"Loss={diagnostics['epoch_profiles'][-1]['mean_loss']:.5f} | "

                f"VRAM={diagnostics['peak_reserved_vram_gib']:.2f} GiB | "

                f"{diagnostics['execution_seconds']:.2f}s | "

                f"{origin}",

                flush=True
            )

        if completed != 144:

            print("\n" + "=" * 72)

            print("11A2A | PARTIAL TRAINING CHECKPOINT")

            print("=" * 72)

            print(f"Completed tuning jobs : {completed}")

            print(f"Remaining tuning jobs : {144 - completed}")

            print("Completed artifacts   : PRESERVED")

            print("Threshold selection   : NOT PERFORMED")

            print("Rerun to continue remaining fits.")

            return

        # ====================================================
        # FINAL COMPLETE-POPULATION VERIFICATION
        # ====================================================

        profiles = []

        registered_jobs = []

        for job in jobs:

            directory = JOB_DIR / job["job_id"]

            lock, diagnostics = verify_job(

                directory,

                job
            )

            profiles.append({

                **job,

                "origin": lock["origin"],

                "training_records": (

                    diagnostics["training_records"]
                ),

                "validation_records": (

                    diagnostics["validation_records"]
                ),

                "trainable_targets": (

                    diagnostics["trainable_targets"]
                ),

                "constant_targets": (

                    diagnostics["constant_targets"]
                ),

                "initial_epoch_loss": (

                    diagnostics[
                        "epoch_profiles"
                    ][0]["mean_loss"]
                ),

                "final_epoch_loss": (

                    diagnostics[
                        "epoch_profiles"
                    ][-1]["mean_loss"]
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

                "minimum_sampled_available_ram_gib": (

                    diagnostics[
                        "minimum_sampled_available_ram_gib"
                    ]
                ),

                "training_seconds": (

                    diagnostics["execution_seconds"]
                ),

                "worker_seconds": (

                    diagnostics["worker_execution_seconds"]
                )
            })

            registered_jobs.append({

                "job": job,

                "job_lock": artifact(

                    directory / "job_lock.json"
                ),

                "probabilities": artifact(

                    directory / "probabilities.npz"
                ),

                "alignment": artifact(

                    directory / "alignment.csv"
                )
            })

        frame = pd.DataFrame(profiles)

        reused = int(

            frame["origin"].eq(
                "REUSED_11A1_PILOT"
            ).sum()
        )

        new = int(

            frame["origin"].eq(
                "NEW_EMPIRICAL_FIT"
            ).sum()
        )

        require(

            "All planned fits reconciled",

            len(frame) == 144

            and reused == 1

            and new == 143
        )

        require(

            "All 36 partition contexts represented",

            len(

                frame.groupby(

                    [

                        "outer_fold",

                        "crossfit_fold",

                        "tuning_fold"

                    ],

                    dropna=False
                )

            ) == 36
        )

        with PROFILE_PATH.open(

            "x",

            encoding="utf-8"

        ) as stream:

            frame.to_csv(

                stream,

                index=False
            )

        save_json(

            TRAINING_LOCK,

            {

                "research_name": "DSHC",

                "phase": 13,

                "stage": "11A2A",

                "model_id": "A06",

                "analysis_role": "EXPLORATORY",

                "engine_sha256": ENGINE_HASH,

                "successful_tuning_fits": 144,

                "reused_pilot_fits": reused,

                "new_empirical_fits": new,

                "jobs": registered_jobs,

                "threshold_selection_performed": False
            }
        )

        manifest = {

            "research_name": "DSHC",

            "phase": 13,

            "stage": "11A2A",

            "analysis_role": "EXPLORATORY",

            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "script_sha256": sha256(
                Path(__file__)
            ),

            "model_id": "A06",

            "successful_tuning_fits": 144,

            "reused_pilot_fits": reused,

            "new_empirical_fits": new,

            "partition_contexts": 36,

            "hyperparameter_configurations": 4,

            "total_optimizer_updates": int(

                frame["optimizer_updates"].sum()
            ),

            "total_training_seconds": float(

                frame["training_seconds"].sum()
            ),

            "total_worker_seconds": float(

                frame["worker_seconds"].sum()
            ),

            "maximum_reserved_vram_gib": float(

                frame["peak_reserved_vram_gib"].max()
            ),

            "training_lock_sha256": sha256(
                TRAINING_LOCK
            ),

            "threshold_selection_performed": False,

            "model_selection_performed": False,

            "model_weights_saved": False,

            "validation_gold_exported": False,

            "outer_test_outcomes_accessed": False,

            "frozen_artifacts_modified": False,

            "controller_validation_checks": CHECKS,

            "failed_validation_checks": 0,

            "current_session_seconds": (

                perf_counter() - started
            ),

            "verified_inputs": {

                str(path.relative_to(ROOT)): expected

                for path, expected in EXPECTED_HASHES.items()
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

        print("11A2A | FINAL DISTILBERT TRAINING SUMMARY")

        print("=" * 72)

        print("Hyperparameter configurations : 4")
        print("Partition contexts            : 36")
        print("Successful tuning fits        : 144")
        print("Reused empirical pilot        : 1")
        print("New empirical fits            : 143")

        print(

            "Total optimizer updates       :",

            manifest["total_optimizer_updates"]
        )

        print(

            "Training minutes              :",

            f"{manifest['total_training_seconds'] / 60:.2f}"
        )

        print(

            "Worker minutes                :",

            f"{manifest['total_worker_seconds'] / 60:.2f}"
        )

        print(

            "Peak reserved VRAM GiB        :",

            f"{manifest['maximum_reserved_vram_gib']:.4f}"
        )

        print(

            "Successful fallback fits      :",

            int(
                frame["micro_batch_size"].eq(1).sum()
            )
        )

        print(

            "Validation checks             :",

            CHECKS
        )

        print("Failed validation checks      : 0")

        print("\nRESEARCH STATUS")
        print("A06 hyperparameter training    : COMPLETED")
        print("Tuning predictions             : LOCKED")
        print("Threshold optimization         : PENDING")
        print("Configuration selection        : PENDING")
        print("Tuning model weights saved     : NO")
        print("Outer test outcomes accessed   : NO")
        print("Frozen artifacts modified      : NO")

        print("\nTRAINING LOCK CHECKSUM")

        print(
            sha256(TRAINING_LOCK)
        )

        print("\nMANIFEST CHECKSUM")

        print(
            sha256(MANIFEST_PATH)
        )

        print("=" * 72)

        print("11A2A | DISTILBERT TRAINING COMPLETED")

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

        type=int,

        choices=[1, 2],

        default=2
    )

    parser.add_argument(

        "--max-new-fits",

        type=int,

        default=None
    )

    args = parser.parse_args()

    if args.worker:

        jobs = {

            job["job_id"]: job

            for job in build_jobs()
        }

        require(

            "Registered worker job",

            args.job_id in jobs
        )

        require(

            "Worker staging directory",

            args.staging_dir is not None

            and args.staging_dir.is_dir()
        )

        sys.exit(

            worker(

                jobs[args.job_id],

                args.staging_dir,

                args.micro_batch_size
            )
        )

    require(

        "Valid optional fit limit",

        args.max_new_fits is None

        or args.max_new_fits >= 0
    )

    controller(
        args.max_new_fits
    )
