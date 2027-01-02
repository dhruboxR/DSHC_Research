import os
import sys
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
# 11A3A | CONFIGURATION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
ADV = ROOT / "experiments/advanced_research"

SCRIPTS = ADV / "scripts"
VALIDATED = ADV / "outputs/validated"
TABLES = ADV / "outputs/tables"

JOB_DIR = (
    ADV
    / "outputs/predictions/A06/crossfit/11A3A_jobs"
)

ENGINE_PATH = (
    SCRIPTS
    / "10E_transformer_training_engine.py"
)

ENGINE_MANIFEST = (
    VALIDATED
    / "10E_transformer_training_engine_manifest.json"
)

SELECTION_LOCK = (
    VALIDATED
    / "11A2B_A06_configuration_selection_lock.json"
)

SELECTION_MANIFEST = (
    VALIDATED
    / "11A2B_distilbert_configuration_selection_manifest.json"
)

PREDICTION_LOCK = (
    VALIDATED
    / "11A3A_A06_crossfit_prediction_lock.json"
)

MANIFEST_PATH = (
    VALIDATED
    / "11A3A_distilbert_crossfitted_predictions_manifest.json"
)

PROFILE_PATH = (
    TABLES
    / "11A3A_A06_crossfit_training_profiles.csv"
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

    SELECTION_LOCK:
        "ecf24c9a4d6be9c5e53e5affac0cc595"
        "eaf874f6eca038a012854d700fafd781",

    SELECTION_MANIFEST:
        "895f1a1dba59a038667be3c174320921"
        "7178ba89d682340f19213df5c1b44b31"
}

SEEDS = [42, 123, 2026]

STRATEGIES = {

    "F05": "FIXED_0_5",

    "GT": "GLOBAL_TUNED",

    "LT": "LEVEL_SPECIFIC_TUNED",

    "PL": "REGULARIZED_PER_LABEL"
}

EXPECTED_COUNTS = {

    (1, 1): (600, 260),
    (1, 2): (555, 305),
    (1, 3): (565, 295),

    (2, 1): (646, 288),
    (2, 2): (662, 272),
    (2, 3): (560, 374),

    (3, 1): (532, 247),
    (3, 2): (479, 300),
    (3, 3): (547, 232)
}

CONFIGURATIONS = {

    "C01": (1e-5, "UNWEIGHTED"),

    "C02": (
        1e-5,
        "CLIPPED_NEGATIVE_TO_POSITIVE_RATIO"
    ),

    "C03": (2e-5, "UNWEIGHTED"),

    "C04": (
        2e-5,
        "CLIPPED_NEGATIVE_TO_POSITIVE_RATIO"
    )
}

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


def verify_artifact(record):

    path = ROOT / record["path"]

    verify(
        path,
        record["sha256"]
    )

    require(

        "Artifact size reproduced",

        path.stat().st_size
        == record["size_bytes"]
    )

    return path


# ============================================================
# LOAD APPROVED CONFIGURATION AND THRESHOLD REGISTERS
# ============================================================

def load_registers():

    for path, checksum in EXPECTED_HASHES.items():

        verify(path, checksum)

    lock = read_json(
        SELECTION_LOCK
    )

    manifest = read_json(
        SELECTION_MANIFEST
    )

    require(

        "Selection lock integrity",

        manifest["selection_lock_sha256"]

        == sha256(SELECTION_LOCK)
    )

    require(

        "Threshold reselection prohibited",

        lock["threshold_reselection_for_repeat_seeds"]
        is False
    )

    require(

        "Registered training seeds",

        lock["repeat_training_seeds"] == SEEDS
    )

    selected = pd.read_csv(

        verify_artifact(
            lock["selected_configurations"]
        )
    )

    thresholds = pd.read_csv(

        verify_artifact(
            lock["selected_thresholds"]
        )
    )

    require(
        "Selected configurations",
        len(selected) == 12
    )

    require(
        "Selected threshold records",
        len(thresholds) == 2352
    )

    return selected, thresholds


# ============================================================
# REGISTER ALL 27 CROSSFIT TRAINING JOBS
# ============================================================

def build_jobs(selected):

    jobs = []

    for outer, crossfit in EXPECTED_COUNTS:

        rows = selected.loc[

            selected["outer_fold"].eq(outer)

            & selected["crossfit_fold"].eq(crossfit)

            & selected["scope"].eq("nested_tuning")
        ]

        require(

            "Unique selected crossfit configuration",

            len(rows) == 1
        )

        row = rows.iloc[0]

        config_id = str(
            row["configuration_id"]
        )

        learning_rate = float(
            row["learning_rate"]
        )

        weighting = str(
            row["weighting"]
        )

        require(

            "Approved configuration identity",

            (learning_rate, weighting)

            == CONFIGURATIONS[config_id]
        )

        expected_fit, expected_holdout = (
            EXPECTED_COUNTS[
                (outer, crossfit)
            ]
        )

        for seed in SEEDS:

            jobs.append({

                "job_id": (
                    f"O{outer}_CF{crossfit}_S{seed}"
                ),

                "model_id": "A06",

                "outer_fold": outer,

                "crossfit_fold": crossfit,

                "stage": "crossfit",

                "configuration_id": config_id,

                "learning_rate": learning_rate,

                "weighting": weighting,

                "seed": seed,

                "expected_training_records": (
                    expected_fit
                ),

                "expected_holdout_records": (
                    expected_holdout
                )
            })

    require(

        "27 scheduled empirical fits",

        len(jobs) == 27
    )

    return jobs


# ============================================================
# RECOVER LOCKED SCOPE-SPECIFIC THRESHOLDS
# ============================================================

def get_thresholds(job, register):

    rows = register.loc[

        register["outer_fold"].eq(
            job["outer_fold"]
        )

        & register["crossfit_fold"].eq(
            job["crossfit_fold"]
        )

        & register["scope"].eq(
            "nested_tuning"
        )
    ]

    require(

        "Four complete threshold vectors",

        len(rows) == 196
    )

    require(

        "Selected configuration alignment",

        rows["configuration_id"].eq(
            job["configuration_id"]
        ).all()
    )

    require(

        "Original threshold selection seed",

        rows["selection_seed"].eq(42).all()
    )

    target_names = None

    trainable = None

    vectors = []

    for name, strategy in STRATEGIES.items():

        subset = rows.loc[

            rows["strategy"].eq(strategy)

        ].sort_values(
            "target_index"
        )

        require(

            "Complete threshold target indices",

            subset["target_index"].tolist()

            == list(range(49))
        )

        names = subset[
            "target"
        ].astype(str).tolist()

        mask = subset[

            "trainable"

        ].astype(str).str.lower().eq(
            "true"
        ).to_numpy()

        vector = subset[
            "threshold"
        ].to_numpy(dtype=float)

        require(

            "Valid threshold bounds",

            np.isfinite(vector).all()

            and (

                (vector > 0)

                & (vector < 1)

            ).all()
        )

        if target_names is None:

            target_names = names

            trainable = mask

        else:

            require(

                "Consistent target order",

                target_names == names
            )

            require(

                "Consistent trainability register",

                np.array_equal(
                    trainable,
                    mask
                )
            )

        vectors.append(vector)

    return (

        target_names,

        trainable,

        np.stack(vectors)
    )


# ============================================================
# VERIFIED TRAINING ENGINE IMPORT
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
# ISOLATED CROSSFIT TRAINING WORKER
# ============================================================

def worker(
    job,
    threshold_register,
    staging,
    micro_batch_size
):

    import torch

    started = perf_counter()

    module = load_engine()

    engine = module.TransformerTrainingEngine(

        outer_fold=job["outer_fold"]
    )

    targets, trainable, thresholds = (
        get_thresholds(
            job,
            threshold_register
        )
    )

    try:

        fitted = engine.fit(

            stage="crossfit",

            learning_rate=job["learning_rate"],

            weighting=job["weighting"],

            seed=job["seed"],

            crossfit_fold=job["crossfit_fold"],

            micro_batch_size=micro_batch_size
        )

        diagnostics = fitted["diagnostics"]

        require(

            "Registered training population",

            diagnostics["training_records"]

            == job["expected_training_records"]
        )

        require(

            "Original target taxonomy",

            fitted["target_columns"]

            == targets
        )

        statistics = fitted["statistics"]

        require(

            "Locked scope trainability",

            np.array_equal(

                statistics["trainable"],

                trainable
            )
        )

        # Uses the guarded text-only holdout interface.
        result = engine.predict_holdout(
            fitted
        )

        require(

            "No holdout labels returned",

            "gold" not in result

            and "targets" not in result
        )

        metadata = result[
            "metadata"
        ].reset_index(drop=True)

        probabilities = np.asarray(

            result["probabilities"],

            dtype=np.float32
        )

        require(

            "Expected holdout probability dimensions",

            probabilities.shape == (

                job["expected_holdout_records"],

                49
            )
        )

        # Apply all four preselected threshold vectors.
        predictions = (

            probabilities[None, :, :]

            >= thresholds[:, None, :]

        ).astype(np.uint8)

        alignment = metadata[[

            "requirementID",

            "projectID",

            "leakage_group"

        ]].copy()

        alignment.insert(

            0,

            "prediction_row_index",

            np.arange(len(alignment))
        )

        alignment["outer_fold"] = (
            job["outer_fold"]
        )

        alignment["crossfit_fold"] = (
            job["crossfit_fold"]
        )

        alignment["seed"] = job["seed"]

        alignment["role"] = "development_oof"

        with (

            staging / "predictions.npz"

        ).open("xb") as stream:

            np.savez_compressed(

                stream,

                probabilities=probabilities,

                predictions=predictions,

                thresholds=thresholds,

                strategies=np.asarray(

                    list(STRATEGIES),

                    dtype=str
                ),

                target_columns=np.asarray(

                    targets,

                    dtype=str
                ),

                trainable=trainable,

                training_prevalence=(

                    statistics["prevalence"]
                )
            )

        alignment.to_csv(

            staging / "alignment.csv",

            index=False,

            mode="x"
        )

        diagnostics.update({

            "configuration_id": (
                job["configuration_id"]
            ),

            "holdout_records": len(metadata),

            "threshold_selection_seed": 42,

            "thresholds_reselected": False,

            "holdout_gold_loaded": False,

            "model_weights_saved": False,

            "worker_execution_seconds": (

                perf_counter() - started
            ),

            "engine_validation_checks": module.CHECKS,

            "worker_validation_checks": CHECKS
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
# VALIDATE COMPLETED CROSSFIT PREDICTIONS
# ============================================================

def validate_job(
    directory,
    job,
    threshold_register
):

    diagnostics = read_json(

        directory / "diagnostics.json"
    )

    for field in [

        "model_id",

        "outer_fold",

        "crossfit_fold",

        "stage",

        "learning_rate",

        "weighting",

        "seed",

        "configuration_id"
    ]:

        require(

            f"Job identity: {field}",

            diagnostics[field] == job[field]
        )

    targets, trainable, thresholds = (
        get_thresholds(
            job,
            threshold_register
        )
    )

    metadata = pd.read_csv(

        directory / "alignment.csv",

        dtype=str,

        keep_default_na=False
    )

    records = job[
        "expected_holdout_records"
    ]

    require(

        "Holdout population alignment",

        len(metadata)

        == diagnostics["holdout_records"]

        == records
    )

    require(

        "Unique holdout requirement IDs",

        metadata["requirementID"].is_unique
    )

    require(

        "Complete prediction row order",

        np.array_equal(

            metadata[
                "prediction_row_index"
            ].astype(int).to_numpy(),

            np.arange(records)
        )
    )

    with np.load(

        directory / "predictions.npz",

        allow_pickle=False

    ) as archive:

        probabilities = archive[
            "probabilities"
        ]

        predictions = archive[
            "predictions"
        ]

        require(

            "Original target order",

            archive["target_columns"].tolist()

            == targets
        )

        require(

            "Original threshold strategy order",

            archive["strategies"].tolist()

            == list(STRATEGIES)
        )

        require(

            "Locked thresholds reproduced",

            np.array_equal(

                archive["thresholds"],

                thresholds
            )
        )

        require(

            "Locked trainability reproduced",

            np.array_equal(

                archive["trainable"],

                trainable
            )
        )

        require(

            "Probability dimensions",

            probabilities.shape == (
                records, 49
            )
        )

        require(

            "Binary prediction dimensions",

            predictions.shape

            == (4, records, 49)
        )

        require(

            "Finite valid probabilities",

            np.isfinite(probabilities).all()

            and (

                (probabilities >= 0)

                & (probabilities <= 1)

            ).all()
        )

        require(

            "Threshold application reproduced",

            np.array_equal(

                predictions,

                (

                    probabilities[None, :, :]

                    >= thresholds[:, None, :]

                ).astype(np.uint8)
            )
        )

        require(

            "Constant probabilities reproduced",

            np.all(

                probabilities[:, ~trainable]

                == archive[
                    "training_prevalence"
                ][~trainable]
            )
        )

    require(

        "Expected training population",

        diagnostics["training_records"]

        == job["expected_training_records"]
    )

    require(

        "Expected optimizer updates",

        diagnostics["optimizer_updates"]

        == 3 * math.ceil(

            job["expected_training_records"] / 8
        )
    )

    require(

        "Three completed epochs",

        len(diagnostics["epoch_profiles"]) == 3
    )

    require(

        "Finite training loss",

        all(

            np.isfinite(item["mean_loss"])

            for item in diagnostics["epoch_profiles"]
        )
    )

    require(

        "No repeat-seed threshold selection",

        diagnostics["thresholds_reselected"]
        is False
    )

    require(

        "No holdout gold access during prediction",

        diagnostics["holdout_gold_loaded"]
        is False
    )

    return diagnostics


# ============================================================
# RESUMABLE INDIVIDUAL JOB LOCKS
# ============================================================

def verify_job_lock(
    directory,
    job,
    register
):

    lock = read_json(

        directory / "job_lock.json"
    )

    require(
        "Original job context",
        lock["job"] == job
    )

    require(

        "Original engine source",

        lock["engine_sha256"] == ENGINE_HASH
    )

    require(

        "Original selection lock",

        lock["selection_lock_sha256"]

        == sha256(SELECTION_LOCK)
    )

    require(

        "Controller implementation unchanged",

        lock["controller_sha256"]

        == sha256(Path(__file__))
    )

    for record in lock["artifacts"]:

        path = directory / record["filename"]

        verify(
            path,
            record["sha256"]
        )

        require(

            "Artifact size",

            path.stat().st_size

            == record["size_bytes"]
        )

    return validate_job(

        directory,

        job,

        register
    )


def execute_job(job, register):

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

                    f"CUDA OOM | Micro-batch={micro}",

                    flush=True
                )

                for filename in [

                    "predictions.npz",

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

            diagnostics = validate_job(

                staging,

                job,

                register
            )

            break

        require(

            "Successful approved training attempt",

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

            staging / "job_lock.json",

            {

                "job": job,

                "engine_sha256": ENGINE_HASH,

                "selection_lock_sha256": (

                    sha256(SELECTION_LOCK)
                ),

                "controller_sha256": (

                    sha256(Path(__file__))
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
# MAIN CONTROLLER
# ============================================================

def controller(max_new_fits=None):

    started = perf_counter()

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 13 | ADVANCED DSHC RESEARCH")
    print("11A3A | DISTILBERT CROSSFITTED PREDICTIONS")
    print("=" * 72)

    selected, register = load_registers()

    jobs = build_jobs(selected)

    print("\nSelected configuration lock: VERIFIED")
    print("Selected threshold register: VERIFIED")
    print("Threshold reselection: PROHIBITED")

    JOB_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    TABLES.mkdir(
        parents=True,
        exist_ok=True
    )

    with (

        JOB_DIR / ".controller.lock"

    ).open("a") as handle:

        fcntl.flock(

            handle,

            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        finished = 0

        for job in jobs:

            directory = JOB_DIR / job["job_id"]

            if directory.exists():

                verify_job_lock(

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

                "Complete existing prediction population",

                finished == 27
            )

            verify(

                PREDICTION_LOCK,

                previous[
                    "prediction_lock_sha256"
                ]
            )

            print(
                "\nAll 27 crossfit fits already completed."
            )

            return

        for path in [

            PREDICTION_LOCK,

            PROFILE_PATH
        ]:

            require(

                f"New final artifact: {path.name}",

                not path.exists()
            )

        print("Scheduled crossfit fits: 27")

        print("Verified completed jobs:", finished)

        new_fits = 0

        print("\nStarting sequential crossfit training")

        for job in jobs:

            directory = JOB_DIR / job["job_id"]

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

                f"[{finished:02d}/27] "

                f"{job['job_id']} | "

                f"{job['configuration_id']} | "

                f"Fit={diagnostics['training_records']} | "

                f"OOF={diagnostics['holdout_records']} | "

                f"Loss={diagnostics['epoch_profiles'][-1]['mean_loss']:.5f} | "

                f"{diagnostics['execution_seconds']:.2f}s | PASS",

                flush=True
            )

        if finished != 27:

            print("\n11A3A | PARTIAL CHECKPOINT")

            print("Completed jobs:", finished)

            print("Remaining jobs:", 27 - finished)

            print("Completed artifacts: PRESERVED")

            print("Outcome evaluation: NOT PERFORMED")

            return

        # ====================================================
        # FINAL POPULATION RECONCILIATION
        # ====================================================

        profiles = []

        registered_jobs = []

        fold_ids = {}

        for job in jobs:

            directory = JOB_DIR / job["job_id"]

            diagnostics = verify_job_lock(

                directory,

                job,

                register
            )

            alignment = pd.read_csv(

                directory / "alignment.csv",

                dtype=str,

                keep_default_na=False
            )

            key = (

                job["outer_fold"],

                job["crossfit_fold"]
            )

            ids = alignment[

                "requirementID"

            ].tolist()

            if key not in fold_ids:

                fold_ids[key] = ids

            else:

                require(

                    "Cross-seed holdout alignment",

                    fold_ids[key] == ids
                )

            profiles.append({

                **job,

                "training_records": (

                    diagnostics["training_records"]
                ),

                "holdout_records": (

                    diagnostics["holdout_records"]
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

                "final_epoch_loss": (

                    diagnostics[
                        "epoch_profiles"
                    ][-1]["mean_loss"]
                )
            })

            registered_jobs.append({

                "job": job,

                "job_lock": artifact(

                    directory / "job_lock.json"
                ),

                "predictions": artifact(

                    directory / "predictions.npz"
                ),

                "alignment": artifact(

                    directory / "alignment.csv"
                )
            })

        for outer, expected in [

            (1, 860),

            (2, 934),

            (3, 779)
        ]:

            combined = [

                identifier

                for crossfit in [1, 2, 3]

                for identifier in fold_ids[
                    (outer, crossfit)
                ]
            ]

            require(

                "Complete nonoverlapping outer OOF population",

                len(combined)

                == len(set(combined))

                == expected
            )

        frame = pd.DataFrame(
            profiles
        )

        slots = int(

            frame["holdout_records"].sum()
        )

        require(
            "Complete 27-fit population",
            len(frame) == 27
        )

        require(
            "Complete three-seed prediction slots",
            slots == 7719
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

            "stage": "11A3A",

            "model_id": "A06",

            "analysis_role": "EXPLORATORY",

            "training_seeds": SEEDS,

            "threshold_selection_seed": 42,

            "strategies": STRATEGIES,

            "crossfit_fits": 27,

            "prediction_slots": slots,

            "threshold_specific_prediction_records": (
                slots * 4
            ),

            "source_selection_lock_sha256": (

                sha256(SELECTION_LOCK)
            ),

            "threshold_reselection_performed": False,

            "holdout_gold_loaded": False,

            "outcome_evaluation_performed": False,

            "jobs": registered_jobs
        }

        save_json(

            PREDICTION_LOCK,

            lock
        )

        manifest = {

            "research_name": "DSHC",

            "phase": 13,

            "stage": "11A3A",

            "model_id": "A06",

            "analysis_role": "EXPLORATORY",

            "script_sha256": sha256(
                Path(__file__)
            ),

            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "successful_crossfit_fits": 27,

            "training_seeds": SEEDS,

            "prediction_slots": slots,

            "threshold_specific_prediction_records": (
                slots * 4
            ),

            "total_A06_fits_completed": 171,

            "remaining_A06_final_refits": 9,

            "optimizer_updates": int(

                frame["optimizer_updates"].sum()
            ),

            "total_training_seconds": float(

                frame["training_seconds"].sum()
            ),

            "maximum_reserved_vram_gib": float(

                frame["peak_reserved_vram_gib"].max()
            ),

            "prediction_lock_sha256": (

                sha256(PREDICTION_LOCK)
            ),

            "holdout_gold_loaded": False,

            "outcome_evaluation_performed": False,

            "threshold_reselection_performed": False,

            "model_weights_saved": False,

            "outer_test_outcomes_accessed": False,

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

                artifact(PREDICTION_LOCK)
            ]
        }

        save_json(

            MANIFEST_PATH,

            manifest
        )

        print("\n" + "=" * 72)
        print("11A3A | FINAL CROSSFIT PREDICTION SUMMARY")
        print("=" * 72)

        print("Crossfit configurations        : 9")
        print("Stochastic training seeds      : 3")
        print("Successful crossfit fits       : 27")
        print("Development OOF slots per seed : 2573")
        print("Total prediction slots         : 7719")
        print("Threshold strategies           : 4")
        print("Threshold-specific records     : 30876")

        print(

            "Optimizer updates              :",

            manifest["optimizer_updates"]
        )

        print(

            "Training minutes               :",

            f"{manifest['total_training_seconds'] / 60:.2f}"
        )

        print(

            "Peak reserved VRAM GiB         :",

            f"{manifest['maximum_reserved_vram_gib']:.4f}"
        )

        print(

            "Validation checks              :",

            CHECKS
        )

        print("Failed validation checks       : 0")

        print("\nRESEARCH STATUS")
        print("Three-seed crossfit training   : COMPLETED")
        print("Development OOF predictions    : LOCKED")
        print("Threshold reselection          : NO")
        print("Crossfit holdout gold loaded   : NO")
        print("Outcome evaluation             : PENDING")
        print("Outer test outcomes accessed   : NO")
        print("Frozen artifacts modified      : NO")
        print("A06 planned fits completed     : 171/180")

        print("\nPREDICTION LOCK CHECKSUM")

        print(
            sha256(PREDICTION_LOCK)
        )

        print("\nMANIFEST CHECKSUM")

        print(
            sha256(MANIFEST_PATH)
        )

        print("=" * 72)
        print("11A3A | CROSSFITTED PREDICTIONS COMPLETED")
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

        selected, register = load_registers()

        jobs = {

            item["job_id"]: item

            for item in build_jobs(selected)
        }

        require(

            "Registered worker job",

            args.job_id in jobs
        )

        require(

            "Valid staging directory",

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

        "Valid optional fit limit",

        args.max_new_fits is None

        or args.max_new_fits >= 0
    )

    controller(
        args.max_new_fits
    )
