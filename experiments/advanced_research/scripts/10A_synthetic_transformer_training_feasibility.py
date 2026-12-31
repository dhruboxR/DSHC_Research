from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

import argparse
import gc
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import tempfile

import pandas as pd


# ============================================================
# DSHC RESEARCH
# PHASE 13 | ADVANCED DSHC RESEARCH
# 10A | SYNTHETIC TRANSFORMER TRAINING FEASIBILITY
# ============================================================

ROOT = Path(__file__).resolve().parents[3]
ADV = ROOT / "experiments/advanced_research"

V = ADV / "outputs/validated"
T = ADV / "outputs/tables"

MODELS = {
    "DISTILBERT": "A06",
    "BERT": "A07",
    "ROBERTA": "A08"
}

CACHE = Path.home() / ".cache/huggingface/hub"

PROFILE_TABLE = (
    T / "10A_synthetic_transformer_training_profiles.csv"
)

ATTEMPT_TABLE = (
    T / "10A_transformer_memory_attempts.csv"
)

MANIFEST = (
    V / "10A_synthetic_transformer_training_feasibility_manifest.json"
)

CHECKS = []
VERIFIED = {}

PROTOCOL_HASHES = {

    "07C":
        "734a2d7e4b199c92492858e4878ad8813"
        "85e0f284d9eb526ce18769a77a13399",

    "07D":
        "d4c37d4e2288d3949e74c803d7a12b8f"
        "fef85a2ca5fd267b66303ace48c9e01a"
}

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"


# ============================================================
# VALIDATION UTILITIES
# ============================================================

def require(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed
    })

    if not passed:
        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def verify(path, expected):

    path = Path(path)

    require(
        f"Artifact available: {path.name}",
        path.is_file()
    )

    actual = sha256(path)

    require(
        f"Artifact integrity: {path.name}",
        actual == expected
    )

    VERIFIED[str(path.absolute())] = actual

    return path


def read_json(path):

    with Path(path).open(
        encoding="utf-8"
    ) as file:

        return json.load(file)


def save_json(path, document):

    with Path(path).open(
        "x",
        encoding="utf-8"
    ) as file:

        json.dump(
            document,
            file,
            indent=2,
            allow_nan=False
        )


def artifact(path):

    return {

        "path": str(
            Path(path).resolve().relative_to(ROOT)
        ),

        "sha256": sha256(path),

        "size_bytes": Path(path).stat().st_size
    }


def memory_available_gib():

    with open("/proc/meminfo") as file:

        for line in file:

            if line.startswith("MemAvailable:"):

                return (
                    int(line.split()[1])
                    / 1024**2
                )

    raise RuntimeError(
        "System RAM information unavailable"
    )


# ============================================================
# APPROVED SYNTHETIC-ONLY PROTOCOL
# ============================================================

def load_protocols():

    documents = {}

    for stage, expected in PROTOCOL_HASHES.items():

        matches = [

            path

            for path in (
                ADV / "configs"
            ).glob(f"{stage}*.json")

            if sha256(path) == expected
        ]

        require(
            f"Unique approved protocol: {stage}",
            len(matches) == 1
        )

        path = verify(
            matches[0],
            expected
        )

        documents[stage] = read_json(path)

    protocol = documents["07C"]

    transformer = protocol["transformers"]

    require(
        "Empirical transformer training not authorized",
        transformer["training_authorized"] is False
    )

    require(
        "Synthetic training pilot required",
        transformer[
            "synthetic_training_memory_pilot_required"
        ] is True
    )

    require(
        "Registered execution order",
        transformer["execution_order"]
        == list(MODELS)
    )

    require(
        "Original taxonomy dimensions",
        transformer["targets"]
        == {
            "parent": 9,
            "child": 40,
            "total": 49
        }
    )

    require(
        "Registered classification loss",
        transformer["loss"]
        == "MASKED_BINARY_CROSS_ENTROPY_WITH_LOGITS"
    )

    require(
        "Constant-target exclusion",
        transformer[
            "constant_targets_excluded_from_loss"
        ] is True
    )

    require(
        "Registered optimizer",
        transformer["optimizer"] == "AdamW"
    )

    require(
        "Registered precision",
        transformer["mixed_precision"] == "BF16"
    )

    require(
        "Registered gradient checkpointing",
        transformer["gradient_checkpointing"] is True
    )

    require(
        "Initial effective batch size",
        transformer["initial_micro_batch_size"]
        * transformer["initial_gradient_accumulation"]
        == transformer["effective_batch_size"]
        == 8
    )

    require(
        "Checkpoint downloads prohibited",
        protocol["resource_constraints"][
            "checkpoint_downloads"
        ] is False
    )

    require(
        "Sequential transformer execution",
        protocol["resource_constraints"][
            "training_models_sequentially"
        ] is True
    )

    return protocol


# ============================================================
# REGISTERED LOCAL CHECKPOINTS
# ============================================================

def verify_checkpoint(protocol, family):

    registered = protocol["checkpoints"][family]

    repository = registered["repository"]

    revision = registered["revision"]

    snapshot = (
        CACHE
        / f"models--{repository.replace('/', '--')}"
        / "snapshots"
        / revision
    )

    require(
        f"{family}: local snapshot available",
        snapshot.is_dir()
    )

    inventory = registered["file_inventory"]

    require(
        f"{family}: checkpoint inventory nonempty",
        len(inventory) > 0
    )

    for entry in inventory:

        path = snapshot / entry["path"]

        verify(
            path,
            entry["sha256"]
        )

        require(
            f"Checkpoint file size: {entry['path']}",
            path.stat().st_size
            == entry["size_bytes"]
        )

    return snapshot, revision, len(inventory)


# ============================================================
# SYNTHETIC TRAINING WORKER
# ============================================================

def run_worker(family, micro_batch):

    started = perf_counter()

    protocol = load_protocols()

    settings = protocol["transformers"]

    snapshot, revision, file_count = (
        verify_checkpoint(
            protocol,
            family
        )
    )

    import numpy as np
    import torch

    from torch import nn

    from transformers import (
        AutoModel,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
        set_seed
    )

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

    seed = int(
        settings["hyperparameter_selection_seed"]
    )

    set_seed(seed)

    require(
        "CUDA available",
        torch.cuda.is_available()
    )

    require(
        "BF16 precision supported",
        torch.cuda.is_bf16_supported()
    )

    device = torch.device("cuda:0")

    sequence_length = int(
        settings["initial_maximum_sequence_length"]
    )

    effective_batch = int(
        settings["effective_batch_size"]
    )

    require(
        "Approved synthetic micro-batch",
        micro_batch in [
            settings["initial_micro_batch_size"],
            settings["memory_fallback"]["micro_batch_size"]
        ]
    )

    accumulation = effective_batch // micro_batch

    require(
        "Effective batch preservation",
        micro_batch * accumulation == effective_batch
    )

    free_before, total_vram = torch.cuda.mem_get_info()

    torch.cuda.reset_peak_memory_stats(device)

    initial_ram = memory_available_gib()

    minimum_ram = initial_ram

    print(
        f"\n{family} | "
        f"Micro-batch={micro_batch} | "
        f"Accumulation={accumulation}",
        flush=True
    )

    print(
        f"Initial free VRAM: "
        f"{free_before / 1024**3:.3f} GiB",
        flush=True
    )


    # ========================================================
    # SYNTHETIC INPUT GENERATION
    # ========================================================

    synthetic_texts = [

        (
            f"Synthetic requirement number {index}. "
            "The demonstration service shall process "
            "an artificial request and return a test response. "
        ) * 24

        for index in range(16)
    ]

    tokenizer = AutoTokenizer.from_pretrained(
        str(snapshot),
        local_files_only=True,
        trust_remote_code=False
    )

    encoded = tokenizer(

        synthetic_texts,

        padding="max_length",

        truncation=True,

        max_length=sequence_length,

        return_tensors="pt"
    )

    require(
        "Synthetic sequence dimensions",
        encoded["input_ids"].shape
        == (16, sequence_length)
    )

    require(
        "Full synthetic attention length",
        encoded["attention_mask"].sum(
            dim=1
        ).eq(sequence_length).all().item()
    )

    rng = np.random.default_rng(seed)

    target_array = rng.integers(
        0,
        2,
        size=(16, 49)
    ).astype(np.float32)

    # Deliberately create two constant targets.
    target_array[:, 0] = 0
    target_array[:, 1] = 1

    # Guarantee both classes for all remaining targets.
    target_array[0, 2:] = 0
    target_array[1, 2:] = 1

    target_tensor = torch.tensor(
        target_array,
        dtype=torch.float32
    )

    positives = target_tensor.sum(dim=0)

    negatives = len(target_tensor) - positives

    active_mask = (
        (positives > 0)
        & (negatives > 0)
    )

    require(
        "Synthetic trainable target count",
        int(active_mask.sum().item()) == 47
    )

    lower, upper = settings[
        "positive_weight_clip"
    ]

    weighted_ratios = (
        negatives[active_mask]
        / positives[active_mask]
    ).clamp(
        min=float(lower),
        max=float(upper)
    ).to(device)

    active_mask = active_mask.to(device)


    # ========================================================
    # SHARED ENCODER AND 49-OUTPUT CLASSIFICATION HEAD
    # ========================================================

    kwargs = {
        "local_files_only": True,
        "trust_remote_code": False
    }

    if family in ["BERT", "ROBERTA"]:

        kwargs["add_pooling_layer"] = False

    encoder = AutoModel.from_pretrained(
        str(snapshot),
        **kwargs
    )

    encoder.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        }
    )

    if hasattr(encoder.config, "use_cache"):

        encoder.config.use_cache = False

    require(
        "Gradient checkpointing activated",
        encoder.is_gradient_checkpointing
    )

    hidden_size = getattr(
        encoder.config,
        "hidden_size",
        getattr(
            encoder.config,
            "dim",
            None
        )
    )

    require(
        "Registered encoder hidden dimensions",
        hidden_size == 768
    )


    class SyntheticClassifier(nn.Module):

        def __init__(self, base_encoder):

            super().__init__()

            self.encoder = base_encoder

            self.classifier = nn.Linear(
                hidden_size,
                49
            )

        def forward(self, **inputs):

            hidden = self.encoder(
                **inputs
            ).last_hidden_state

            # First-token pooling for the synthetic pilot.
            return self.classifier(
                hidden[:, 0, :]
            )


    model = SyntheticClassifier(encoder).to(device)

    model.train()

    encoder_parameters = sum(

        parameter.numel()

        for parameter in model.encoder.parameters()
    )

    trainable_encoder_parameters = sum(

        parameter.numel()

        for parameter in model.encoder.parameters()

        if parameter.requires_grad
    )

    require(
        "End-to-end encoder trainability",
        encoder_parameters
        == trainable_encoder_parameters
    )

    monitored_name, monitored_parameter = next(

        (name, parameter)

        for name, parameter in model.encoder.named_parameters()

        if parameter.requires_grad
        and parameter.ndim == 1
        and name.endswith("weight")
    )

    encoder_before = (
        monitored_parameter.detach().cpu().clone()
    )

    head_before = (
        model.classifier.weight.detach().cpu().clone()
    )

    minimum_ram = min(
        minimum_ram,
        memory_available_gib()
    )


    # ========================================================
    # APPROVED OPTIMIZER AND SYNTHETIC SCHEDULE
    # ========================================================

    learning_rate = max(
        settings["learning_rates"]
    )

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=learning_rate,

        weight_decay=settings["weight_decay"],

        foreach=False
    )

    epochs = int(
        settings["epochs"]
    )

    steps_per_epoch = (
        len(target_tensor) // effective_batch
    )

    planned_steps = epochs * steps_per_epoch

    warmup_steps = math.ceil(

        planned_steps
        * settings["warmup_fraction"]
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=planned_steps
    )

    optimizer.zero_grad(
        set_to_none=True
    )

    optimizer_steps = 0

    micro_steps = 0

    weighted_steps = 0

    unweighted_steps = 0

    finite_losses = []

    gradient_norms = []

    monitored_gradient_detected = False

    maximum_gradient_norm = float(
        settings["maximum_gradient_norm"]
    )


    # ========================================================
    # SYNTHETIC FORWARD / BACKWARD / OPTIMIZER TEST
    # ========================================================

    print(
        f"{family} | "
        f"Parameters={encoder_parameters} | "
        f"Synthetic updates={planned_steps}",
        flush=True
    )

    for epoch in range(epochs):

        epoch_losses = []

        for start in range(
            0,
            len(target_tensor),
            micro_batch
        ):

            stop = start + micro_batch

            inputs = {

                name: tensor[start:stop].to(device)

                for name, tensor in encoded.items()
            }

            gold = target_tensor[
                start:stop
            ].to(device)

            # Both approved loss paths are exercised.
            weighted = optimizer_steps % 2 == 1

            pos_weight = (
                weighted_ratios
                if weighted
                else None
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16
            ):

                logits = model(**inputs)

                require(
                    "Synthetic output dimensions",
                    logits.shape
                    == (len(gold), 49)
                )

                active_logits = logits[
                    :,
                    active_mask
                ].float()

                active_gold = gold[
                    :,
                    active_mask
                ]

                loss = (
                    nn.functional.binary_cross_entropy_with_logits(

                        active_logits,

                        active_gold,

                        pos_weight=pos_weight
                    )
                )

            require(
                "Finite synthetic loss",
                torch.isfinite(loss).item()
            )

            value = float(
                loss.detach().cpu().item()
            )

            finite_losses.append(value)

            epoch_losses.append(value)

            (
                loss / accumulation
            ).backward()

            micro_steps += 1

            if micro_steps % accumulation == 0:

                head_gradient = model.classifier.weight.grad

                require(
                    "Classification head gradient available",
                    head_gradient is not None
                )

                require(
                    "Constant targets excluded from loss gradient",
                    torch.count_nonzero(
                        head_gradient[
                            ~active_mask
                        ]
                    ).item() == 0
                )

                if monitored_parameter.grad is not None:

                    monitored_gradient_detected |= bool(

                        torch.count_nonzero(
                            monitored_parameter.grad
                        ).item() > 0
                    )

                gradient_norm = (
                    torch.nn.utils.clip_grad_norm_(

                        model.parameters(),

                        maximum_gradient_norm,

                        error_if_nonfinite=True
                    )
                )

                gradient_norms.append(
                    float(
                        gradient_norm.detach().cpu().item()
                    )
                )

                optimizer.step()

                scheduler.step()

                optimizer.zero_grad(
                    set_to_none=True
                )

                optimizer_steps += 1

                if weighted:
                    weighted_steps += 1
                else:
                    unweighted_steps += 1

                torch.cuda.synchronize()

                minimum_ram = min(
                    minimum_ram,
                    memory_available_gib()
                )

            del inputs, gold, logits, loss

            del active_logits, active_gold

        print(
            f"{family} | "
            f"Epoch={epoch + 1}/{epochs} | "
            f"Loss={np.mean(epoch_losses):.6f} | "
            f"Updates={optimizer_steps} | "
            f"Peak VRAM="
            f"{torch.cuda.max_memory_reserved() / 1024**3:.3f} GiB",
            flush=True
        )


    # ========================================================
    # TRAINING VALIDATION
    # ========================================================

    require(
        "Complete planned optimizer updates",
        optimizer_steps == planned_steps == 6
    )

    require(
        "Complete gradient accumulation",
        micro_steps
        == optimizer_steps * accumulation
    )

    require(
        "Both approved loss paths exercised",
        weighted_steps == 3
        and unweighted_steps == 3
    )

    require(
        "Encoder gradient detected",
        monitored_gradient_detected
    )

    encoder_difference = float(

        (
            monitored_parameter.detach().cpu()
            - encoder_before
        ).abs().max().item()
    )

    head_difference = float(

        (
            model.classifier.weight.detach().cpu()
            - head_before
        ).abs().max().item()
    )

    require(
        "Encoder parameters changed",
        encoder_difference > 0
    )

    require(
        "Classifier parameters changed",
        head_difference > 0
    )

    require(
        "Finite gradient norms",
        np.isfinite(gradient_norms).all()
    )

    model.eval()

    with torch.inference_mode():

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16
        ):

            final_logits = model(

                **{
                    name: tensor[:micro_batch].to(device)

                    for name, tensor in encoded.items()
                }
            )

        final_probabilities = (
            torch.sigmoid(
                final_logits.float()
            )
        )

    require(
        "Finite final synthetic probabilities",
        torch.isfinite(
            final_probabilities
        ).all().item()
    )

    require(
        "Synthetic probability range",
        (
            (final_probabilities >= 0)
            & (final_probabilities <= 1)
        ).all().item()
    )

    torch.cuda.synchronize()

    free_after, _ = torch.cuda.mem_get_info()

    result = {

        "model_id": MODELS[family],

        "checkpoint_family": family,

        "checkpoint_revision": revision,

        "checkpoint_files_verified": file_count,

        "synthetic_only": True,

        "status": "PASS",

        "synthetic_records": len(synthetic_texts),

        "sequence_length": sequence_length,

        "embedding_dimensions": hidden_size,

        "classification_targets": 49,

        "trainable_targets": 47,

        "constant_targets": 2,

        "micro_batch_size": micro_batch,

        "gradient_accumulation": accumulation,

        "effective_batch_size": effective_batch,

        "learning_rate": learning_rate,

        "epochs": epochs,

        "optimizer_steps": optimizer_steps,

        "micro_steps": micro_steps,

        "warmup_steps": warmup_steps,

        "weighted_optimizer_steps": weighted_steps,

        "unweighted_optimizer_steps": unweighted_steps,

        "mixed_precision": "BF16",

        "gradient_checkpointing": True,

        "encoder_parameters": encoder_parameters,

        "trainable_encoder_parameters":
            trainable_encoder_parameters,

        "monitored_encoder_parameter":
            monitored_name,

        "encoder_parameter_change":
            encoder_difference,

        "classifier_parameter_change":
            head_difference,

        "initial_loss": finite_losses[0],

        "final_loss": finite_losses[-1],

        "mean_loss": float(
            np.mean(finite_losses)
        ),

        "maximum_preclip_gradient_norm":
            max(gradient_norms),

        "initial_free_vram_gib":
            free_before / 1024**3,

        "total_vram_gib":
            total_vram / 1024**3,

        "peak_allocated_vram_gib":

            torch.cuda.max_memory_allocated()
            / 1024**3,

        "peak_reserved_vram_gib":

            torch.cuda.max_memory_reserved()
            / 1024**3,

        "final_free_vram_gib":
            free_after / 1024**3,

        "initial_available_ram_gib":
            initial_ram,

        "minimum_sampled_available_ram_gib":
            minimum_ram,

        "peak_process_rss_gib":

            resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss / 1024**2,

        "validation_checks": len(CHECKS),

        "failed_validation_checks": 0,

        "empirical_dataset_loaded": False,

        "empirical_training_performed": False,

        "synthetic_model_weights_saved": False,

        "execution_seconds":
            perf_counter() - started
    }

    # Verify checkpoint files remain unchanged.
    for path, digest in VERIFIED.items():

        require(
            f"Original artifact preserved: {Path(path).name}",
            sha256(path) == digest
        )

    result["validation_checks"] = len(CHECKS)

    del model, encoder, optimizer, scheduler

    gc.collect()

    torch.cuda.empty_cache()

    return result


# ============================================================
# ISOLATED SUBPROCESS WORKER ENTRY
# ============================================================

def worker_main(args):

    import torch

    started = perf_counter()

    try:

        result = run_worker(
            args.family,
            args.micro_batch
        )

    except torch.cuda.OutOfMemoryError as error:

        result = {

            "model_id": MODELS[args.family],

            "checkpoint_family": args.family,

            "micro_batch_size": args.micro_batch,

            "status": "CUDA_OOM",

            "error": str(error),

            "execution_seconds":
                perf_counter() - started
        }

    except RuntimeError as error:

        if "cuda out of memory" not in str(error).lower():
            raise

        result = {

            "model_id": MODELS[args.family],

            "checkpoint_family": args.family,

            "micro_batch_size": args.micro_batch,

            "status": "CUDA_OOM",

            "error": str(error),

            "execution_seconds":
                perf_counter() - started
        }

    save_json(
        Path(args.result),
        result
    )


# ============================================================
# MAIN PILOT CONTROLLER
# ============================================================

def main():

    started = perf_counter()

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 13 | ADVANCED DSHC RESEARCH")
    print("10A | SYNTHETIC TRANSFORMER TRAINING FEASIBILITY")
    print("=" * 72, flush=True)

    for path in [
        PROFILE_TABLE,
        ATTEMPT_TABLE,
        MANIFEST
    ]:

        require(
            f"Output does not already exist: {path.name}",
            not path.exists()
        )

    protocol = load_protocols()

    settings = protocol["transformers"]

    previous_manifest = verify(

        V / "09H_final_contextual_classifier_refitting_manifest.json",

        "ba115885af543cdacd4a6de144daeb7a6"
        "78b27a60fed939d6ec5533a12bb77ab"
    )

    previous_lock = verify(

        V / "09H_final_contextual_classifier_training_lock.json",

        "e1146a98397c715a7e6c16a9e9ebda67"
        "edccb01da60801ccfca8e2daffbe6232"
    )

    document = read_json(previous_manifest)

    require(
        "Completed contextual classifier refitting",
        document["final_classifier_refits"] == 9
        and document["failed_validation_checks"] == 0
    )

    require(
        "Original training lock identity",
        document["training_lock_sha256"]
        == sha256(previous_lock)
    )

    checkpoint_count = 0

    print("\nApproved synthetic pilot protocol: VERIFIED")

    print("Previous contextual classifier locks: VERIFIED")

    for family in MODELS:

        _, revision, files = verify_checkpoint(
            protocol,
            family
        )

        checkpoint_count += files

        print(
            f"{family} | "
            f"Revision={revision} | "
            f"Files={files} | VERIFIED"
        )

    require(
        "Complete checkpoint inventory",
        checkpoint_count == 16
    )

    attempts = []

    profiles = []

    initial_micro_batch = int(
        settings["initial_micro_batch_size"]
    )

    fallback_micro_batch = int(
        settings["memory_fallback"]["micro_batch_size"]
    )

    # Each worker is an independent operating system process.
    # GPU allocations are released when it exits.

    with tempfile.TemporaryDirectory(
        prefix="dshc_10A_"
    ) as directory:

        temporary_root = Path(directory)

        for family, model_id in MODELS.items():

            family_result = None

            for attempt_number, micro_batch in enumerate(

                [
                    initial_micro_batch,
                    fallback_micro_batch
                ],

                start=1
            ):

                result_path = temporary_root / (
                    f"{family}_{attempt_number}.json"
                )

                print(
                    f"\nStarting {model_id} | "
                    f"{family} | "
                    f"Attempt={attempt_number}",
                    flush=True
                )

                completed = subprocess.run([

                    sys.executable,

                    str(Path(__file__).resolve()),

                    "--worker",

                    "--family",
                    family,

                    "--micro-batch",
                    str(micro_batch),

                    "--result",
                    str(result_path)
                ])

                require(
                    f"{family}: synthetic worker completed",
                    completed.returncode == 0
                )

                require(
                    f"{family}: worker report available",
                    result_path.is_file()
                )

                result = read_json(result_path)

                result["attempt_number"] = attempt_number

                result["memory_fallback_used"] = (
                    attempt_number == 2
                )

                attempts.append(result)

                require(
                    "Recognized synthetic pilot status",
                    result["status"] in [
                        "PASS",
                        "CUDA_OOM"
                    ]
                )

                if result["status"] == "PASS":

                    family_result = result.copy()

                    print(
                        f"{model_id} | "
                        f"Peak reserved VRAM="
                        f"{result['peak_reserved_vram_gib']:.3f} GiB | "
                        "PASS",
                        flush=True
                    )

                    break

                print(
                    f"{model_id} | "
                    f"Micro-batch={micro_batch} | "
                    "CUDA OOM",
                    flush=True
                )

            if family_result is None:

                family_result = {

                    "model_id": model_id,

                    "checkpoint_family": family,

                    "status":
                        "INFEASIBLE_PENDING_PROTOCOL_AMENDMENT",

                    "memory_fallback_used": True,

                    "reason":
                        "Both approved memory settings failed"
                }

            profiles.append(family_result)


    # ========================================================
    # FINAL FEASIBILITY RECONCILIATION
    # ========================================================

    require(
        "Three transformer feasibility profiles",
        len(profiles) == 3
    )

    for path, digest in VERIFIED.items():

        require(
            f"Original artifact preserved: {Path(path).name}",
            sha256(path) == digest
        )

    successful = sum(
        item["status"] == "PASS"
        for item in profiles
    )

    infeasible = len(profiles) - successful

    fallback_count = sum(

        item["status"] == "PASS"

        and item["memory_fallback_used"]

        for item in profiles
    )

    profile_df = pd.DataFrame(profiles)

    attempt_df = pd.DataFrame(attempts)

    with PROFILE_TABLE.open(
        "x",
        encoding="utf-8"
    ) as file:

        profile_df.to_csv(
            file,
            index=False
        )

    with ATTEMPT_TABLE.open(
        "x",
        encoding="utf-8"
    ) as file:

        attempt_df.to_csv(
            file,
            index=False
        )

    manifest = {

        "research_name": "DSHC",

        "phase": 13,

        "script": "10A",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "analysis_role": "SYNTHETIC_FEASIBILITY_ONLY",

        "classifier_candidates": 3,

        "checkpoint_files_verified": checkpoint_count,

        "synthetic_training_attempts": len(attempts),

        "successful_pilots": successful,

        "infeasible_pilots": infeasible,

        "successful_memory_fallbacks": fallback_count,

        "synthetic_records_per_attempt": 16,

        "synthetic_epochs": 3,

        "planned_optimizer_steps_per_attempt": 6,

        "synthetic_pooling_choice": "FIRST_TOKEN",

        "optimizer_implementation": "ADAMW_FOREACH_FALSE",

        "gradient_checkpointing_implementation":
            "NON_REENTRANT",

        "model_downloads_performed": False,

        "empirical_dataset_loaded": False,

        "empirical_training_performed": False,

        "empirical_training_authorized": False,

        "synthetic_model_weights_saved": False,

        "outer_test_content_loaded": False,

        "heldout_outcomes_loaded": False,

        "reserved_calibration_accessed": False,

        "primary_classifier_selected": False,

        "frozen_artifacts_modified": False,

        "controller_validation_checks": len(CHECKS),

        "successful_worker_validation_checks": sum(

            int(
                item.get("validation_checks", 0)
            )

            for item in profiles

            if item["status"] == "PASS"
        ),

        "failed_controller_validation_checks": 0,

        "execution_seconds":
            perf_counter() - started,

        "verified_inputs": VERIFIED,

        "exported_artifacts": [
            artifact(PROFILE_TABLE),
            artifact(ATTEMPT_TABLE)
        ]
    }

    save_json(
        MANIFEST,
        manifest
    )


    # ========================================================
    # COMPACT FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 72)

    print("10A | FINAL SYNTHETIC TRANSFORMER FEASIBILITY SUMMARY")

    print("=" * 72)

    print("Transformer candidates          : 3")
    print(f"Checkpoint files verified       : {checkpoint_count}")
    print(f"Synthetic training attempts     : {len(attempts)}")
    print(f"Successful pilots               : {successful}")
    print(f"Infeasible pilots               : {infeasible}")
    print(f"Successful memory fallbacks     : {fallback_count}")
    print(f"Controller validation checks    : {len(CHECKS)}")
    print("Failed controller checks        : 0")
    print(f"Execution seconds               : {perf_counter() - started:.2f}")

    print("\nTRANSFORMER FEASIBILITY PROFILES")

    columns = [

        "model_id",

        "checkpoint_family",

        "status",

        "micro_batch_size",

        "gradient_accumulation",

        "optimizer_steps",

        "peak_allocated_vram_gib",

        "peak_reserved_vram_gib",

        "minimum_sampled_available_ram_gib",

        "execution_seconds"
    ]

    print(

        profile_df.reindex(
            columns=columns
        ).to_string(

            index=False,

            float_format=lambda value: f"{value:.4f}",

            na_rep="N/A"
        )
    )

    print("\nRESEARCH STATUS")
    print("Synthetic transformer pilots    : COMPLETED")
    print("Original checkpoints            : PRESERVED")
    print("Synthetic model weights saved   : NO")
    print("Empirical dataset loaded         : NO")
    print("Empirical training performed     : NO")
    print("Empirical training authorized    : NO")
    print("Outer test outcomes accessed     : NO")
    print("Primary classifier selected      : NO")
    print("Frozen artifacts modified        : NO")

    print("\nMANIFEST CHECKSUM")

    print(sha256(MANIFEST))

    print("=" * 72)

    print("10A | SYNTHETIC TRANSFORMER FEASIBILITY COMPLETED")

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
        "--family",
        choices=list(MODELS)
    )

    parser.add_argument(
        "--micro-batch",
        type=int
    )

    parser.add_argument(
        "--result"
    )

    args = parser.parse_args()

    if args.worker:

        require(
            "Complete synthetic worker arguments",
            args.family is not None
            and args.micro_batch is not None
            and args.result is not None
        )

        worker_main(args)

    else:

        main()
