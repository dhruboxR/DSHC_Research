from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

import hashlib
import json
import sys
import os
import gc

import numpy as np
import pandas as pd

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch

from transformers import (
    AutoTokenizer,
    AutoModel
)


# ============================================================
# 06B | DEVELOPMENT CONTEXTUAL FEATURE EXTRACTION
# ============================================================

ROOT = Path.cwd()

WORK = ROOT / "experiments/research_extension"
BASE = ROOT / "experiments/baselines"
ERROR = ROOT / "experiments/error_prediction"

T = WORK / "outputs/tables"
V = WORK / "outputs/validated"
C = WORK / "configs"

E = (
    WORK / "outputs/embeddings/contextual/development"
)

for directory in [T, V, E]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

FOLDS = {
    1: 860,
    2: 934,
    3: 779
}

META = [
    "requirementID",
    "projectID",
    "leakage_group"
]

CHECKS = []
SOURCES = {}
SAVED = []

START = perf_counter()

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("06B | DEVELOPMENT CONTEXTUAL FEATURE EXTRACTION")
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


def read_csv(path, **kwargs):

    return pd.read_csv(
        path,
        dtype={
            "requirementID": str,
            "projectID": str,
            "leakage_group": str
        },
        **kwargs
    )


def register(path):

    path = resolve(path)

    check(
        f"Source exists: {relative(path)}",
        path.is_file()
    )

    SOURCES[relative(path)] = sha256(path)

    return path


def save_csv(path, frame):

    frame.to_csv(
        path,
        index=False
    )

    SAVED.append(path)


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2
        ) + "\n"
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

                    inventory[
                        resolve(key)
                    ] = item

                elif isinstance(item, (dict, list)):

                    walk(item)

        elif isinstance(value, list):

            for item in value:
                walk(item)

    walk(document)

    return inventory


def verify_manifest(path, expected):

    register(path)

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
# 2. Verify inherited research and preflight
# ============================================================

preflight, preflight_inventory = verify_manifest(
    V / "06A_contextual_encoder_preflight_manifest.json",
    "5cd9814a25d9e3aebb5fc441cef3e57ca"
    "1e6be80a6c38f3a460adb9861a728fe"
)

threshold_manifest, threshold_inventory = verify_manifest(
    V / "05A_final_refit_threshold_tuning_manifest.json",
    "add12d8cdb3bde8e08640d37982f9bfbd"
    "40be2e1b322c29e7d53cd1012e57cf4"
)

refit_manifest, refit_inventory = verify_manifest(
    V / "05B_final_classifier_refit_manifest.json",
    "999acf31a634db1c40aa06037bbab6b563"
    "47c9144513d675db6c23dd952f43b4"
)

inventories = [
    preflight_inventory,
    threshold_inventory,
    refit_inventory
]

check(
    "Synthetic contextual inference passed",
    preflight["synthetic_inference_validated"]
    is True
)

check(
    "Encoder preflight used no empirical records",
    preflight["empirical_embeddings_extracted"]
    is False
)

check(
    "Encoder fully frozen in preflight",
    preflight["trainable_encoder_parameters"] == 0
)

protocol_path = (
    C / "06A_contextual_encoder_contract.json"
)

verified_source(
    protocol_path,
    [preflight_inventory]
)

protocol = read_json(
    protocol_path
)

check(
    "Frozen contextual protocol",
    protocol["encoder_trainable"] is False
    and protocol["encoder_mode"] == "eval"
    and protocol["encoder_precision"] == "float32"
)

check(
    "Registered pooling and normalization",
    protocol["pooling"] == "attention_masked_mean"
    and protocol["normalization"] == "L2"
)

check(
    "Development embeddings extracted first",
    protocol["development_embeddings_extracted_first"]
    is True
)

check(
    "Held-out embeddings remain restricted",
    protocol["heldout_embeddings_after_tuning_lock"]
    is True
)

MODEL_ID = protocol["model_id"]

REVISION = protocol[
    "checkpoint_revision"
]

MAX_LENGTH = int(
    protocol["maximum_sequence_length"]
)

BATCH_SIZE = int(
    protocol["batch_size"]
)

DIMENSIONS = int(
    protocol["embedding_dimensions"]
)

local_path = Path(
    protocol["local_checkpoint_path"]
)

print("Inherited encoder preflight: PASS")
print("Checkpoint revision:", REVISION)


# ============================================================
# 3. Verify checkpoint files
# ============================================================

for item in protocol["checkpoint_files"]:

    path = local_path / item["filename"]

    check(
        f"Checkpoint exists: {item['filename']}",
        path.is_file()
    )

    check(
        f"Checkpoint size: {item['filename']}",
        path.stat().st_size
        == item["size_bytes"]
    )

    check(
        f"Checkpoint checksum: {item['filename']}",
        sha256(path) == item["sha256"]
    )


# ============================================================
# 4. Recover development-only dataset loader
# ============================================================

sys.path.insert(
    0,
    str(BASE / "scripts")
)

verified_source(
    BASE / "scripts/dshc_dataset_loader.py",
    inventories
)

from dshc_dataset_loader import FrozenDatasetLoader

loader = FrozenDatasetLoader()

check(
    "Original classification dimensions",
    len(loader.classification_columns) == 49
)

# Recover the final-development loading context already
# validated during Step 05B.

refit_contract_path = (
    C / "05B_final_classifier_refit_contract.json"
)

verified_source(
    refit_contract_path,
    [refit_inventory]
)

refit_contract = read_json(
    refit_contract_path
)

context = refit_contract[
    "development_loader_context"
]

check(
    "Original development-only loading context",
    context == {
        "stage": "outer",
        "role": "train"
    }
)


# ============================================================
# 5. Initialize frozen encoder
# ============================================================

check(
    "CUDA available",
    torch.cuda.is_available()
)

device = torch.device(
    "cuda:0"
)

torch.manual_seed(42)

torch.cuda.manual_seed_all(42)

torch.set_num_threads(2)

# Initialize the CUDA context and memory allocator
# before resetting peak memory statistics.

torch.cuda.set_device(0)

torch.cuda.init()

probe = torch.empty(
    1,
    device=device,
    dtype=torch.float32
)

torch.cuda.synchronize(device)

del probe

torch.cuda.empty_cache()

torch.cuda.reset_peak_memory_stats(0)

print("CUDA memory allocator initialized: PASS")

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

check(
    "Frozen model parameter state",
    sum(
        parameter.requires_grad
        for parameter in encoder.parameters()
    ) == 0
)

check(
    "Encoder evaluation mode",
    not encoder.training
)

check(
    "Encoder parameters use float32",
    all(
        parameter.dtype == torch.float32
        for parameter in encoder.parameters()
    )
)

print(
    "Frozen contextual encoder loaded:",
    MODEL_ID
)


# ============================================================
# 6. Contextual embedding extraction
# ============================================================

def encode_texts(texts):

    inputs = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    lengths = inputs[
        "attention_mask"
    ].sum(dim=1).numpy()

    inputs = {
        name: value.to(device)
        for name, value in inputs.items()
    }

    with torch.inference_mode():

        hidden = encoder(
            **inputs
        ).last_hidden_state

        mask = inputs[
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

    embeddings = pooled.cpu().numpy()

    check(
        "Embedding batch dimensions",
        embeddings.shape == (
            len(texts),
            DIMENSIONS
        )
    )

    check(
        "Embedding batch finite",
        np.isfinite(embeddings).all()
    )

    return embeddings, lengths


profiles = []
embedding_artifacts = []
all_norms = []

for fold, expected in FOLDS.items():

    started = perf_counter()

    development = loader.load(
        outer_fold=fold,
        stage=context["stage"],
        role=context["role"],
        population="primary",
        task="classification"
    )

    check(
        f"Fold {fold}: authorized development role",
        development.role == "train"
        and development.stage == "outer"
        and development.outer_fold == fold
        and development.population == "primary"
    )

    development.require_fit()

    check(
        f"Fold {fold}: original development count",
        development.size == expected
    )

    metadata = development.metadata[
        META
    ].astype(str).reset_index(
        drop=True
    )

    check(
        f"Fold {fold}: unique development identities",
        metadata["requirementID"].is_unique
    )

    original_path = (
        ERROR / "outputs/validated"
        / f"fold_{fold}"
        / "01_E03_training_features.csv"
    )

    verified_source(
        original_path,
        inventories
    )

    reference = read_csv(
        original_path,
        usecols=META
    ).astype(str)

    check(
        f"Fold {fold}: exact inherited development identities",
        metadata.sort_values(
            "requirementID"
        ).reset_index(drop=True).equals(
            reference.sort_values(
                "requirementID"
            ).reset_index(drop=True)
        )
    )

    texts = development.text.tolist()

    check(
        f"Fold {fold}: valid development texts",
        len(texts) == expected
        and all(
            isinstance(text, str)
            and bool(text.strip())
            for text in texts
        )
    )

    matrix = np.empty(
        (expected, DIMENSIONS),
        dtype=np.float32
    )

    token_lengths = np.empty(
        expected,
        dtype=int
    )

    for start in range(
        0,
        expected,
        BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            expected
        )

        embeddings, lengths = encode_texts(
            texts[start:end]
        )

        matrix[start:end] = embeddings

        token_lengths[start:end] = lengths

        if (
            end == expected
            or end % 200 == 0
        ):

            print(
                f"Outer fold {fold} | "
                f"Embeddings={end}/{expected}"
            )

    # Verify repeated inference on the same empirical
    # development batch without changing encoder parameters.

    repeat_count = min(
        BATCH_SIZE,
        expected
    )

    repeated, _ = encode_texts(
        texts[:repeat_count]
    )

    difference = float(
        np.max(
            np.abs(
                repeated
                - matrix[:repeat_count]
            )
        )
    )

    check(
        f"Fold {fold}: repeated inference reproduced",
        difference <= 1e-6
    )

    norms = np.linalg.norm(
        matrix,
        axis=1
    )

    check(
        f"Fold {fold}: contextual feature dimensions",
        matrix.shape == (
            expected,
            DIMENSIONS
        )
    )

    check(
        f"Fold {fold}: finite contextual features",
        np.isfinite(matrix).all()
    )

    check(
        f"Fold {fold}: L2 normalization reproduced",
        np.allclose(
            norms,
            1.0,
            atol=1e-6,
            rtol=0
        )
    )

    check(
        f"Fold {fold}: valid token lengths",
        (
            (token_lengths > 0)
            & (token_lengths <= MAX_LENGTH)
        ).all()
    )

    all_norms.extend(
        norms.tolist()
    )

    # Store feature rows independently of gold outcomes.
    # Metadata provides the exact feature-to-record mapping.

    metadata.insert(
        0,
        "embedding_row",
        np.arange(expected)
    )

    metadata["outer_fold"] = fold
    metadata["role"] = "train"

    metadata[
        "effective_token_length"
    ] = token_lengths

    check(
        f"Fold {fold}: no gold labels exported",
        not any(
            column.startswith("gold_")
            for column in metadata.columns
        )
    )

    embedding_path = (
        E / f"06B_contextual_embeddings_outer_{fold:02d}.npy"
    )

    metadata_path = (
        E / f"06B_contextual_metadata_outer_{fold:02d}.csv"
    )

    np.save(
        embedding_path,
        matrix,
        allow_pickle=False
    )

    SAVED.append(
        embedding_path
    )

    save_csv(
        metadata_path,
        metadata
    )

    restored = np.load(
        embedding_path,
        allow_pickle=False
    )

    check(
        f"Fold {fold}: embedding serialization reproduction",
        np.array_equal(
            matrix,
            restored
        )
    )

    restored_metadata = read_csv(
        metadata_path
    )

    check(
        f"Fold {fold}: metadata serialization reproduction",
        metadata.equals(
            restored_metadata
        )
    )

    profiles.append({
        "outer_fold": fold,
        "records": expected,
        "embedding_dimensions": DIMENSIONS,
        "embedding_dtype": str(matrix.dtype),
        "mean_token_length": float(
            token_lengths.mean()
        ),
        "maximum_effective_token_length": int(
            token_lengths.max()
        ),
        "records_at_maximum_length": int(
            (token_lengths == MAX_LENGTH).sum()
        ),
        "mean_embedding_norm": float(
            norms.mean()
        ),
        "maximum_repeat_difference": difference,
        "execution_seconds": (
            perf_counter() - started
        ),
        "encoder_trainable": False
    })

    for path in [
        embedding_path,
        metadata_path
    ]:

        embedding_artifacts.append({
            "path": relative(path),
            "sha256": sha256(path)
        })

    print(
        f"Outer fold {fold} | "
        "Feature extraction=PASS | "
        "Serialization=PASS"
    )

    del development
    del matrix
    del restored
    del metadata
    del restored_metadata
    del texts

    gc.collect()


# ============================================================
# 7. Validate extraction completion
# ============================================================

profiles = pd.DataFrame(
    profiles
)

check(
    "Three development embedding matrices",
    len(profiles) == 3
)

check(
    "Original contextual development slots",
    profiles["records"].sum() == 2573
)

check(
    "Complete embedding artifact pairs",
    len(embedding_artifacts) == 6
)

check(
    "Consistent contextual dimensions",
    profiles["embedding_dimensions"].eq(
        DIMENSIONS
    ).all()
)

check(
    "Encoder remains frozen",
    not any(
        parameter.requires_grad
        for parameter in encoder.parameters()
    )
)

check(
    "Encoder evaluation mode preserved",
    not encoder.training
)

peak_allocated = (
    torch.cuda.max_memory_allocated(device)
    / 1024**2
)

peak_reserved = (
    torch.cuda.max_memory_reserved(device)
    / 1024**2
)

del encoder

gc.collect()

torch.cuda.empty_cache()

embedding_lock = (
    V / "06B_development_embedding_lock.json"
)

save_json(
    embedding_lock,
    {
        "research_name": "DSHC",
        "phase": 11,
        "script": "06B",
        "status": "DEVELOPMENT_EMBEDDINGS_LOCKED",
        "model_id": MODEL_ID,
        "checkpoint_revision": REVISION,
        "development_slots": 2573,
        "embedding_dimensions": DIMENSIONS,
        "role": "train",
        "completed_outer_folds": [1, 2, 3],
        "encoder_trainable": False,
        "gold_features_exported": False,
        "heldout_embeddings_extracted": False,
        "exported_artifacts": embedding_artifacts
    }
)

lock_hash = sha256(
    embedding_lock
)


# ============================================================
# 8. Preserve inherited research
# ============================================================

for item in protocol["checkpoint_files"]:

    check(
        f"Checkpoint preserved: {item['filename']}",
        sha256(
            local_path / item["filename"]
        ) == item["sha256"]
    )

for path, digest in SOURCES.items():

    check(
        f"Inherited source preserved: {path}",
        sha256(ROOT / path) == digest
    )

for item in embedding_artifacts:

    check(
        f"Locked embedding checksum: {item['path']}",
        sha256(
            resolve(item["path"])
        ) == item["sha256"]
    )

check(
    "Development embedding lock preserved",
    sha256(embedding_lock) == lock_hash
)

save_csv(
    T / "06B_development_embedding_profiles.csv",
    profiles
)

save_csv(
    V / "06B_embedding_validation_checks.csv",
    pd.DataFrame(CHECKS)
)

manifest = {
    "research_name": "DSHC",
    "phase": 11,
    "script": "06B",
    "analysis_role": "EXPLORATORY",
    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),
    "model_id": MODEL_ID,
    "checkpoint_revision": REVISION,
    "development_folds": 3,
    "development_slots": 2573,
    "embedding_dimensions": DIMENSIONS,
    "embedding_dtype": "float32",
    "embedding_matrices": 3,
    "embedding_metadata_files": 3,
    "embedding_lock_sha256": lock_hash,
    "encoder_trainable": False,
    "classifier_training_performed": False,
    "heldout_embeddings_extracted": False,
    "reserved_calibration_selected": False,
    "gold_features_exported": False,
    "model_downloads_performed": False,
    "peak_allocated_vram_mib": peak_allocated,
    "peak_reserved_vram_mib": peak_reserved,
    "maximum_repeat_difference": float(
        profiles[
            "maximum_repeat_difference"
        ].max()
    ),
    "validation_checks": len(CHECKS),
    "failed_validation_checks": sum(
        not item["passed"]
        for item in CHECKS
    ),
    "execution_seconds": (
        perf_counter() - START
    ),
    "frozen_artifacts_modified": False,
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
    V / "06B_development_contextual_embedding_manifest.json"
)

manifest_path.write_text(
    json.dumps(
        manifest,
        indent=2
    ) + "\n"
)


# ============================================================
# 9. Final terminal summary
# ============================================================

print("\n" + "=" * 72)
print("06B | FINAL DEVELOPMENT EMBEDDING SUMMARY")
print("=" * 72)

print("Development folds              : 3")
print("Development slots              : 2573")
print("Embedding dimensions           :", DIMENSIONS)
print("Embedding matrices             : 3")
print("Embedding metadata files       : 3")

print(
    "Peak allocated GPU memory      :",
    f"{peak_allocated:.2f} MiB"
)

print(
    "Peak reserved GPU memory       :",
    f"{peak_reserved:.2f} MiB"
)

print(
    "Maximum repeated difference    :",
    f"{manifest['maximum_repeat_difference']:.3e}"
)

print(
    "Execution seconds              :",
    f"{manifest['execution_seconds']:.2f}"
)

print(
    "Validation checks              :",
    len(CHECKS)
)

print(
    "Failed validation checks       :",
    manifest["failed_validation_checks"]
)

print("\nDEVELOPMENT EMBEDDING PROFILES")

print(
    profiles.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nRESEARCH STATUS")
print("Development contextual features : LOCKED")
print("Frozen encoder                  : PRESERVED")
print("Supervised classifier training  : PENDING")
print("Held-out embedding extraction   : NOT PERFORMED")
print("Gold features exported          : NO")
print("Model downloads                 : NO")
print("Research role                   : EXPLORATORY")
print("Frozen artifacts modified       : NO")

print("\nEMBEDDING LOCK CHECKSUM")
print(lock_hash)

print("\nMANIFEST CHECKSUM")
print(sha256(manifest_path))

print("\n" + "=" * 72)
print("06B | DEVELOPMENT CONTEXTUAL FEATURES COMPLETED")
print("=" * 72)
