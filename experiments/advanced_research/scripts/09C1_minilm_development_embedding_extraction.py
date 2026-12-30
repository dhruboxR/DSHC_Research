from pathlib import Path
import os
import sys
import json
import hashlib
import time
import importlib.util

# Disable all external model downloads.

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import torch

from sentence_transformers import SentenceTransformer


# ============================================================
# 09C1 | PATHS AND CONSTANTS
# ============================================================

START = time.perf_counter()

ROOT = Path(__file__).resolve().parents[3]

ADV = ROOT / "experiments/advanced_research"

S = ADV / "scripts"
V = ADV / "outputs/validated"
T = ADV / "outputs/tables"

E = ADV / "outputs/embeddings/MINILM"

C = ADV / "configs"

CACHE = Path.home() / ".cache/huggingface/hub"

MANIFEST = (

    V / "09C1_minilm_development_embedding_manifest.json"
)

LOCK = (

    V / "09C1_minilm_development_embedding_lock.json"
)

PROFILE = (

    T / "09C1_minilm_development_embedding_profiles.csv"
)

FOLDS = [1, 2, 3]

EXPECTED_RECORDS = {

    1: 860,

    2: 934,

    3: 779
}

KEYS = [

    "requirementID",

    "projectID",

    "leakage_group"
]

VERIFIED = {}

SAVED = []

CHECKS = 0


# ============================================================
# 1. VALIDATION AND PROVENANCE UTILITIES
# ============================================================

def require(name, condition):

    global CHECKS

    CHECKS += 1

    if not bool(condition):
        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for block in iter(

            lambda: handle.read(1024 * 1024),

            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def relative(path):

    path = Path(path).resolve()

    if path.is_relative_to(ROOT):

        return str(path.relative_to(ROOT))

    return str(path)


def verify(path, digest):

    path = Path(path)

    require(

        f"Required artifact exists: {path.name}",

        path.is_file()
    )

    require(

        f"Original checksum verified: {path.name}",

        sha256(path) == digest
    )

    VERIFIED[str(path)] = digest

    return path


def read_json(path):

    return json.loads(path.read_text())


def artifact(path):

    return {

        "path": relative(path),

        "sha256": sha256(path)
    }


def save_json(path, document):

    with path.open("x", encoding="utf-8") as handle:

        json.dump(

            document,

            handle,

            indent=2,

            ensure_ascii=False,

            allow_nan=False
        )

    SAVED.append(path)


def save_csv(path, frame):

    frame.to_csv(

        path,

        index=False,

        mode="x"
    )

    SAVED.append(path)


def save_array(path, matrix):

    with path.open("xb") as handle:

        np.save(

            handle,

            matrix,

            allow_pickle=False
        )

    SAVED.append(path)


print("=" * 72)

print("DSHC RESEARCH")

print("PHASE 13 | ADVANCED DSHC RESEARCH")

print("09C1 | MINILM DEVELOPMENT EMBEDDING EXTRACTION")

print("=" * 72)


# ============================================================
# 2. PROTECT EXISTING RESEARCH ARTIFACTS
# ============================================================

for directory in [V, T, E]:

    directory.mkdir(

        parents=True,

        exist_ok=True
    )

destinations = [

    MANIFEST,

    LOCK,

    PROFILE
]

for fold in FOLDS:

    destinations.extend([

        E / (

            f"09C1_minilm_outer_{fold:02d}"

            "_development_embeddings.npy"
        ),

        E / (

            f"09C1_minilm_outer_{fold:02d}"

            "_development_alignment.csv"
        )
    ])

for path in destinations:

    require(

        f"Output not previously generated: {path.name}",

        not path.exists()
    )


# ============================================================
# 3. VERIFY CONTEXTUAL EMPIRICAL APPROVAL
# ============================================================

approval_manifest = read_json(

    verify(

        V / "09B_contextual_empirical_protocol_manifest.json",

        "4081187d7da8ce2524155e367dcc36eaf"
        "91074a48184fcc2faffa96110d85019"
    )
)

contract = read_json(

    verify(

        C / "09B_contextual_empirical_training_contract.json",

        "c415302a8a70d6ad3d038b7f8fb8e0fa"
        "175224a2b206f3f69b97d8925fbf4a14"
    )
)

require(

    "Contextual empirical approval established",

    approval_manifest["approval_status"] == "APPROVED"

    and contract["protocol_status"] == "APPROVED"
)

for model in ["A03", "A04"]:

    require(

        f"Development training authorized: {model}",

        contract["model_authorization"][model]

        == "FROZEN_EMBEDDING_DEVELOPMENT_TRAINING"
    )

safeguards = contract["operational_safeguards"]

for restriction in [

    "model_downloads_allowed",

    "encoder_fine_tuning_allowed",

    "encoder_parameter_updates_allowed",

    "gold_operational_features_allowed",

    "outer_test_embedding_extraction_allowed",

    "outer_test_outcome_access_allowed",

    "reserved_calibration_access_allowed"
]:

    require(

        f"Original safeguard preserved: {restriction}",

        safeguards[restriction] is False
    )

verify(

    V / "09A_frozen_encoder_synthetic_preflight_manifest.json",

    "a9480174ea378bdf83ec0fe4c67d8d2d6"
    "cf06bb268ad766d6317f980b2dc1f27"
)

print("\nContextual empirical authorization: PASS")


# ============================================================
# 4. VERIFY GUARDED DEVELOPMENT LOADER
# ============================================================

traditional_manifest = read_json(

    verify(

        V / "08E_final_traditional_classifier_refitting_manifest.json",

        "9748d972343ead0c5ab47b3bbb6c73e19"
        "b8d20f549fb6655ec72ca61b9728ec0"
    )
)

loader_source = (

    S / "08A3_guarded_development_loader.py"
)

loader_relative = relative(loader_source)

require(

    "Original guarded loader registered",

    loader_relative

    in traditional_manifest["verified_inputs"]
)

verify(

    loader_source,

    traditional_manifest["verified_inputs"][loader_relative]
)

sys.path.insert(

    0,

    str(ROOT / "experiments/baselines/scripts")
)

sys.path.insert(

    0,

    str(S)
)

spec = importlib.util.spec_from_file_location(

    "dshc_guarded_loader_09c1",

    loader_source
)

loader_module = importlib.util.module_from_spec(spec)

sys.modules[spec.name] = loader_module

spec.loader.exec_module(loader_module)

GuardedDevelopmentLoader = (

    loader_module.GuardedDevelopmentLoader
)

print("Guarded development loader: VERIFIED")


# ============================================================
# 5. RECOVER EXACT APPROVED MINILM SETTINGS
# ============================================================

policy = contract["embedding_models"]["MINILM"]

checkpoint = contract["registered_checkpoints"]["MINILM"]

DIMENSIONS = int(

    policy["expected_embedding_dimensions"]
)

MAX_LENGTH = int(

    policy["maximum_sequence_length"]
)

BATCH_SIZE = int(

    policy["initial_batch_size"]
)

NORMALIZE = policy["normalize_embeddings"]

REVISION = checkpoint["revision"]

require(

    "Original MiniLM dimensions",

    DIMENSIONS == 384
)

require(

    "Original maximum sequence length",

    MAX_LENGTH == 256
)

require(

    "Original initial batch size",

    BATCH_SIZE == 8
)

require(

    "Original normalization policy",

    NORMALIZE is True
)

require(

    "Original sentence transformer pooling",

    policy["pooling"]

    == "ORIGINAL_SENTENCE_TRANSFORMER_PIPELINE"
)

snapshot = (

    CACHE

    / "models--sentence-transformers--all-MiniLM-L6-v2"

    / "snapshots"

    / REVISION
)

require(

    "Registered local checkpoint available",

    snapshot.is_dir()
)

checkpoint_files = checkpoint["file_inventory"]

require(

    "Original registered checkpoint inventory",

    len(checkpoint_files) == 11
)

registered_paths = {

    item["path"]

    for item in checkpoint_files
}

actual_paths = {

    path.relative_to(snapshot).as_posix()

    for path in snapshot.rglob("*")

    if path.is_file()
}

require(

    "Exact checkpoint file inventory",

    actual_paths == registered_paths
)

for item in checkpoint_files:

    path = snapshot / item["path"]

    verify(

        path,

        item["sha256"]
    )

    require(

        "Original checkpoint file size",

        path.stat().st_size == item["size_bytes"]
    )

print("Registered MiniLM checkpoint: VERIFIED")

print("Checkpoint revision:", REVISION)

print("Embedding dimensions:", DIMENSIONS)

print("Maximum sequence length:", MAX_LENGTH)

print("Batch size:", BATCH_SIZE)


# ============================================================
# 6. INITIALIZE FROZEN ENCODER
# ============================================================

require(

    "CUDA available",

    torch.cuda.is_available()
)

torch.manual_seed(42)

torch.set_num_threads(1)

DEVICE = torch.device("cuda:0")

torch.cuda.empty_cache()

encoder = SentenceTransformer(

    str(snapshot),

    device=str(DEVICE),

    local_files_only=True,

    trust_remote_code=False
)

encoder.max_seq_length = MAX_LENGTH

encoder.eval()

encoder.requires_grad_(False)

require(

    "Frozen MiniLM encoder parameters",

    not any(

        parameter.requires_grad

        for parameter in encoder.parameters()
    )
)

require(

    "Original MiniLM output dimensions",

    encoder.get_sentence_embedding_dimension()

    == DIMENSIONS
)

print("\nFrozen MiniLM encoder: LOADED")

print("GPU:", torch.cuda.get_device_name(DEVICE))


# ============================================================
# 7. TEXT-ONLY DEVELOPMENT LOADER
# ============================================================

def recover_development_text(loader, fold):

    # Do not call loader.load(), because this stage does
    # not require classification target values.

    metadata = loader.partition(

        stage="outer",

        role="train"
    )

    require(

        "Complete development population",

        len(metadata) == EXPECTED_RECORDS[fold]
    )

    require(

        "Unique development requirement identifiers",

        metadata["requirementID"].is_unique
    )

    texts = loader.selected_rows(

        "validated",

        loader.population_file,

        metadata["requirementID"].tolist(),

        [

            "requirementID",

            "projectID",

            "requirementText"
        ]
    )

    require(

        "Exact development requirement alignment",

        texts["requirementID"].tolist()

        == metadata["requirementID"].tolist()
    )

    require(

        "Exact development project alignment",

        texts["projectID"].tolist()

        == metadata["projectID"].tolist()
    )

    require(

        "Nonblank development text",

        texts["requirementText"].notna().all()

        and texts["requirementText"].str.strip().ne("").all()
    )

    return (

        metadata[KEYS].reset_index(drop=True),

        texts["requirementText"].tolist()
    )


# ============================================================
# 8. FROZEN EMBEDDING EXTRACTION
# ============================================================

def extract_embeddings(texts):

    with torch.inference_mode():

        matrix = encoder.encode(

            texts,

            batch_size=BATCH_SIZE,

            show_progress_bar=False,

            convert_to_numpy=True,

            normalize_embeddings=NORMALIZE
        )

    matrix = np.asarray(

        matrix,

        dtype=np.float32
    )

    require(

        "Complete contextual representation matrix",

        matrix.shape == (len(texts), DIMENSIONS)
    )

    require(

        "Finite contextual representation values",

        np.isfinite(matrix).all()
    )

    norms = np.linalg.norm(

        matrix,

        axis=1
    )

    require(

        "Original embedding normalization",

        np.allclose(

            norms,

            1.0,

            atol=1e-5
        )
    )

    return matrix


profiles = []

seen_embeddings = {}

seen_text_hashes = {}

total_repeated_slots = 0

maximum_crossfold_difference = 0.0

print("\nStarting development MiniLM extraction")

for fold in FOLDS:

    started = time.perf_counter()

    torch.cuda.reset_peak_memory_stats(DEVICE)

    loader = GuardedDevelopmentLoader(fold)

    metadata, texts = recover_development_text(

        loader,

        fold
    )

    # Diagnostic tokenizer lengths without truncation.
    # The native sentence-transformer pipeline is used
    # for the actual embedding extraction.

    raw_lengths = []

    for start in range(0, len(texts), 64):

        batch = [

            value.strip()

            for value in texts[start:start + 64]
        ]

        tokenized = encoder.tokenizer(

            batch,

            add_special_tokens=True,

            padding=False,

            truncation=False,

            verbose=False
        )

        raw_lengths.extend(

            len(ids)

            for ids in tokenized["input_ids"]
        )

    require(

        "Tokenizer diagnostic alignment",

        len(raw_lengths) == len(texts)
    )

    batches = []

    for start in range(0, len(texts), 200):

        batch = texts[start:start + 200]

        batches.append(

            extract_embeddings(batch)
        )

        completed = min(

            start + 200,

            len(texts)
        )

        print(

            f"Outer {fold} | "

            f"Embeddings={completed}/{len(texts)}"
        )

    matrix = np.concatenate(

        batches,

        axis=0
    )

    require(

        "Complete outer development embedding matrix",

        matrix.shape == (

            EXPECTED_RECORDS[fold],

            DIMENSIONS
        )
    )

    text_hashes = [

        hashlib.sha256(

            text.encode("utf-8")

        ).hexdigest()

        for text in texts
    ]

    # Repeated requirements across outer development
    # folds must produce consistent frozen embeddings.
    # No cross-fold model fitting is performed.

    for j, requirement_id in enumerate(

        metadata["requirementID"].astype(str)
    ):

        if requirement_id in seen_embeddings:

            require(

                "Repeated requirement text integrity",

                text_hashes[j]

                == seen_text_hashes[requirement_id]
            )

            previous = seen_embeddings[requirement_id]

            difference = float(

                np.max(

                    np.abs(matrix[j] - previous)
                )
            )

            require(

                "Cross-fold embedding consistency",

                np.allclose(

                    previous,

                    matrix[j],

                    atol=5e-5,

                    rtol=5e-5
                )
            )

            maximum_crossfold_difference = max(

                maximum_crossfold_difference,

                difference
            )

            total_repeated_slots += 1

        else:

            seen_embeddings[requirement_id] = matrix[j].copy()

            seen_text_hashes[requirement_id] = text_hashes[j]

    alignment = metadata.copy()

    alignment.insert(

        0,

        "embedding_row_index",

        np.arange(len(metadata))
    )

    alignment["outer_fold"] = fold

    alignment["partition_role"] = "development"

    alignment["text_sha256"] = text_hashes

    alignment["original_token_count"] = raw_lengths

    alignment["exceeds_sequence_limit"] = (

        np.asarray(raw_lengths) > MAX_LENGTH
    )

    require(

        "No classification targets in embedding metadata",

        not any(

            name.startswith(

                ("gold_", "parent__", "child__")
            )

            for name in alignment.columns
        )
    )

    embedding_path = E / (

        f"09C1_minilm_outer_{fold:02d}"

        "_development_embeddings.npy"
    )

    alignment_path = E / (

        f"09C1_minilm_outer_{fold:02d}"

        "_development_alignment.csv"
    )

    save_array(

        embedding_path,

        matrix
    )

    save_csv(

        alignment_path,

        alignment
    )

    recovered = np.load(

        embedding_path,

        allow_pickle=False
    )

    require(

        "Saved embedding matrix reproduction",

        np.array_equal(

            recovered,

            matrix
        )
    )

    recovered_alignment = pd.read_csv(

        alignment_path,

        dtype={key: str for key in KEYS}
    )

    require(

        "Saved embedding identifier alignment",

        recovered_alignment["requirementID"].tolist()

        == metadata["requirementID"].astype(str).tolist()
    )

    require(

        "Saved matrix row order",

        np.array_equal(

            recovered_alignment["embedding_row_index"],

            np.arange(len(metadata))
        )
    )

    torch.cuda.synchronize(DEVICE)

    norms = np.linalg.norm(

        matrix,

        axis=1
    )

    elapsed = time.perf_counter() - started

    profiles.append({

        "outer_fold": fold,

        "encoder": "MINILM",

        "development_records": len(matrix),

        "embedding_dimensions": matrix.shape[1],

        "embedding_values": matrix.size,

        "embedding_dtype": str(matrix.dtype),

        "maximum_sequence_length": MAX_LENGTH,

        "batch_size": BATCH_SIZE,

        "minimum_token_count": min(raw_lengths),

        "maximum_token_count": max(raw_lengths),

        "mean_token_count": float(np.mean(raw_lengths)),

        "sequence_limit_exceeding_records": int(

            (np.asarray(raw_lengths) > MAX_LENGTH).sum()
        ),

        "minimum_embedding_norm": float(norms.min()),

        "maximum_embedding_norm": float(norms.max()),

        "peak_allocated_gpu_mib":

            torch.cuda.max_memory_allocated(DEVICE) / 1024**2,

        "peak_reserved_gpu_mib":

            torch.cuda.max_memory_reserved(DEVICE) / 1024**2,

        "execution_seconds": elapsed,

        "embedding_sha256": sha256(embedding_path),

        "alignment_sha256": sha256(alignment_path)
    })

    print(

        f"Outer {fold} | "

        f"Shape={matrix.shape} | "

        f"Seconds={elapsed:.2f} | PASS"
    )


# ============================================================
# 9. FINAL EMBEDDING INTEGRITY CHECKS
# ============================================================

for item in checkpoint_files:

    verify(

        snapshot / item["path"],

        item["sha256"]
    )

require(

    "Encoder parameters remain frozen",

    not any(

        parameter.requires_grad

        for parameter in encoder.parameters()
    )
)

profile = pd.DataFrame(profiles)

total_slots = int(

    profile["development_records"].sum()
)

unique_requirements = len(seen_embeddings)

require(

    "Complete original development slots",

    total_slots == 2573
)

require(

    "Complete embedding value count",

    int(profile["embedding_values"].sum())

    == 2573 * DIMENSIONS
)

require(

    "Repeated development slot reconciliation",

    unique_requirements + total_repeated_slots

    == total_slots
)

save_csv(

    PROFILE,

    profile
)


# ============================================================
# 10. DEVELOPMENT EMBEDDING LOCK
# ============================================================

lock_document = {

    "stage": "09C1",

    "encoder": "MINILM",

    "revision": REVISION,

    "classifier_candidates": ["A03", "A04"],

    "analysis_role": "EXPLORATORY",

    "outer_folds": FOLDS,

    "development_slots": total_slots,

    "unique_development_requirements": unique_requirements,

    "repeated_development_slots": total_repeated_slots,

    "embedding_dimensions": DIMENSIONS,

    "maximum_sequence_length": MAX_LENGTH,

    "batch_size": BATCH_SIZE,

    "normalize_embeddings": NORMALIZE,

    "encoder_trainable": False,

    "pooling": policy["pooling"],

    "classification_targets_loaded": False,

    "outer_test_role_accessed": False,

    "outer_test_embeddings_generated": False,

    "reserved_calibration_accessed": False,

    "model_training_performed": False,

    "maximum_crossfold_embedding_difference":

        maximum_crossfold_difference,

    "artifacts": [

        artifact(path)

        for path in SAVED
    ]
}

save_json(

    LOCK,

    lock_document
)

lock_digest = sha256(LOCK)

verify(

    LOCK,

    lock_digest
)

for item in lock_document["artifacts"]:

    verify(

        ROOT / item["path"],

        item["sha256"]
    )

print("\nMiniLM development embedding lock: VERIFIED")


# ============================================================
# 11. FINAL SCIENTIFIC MANIFEST
# ============================================================

elapsed = time.perf_counter() - START

manifest_document = {

    "stage": "09C1",

    "description":

        "Frozen MiniLM development embedding extraction",

    "analysis_role": "EXPLORATORY",

    "encoder": "MINILM",

    "checkpoint_revision": REVISION,

    "embedding_dimensions": DIMENSIONS,

    "development_slots": total_slots,

    "unique_development_requirements": unique_requirements,

    "repeated_development_slots": total_repeated_slots,

    "embedding_matrices": 3,

    "alignment_files": 3,

    "embedding_values":

        int(profile["embedding_values"].sum()),

    "sequence_limit_exceeding_slots":

        int(profile["sequence_limit_exceeding_records"].sum()),

    "maximum_crossfold_embedding_difference":

        maximum_crossfold_difference,

    "maximum_sequence_length": MAX_LENGTH,

    "batch_size": BATCH_SIZE,

    "normalize_embeddings": NORMALIZE,

    "encoder_parameters_updated": False,

    "classification_targets_loaded": False,

    "model_training_performed": False,

    "outer_test_embeddings_generated": False,

    "outer_test_outcomes_accessed": False,

    "reserved_calibration_accessed": False,

    "frozen_artifacts_modified": False,

    "embedding_lock_sha256": lock_digest,

    "validation_checks": CHECKS,

    "failed_validation_checks": 0,

    "execution_seconds": elapsed,

    "verified_inputs": VERIFIED,

    "source_script": artifact(

        Path(__file__).resolve()
    ),

    "artifacts": [

        artifact(path)

        for path in SAVED
    ]
}

save_json(

    MANIFEST,

    manifest_document
)


# ============================================================
# 12. FINAL TERMINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)

print("09C1 | FINAL MINILM EMBEDDING SUMMARY")

print("=" * 72)

print("Outer folds completed          : 3")

print("Development slots              :", total_slots)

print("Unique development requirements:", unique_requirements)

print("Repeated development slots     :", total_repeated_slots)

print("Embedding dimensions           :", DIMENSIONS)

print("Embedding matrices             : 3")

print("Alignment files                : 3")

print(

    "Total embedding values         :",

    int(profile["embedding_values"].sum())
)

print(

    "Sequence limit exceeding slots :",

    int(profile["sequence_limit_exceeding_records"].sum())
)

print(

    "Maximum cross-fold difference  :",

    f"{maximum_crossfold_difference:.3e}"
)

print("Validation checks              :", CHECKS)

print("Failed validation checks       : 0")

print(f"Execution seconds              : {elapsed:.2f}")

print("\nDEVELOPMENT EMBEDDING PROFILES")

print(

    profile[

        [

            "outer_fold",

            "development_records",

            "embedding_dimensions",

            "maximum_token_count",

            "sequence_limit_exceeding_records",

            "minimum_embedding_norm",

            "maximum_embedding_norm",

            "peak_allocated_gpu_mib",

            "execution_seconds"
        ]

    ].to_string(

        index=False,

        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nRESEARCH STATUS")

print("Frozen MiniLM extraction        : COMPLETED")

print("Development embedding matrices  : LOCKED")

print("A03 development training        : READY")

print("A04 development training        : READY")

print("A05 historical reproduction     : PENDING")

print("Classification targets loaded   : NO")

print("Model training                  : NO")

print("Encoder parameters updated      : NO")

print("Outer test embeddings generated : NO")

print("Outer test outcomes accessed    : NO")

print("Reserved calibration accessed   : NO")

print("Frozen artifacts modified       : NO")

print("\nEMBEDDING LOCK CHECKSUM")

print(lock_digest)

print("\nMANIFEST CHECKSUM")

print(sha256(MANIFEST))

print("=" * 72)

print("09C1 | MINILM DEVELOPMENT EMBEDDING EXTRACTION COMPLETED")

print("=" * 72)
