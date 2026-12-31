import os
import sys
import json
import hashlib
import importlib.util
from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd

from transformers import AutoTokenizer


# ============================================================
# 10D | CONFIGURATION
# ============================================================

START = perf_counter()

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
ADV = ROOT / "experiments/advanced_research"

SCRIPTS = ADV / "scripts"
CONFIGS = ADV / "configs"
VALIDATED = ADV / "outputs/validated"
TABLES = ADV / "outputs/tables"

TOKEN_DIR = ADV / "outputs/tokenization/DISTILBERT"

MODEL_ID = "A06"
MAX_LENGTH = 128
BATCH_SIZE = 32

EXPECTED_COUNTS = {
    1: 860,
    2: 934,
    3: 779
}

CONTRACT_HASH = (
    "625d244033888073b452b5fc7f643173c"
    "544f2b45dc8c8a2c0d5b0819d5d3bd3"
)

APPROVAL_HASH = (
    "7aee1cac7d6ed781536a53371ba6717e"
    "803f64e9cb52653c6499de51572d4b2f"
)

LOADER_HASH = (
    "509d36adfde247d4261f5d654af4a75c8"
    "f87b5cb22000b27859f3b4830b6f283"
)

LOADER_MANIFEST_HASH = (
    "abdd88fab2a1a2f3cd3137aec7317f84"
    "22c5c2d0e7f481e12d4ec5016a47a5e9"
)

REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"

CHECKPOINT = (
    Path.home()
    / ".cache/huggingface/hub"
    / "models--distilbert--distilbert-base-uncased"
    / "snapshots"
    / REVISION
)

CHECKS = 0

VERIFIED_INPUTS = {}
EXPORTED_ARTIFACTS = {}

PROFILES = []
FOLD_RESULTS = []
REPEATED_RECORDS = {}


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


def text_hash(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def artifact(path):

    path = Path(path)

    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": sha256(path),
        "size_bytes": path.stat().st_size
    }


def verify(path, expected):

    require(
        f"File available: {path.name}",
        path.is_file()
    )

    require(
        f"Checksum verified: {path.name}",
        sha256(path) == expected
    )

    VERIFIED_INPUTS[str(path)] = expected


def save_json(path, document):

    with path.open("x", encoding="utf-8") as stream:

        json.dump(
            document,
            stream,
            indent=2,
            ensure_ascii=False
        )

        stream.write("\n")

    EXPORTED_ARTIFACTS[path.name] = artifact(path)


def save_csv(path, frame):

    with path.open("x", encoding="utf-8") as stream:

        frame.to_csv(stream, index=False)

    EXPORTED_ARTIFACTS[path.name] = artifact(path)


def save_tokens(path, input_ids, attention_mask):

    with path.open("xb") as stream:

        np.savez_compressed(
            stream,
            input_ids=input_ids,
            attention_mask=attention_mask
        )

    EXPORTED_ARTIFACTS[path.name] = artifact(path)


# ============================================================
# RESEARCH HEADER
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("10D | DISTILBERT TOKENIZATION AUDIT")
print("=" * 72)


# ============================================================
# VERIFY APPROVED RESEARCH CONTRACT
# ============================================================

contract_path = (
    CONFIGS
    / "10B_transformer_empirical_training_contract.json"
)

approval_path = (
    VALIDATED
    / "10B_transformer_empirical_protocol_manifest.json"
)

loader_path = (
    SCRIPTS
    / "10C_guarded_transformer_development_loader.py"
)

loader_manifest_path = (
    VALIDATED
    / "10C_guarded_transformer_loader_manifest.json"
)

verify(contract_path, CONTRACT_HASH)
verify(approval_path, APPROVAL_HASH)
verify(loader_path, LOADER_HASH)
verify(loader_manifest_path, LOADER_MANIFEST_HASH)

contract = json.loads(
    contract_path.read_text(encoding="utf-8")
)

print("\nApproved transformer protocol: VERIFIED")
print("Guarded transformer loader: VERIFIED")


# ============================================================
# CHECKPOINT VERIFICATION
# ============================================================

registered = contract[
    "registered_checkpoints"
]["DISTILBERT"]

require(
    "Registered DistilBERT revision",
    registered["revision"] == REVISION
)

require(
    "Local checkpoint available",
    CHECKPOINT.is_dir()
)

inventory = registered["file_inventory"]

require(
    "Expected checkpoint file inventory",
    len(inventory) == 5
)

for item in inventory:

    path = CHECKPOINT / item["path"]

    verify(path, item["sha256"])

    require(
        f"Checkpoint size: {path.name}",
        path.stat().st_size == item["size_bytes"]
    )

print("Original DistilBERT checkpoint: VERIFIED")


# ============================================================
# OUTPUT DESTINATIONS
# ============================================================

profile_path = (
    TABLES
    / "10D_distilbert_tokenization_profiles.csv"
)

lock_path = (
    VALIDATED
    / "10D_distilbert_development_tokenization_lock.json"
)

manifest_path = (
    VALIDATED
    / "10D_distilbert_tokenization_audit_manifest.json"
)

destinations = [
    profile_path,
    lock_path,
    manifest_path
]

for outer in EXPECTED_COUNTS:

    destinations.extend([

        TOKEN_DIR
        / f"10D_distilbert_outer_{outer:02d}_tokens.npz",

        TOKEN_DIR
        / f"10D_distilbert_outer_{outer:02d}_alignment.csv"
    ])

for path in destinations:

    require(
        f"Output does not already exist: {path.name}",
        not path.exists()
    )

TOKEN_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TABLES.mkdir(
    parents=True,
    exist_ok=True
)

VALIDATED.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD VERIFIED TRANSFORMER LOADER
# ============================================================

spec = importlib.util.spec_from_file_location(
    "dshc_guarded_transformer_loader",
    loader_path
)

loader_module = importlib.util.module_from_spec(spec)

sys.modules[spec.name] = loader_module

spec.loader.exec_module(loader_module)

GuardedTransformerLoader = (
    loader_module.GuardedTransformerLoader
)


# ============================================================
# LOAD TOKENIZER ONLY
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    str(CHECKPOINT),
    local_files_only=True,
    trust_remote_code=False,
    use_fast=True
)

require(
    "Padding token available",
    tokenizer.pad_token_id is not None
)

require(
    "Classification token available",
    tokenizer.cls_token_id is not None
)

require(
    "Separator token available",
    tokenizer.sep_token_id is not None
)

require(
    "Right-side padding",
    tokenizer.padding_side == "right"
)

print("\nTOKENIZATION SETTINGS")

print("Model:", MODEL_ID)
print("Tokenizer:", type(tokenizer).__name__)
print("Vocabulary size:", len(tokenizer))
print("Maximum sequence length:", MAX_LENGTH)
print("Batch size:", BATCH_SIZE)
print("Padding: MAX_LENGTH")
print("Truncation: ENABLED")


# ============================================================
# DEVELOPMENT TOKENIZATION
# ============================================================

print("\nStarting development tokenization")

for outer, expected_records in EXPECTED_COUNTS.items():

    fold_start = perf_counter()

    loader = GuardedTransformerLoader(
        MODEL_ID,
        outer
    )

    batch = loader.load_fit("outer")

    batch.require_fit()

    metadata = batch.metadata.reset_index(drop=True)

    texts = batch.text.tolist()

    records = len(texts)

    require(
        "Development population size",
        records == expected_records
    )

    require(
        "Metadata alignment",
        len(metadata) == records
    )

    require(
        "Unique development requirement IDs",
        metadata["requirementID"].is_unique
    )

    require(
        "Nonblank development texts",
        all(
            isinstance(text, str) and text.strip()
            for text in texts
        )
    )

    # The authorized loader also returns development targets.
    # Tokenization does not use or export those targets.

    del batch

    ids_parts = []
    mask_parts = []
    original_lengths = []

    for start in range(0, records, BATCH_SIZE):

        texts_batch = texts[
            start:start + BATCH_SIZE
        ]

        original = tokenizer(
            texts_batch,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            verbose=False
        )

        lengths = [
            len(values)
            for values in original["input_ids"]
        ]

        encoded = tokenizer(
            texts_batch,
            add_special_tokens=True,
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
            return_attention_mask=True,
            return_tensors="np"
        )

        ids_parts.append(
            encoded["input_ids"].astype(np.int32)
        )

        mask_parts.append(
            encoded["attention_mask"].astype(np.int8)
        )

        original_lengths.extend(lengths)

    input_ids = np.concatenate(
        ids_parts,
        axis=0
    )

    attention_mask = np.concatenate(
        mask_parts,
        axis=0
    )

    original_lengths = np.asarray(
        original_lengths,
        dtype=int
    )

    retained_lengths = attention_mask.sum(axis=1)

    truncated = original_lengths > MAX_LENGTH

    require(
        "Input ID dimensions",
        input_ids.shape == (
            records, MAX_LENGTH
        )
    )

    require(
        "Attention mask dimensions",
        attention_mask.shape == input_ids.shape
    )

    require(
        "Binary attention masks",
        np.isin(attention_mask, [0, 1]).all()
    )

    require(
        "Valid token IDs",
        (
            (input_ids >= 0)
            & (input_ids < len(tokenizer))
        ).all()
    )

    require(
        "Retained token lengths",
        np.array_equal(
            retained_lengths,
            np.minimum(
                original_lengths,
                MAX_LENGTH
            )
        )
    )

    require(
        "Correct classification tokens",
        np.all(
            input_ids[:, 0]
            == tokenizer.cls_token_id
        )
    )

    require(
        "Correct separator tokens",
        np.all(
            input_ids[
                np.arange(records),
                retained_lengths - 1
            ]
            == tokenizer.sep_token_id
        )
    )

    require(
        "Correct padding tokens",
        np.all(
            input_ids[attention_mask == 0]
            == tokenizer.pad_token_id
        )
    )

    expected_mask = (
        np.arange(MAX_LENGTH)[None, :]
        < retained_lengths[:, None]
    )

    require(
        "Contiguous attention masks",
        np.array_equal(
            attention_mask.astype(bool),
            expected_mask
        )
    )

    alignment = metadata[[
        "requirementID",
        "projectID",
        "leakage_group"
    ]].copy()

    alignment.insert(
        0,
        "token_row_index",
        np.arange(records)
    )

    alignment["outer_fold"] = outer

    alignment["partition_role"] = "development"

    alignment["text_sha256"] = [
        text_hash(text)
        for text in texts
    ]

    alignment["original_token_count"] = (
        original_lengths
    )

    alignment["retained_token_count"] = (
        retained_lengths
    )

    alignment["truncated"] = truncated

    # --------------------------------------------------------
    # Cross-fold identity verification
    # --------------------------------------------------------

    for index, row in alignment.iterrows():

        requirement_id = row["requirementID"]

        identity = (
            str(row["projectID"]),
            str(row["leakage_group"]),
            row["text_sha256"],
            int(row["original_token_count"]),
            input_ids[index].tobytes(),
            attention_mask[index].tobytes()
        )

        if requirement_id in REPEATED_RECORDS:

            require(
                "Cross-fold token consistency",
                REPEATED_RECORDS[requirement_id]
                == identity
            )

        else:

            REPEATED_RECORDS[requirement_id] = (
                identity
            )

    profile = {

        "model_id": MODEL_ID,

        "outer_fold": outer,

        "development_records": records,

        "maximum_sequence_length": MAX_LENGTH,

        "minimum_original_tokens": int(
            original_lengths.min()
        ),

        "mean_original_tokens": float(
            original_lengths.mean()
        ),

        "median_original_tokens": float(
            np.median(original_lengths)
        ),

        "p95_original_tokens": float(
            np.percentile(original_lengths, 95)
        ),

        "maximum_original_tokens": int(
            original_lengths.max()
        ),

        "truncated_records": int(
            truncated.sum()
        ),

        "truncated_percentage": float(
            truncated.mean() * 100
        ),

        "removed_tokens": int(
            (
                original_lengths
                - retained_lengths
            ).sum()
        ),

        "execution_seconds": (
            perf_counter() - fold_start
        )
    }

    PROFILES.append(profile)

    FOLD_RESULTS.append({

        "outer_fold": outer,

        "input_ids": input_ids,

        "attention_mask": attention_mask,

        "alignment": alignment
    })

    print(
        f"Outer {outer} | "
        f"Records={records} | "
        f"Max tokens={original_lengths.max()} | "
        f"Truncated={truncated.sum()} "
        f"({truncated.mean() * 100:.2f}%) | PASS"
    )


# ============================================================
# FINAL POPULATION VALIDATION
# ============================================================

profile_frame = pd.DataFrame(PROFILES)

development_slots = int(
    profile_frame["development_records"].sum()
)

unique_requirements = len(REPEATED_RECORDS)

repeated_slots = (
    development_slots - unique_requirements
)

truncated_slots = int(
    profile_frame["truncated_records"].sum()
)

all_alignment = pd.concat(
    [
        item["alignment"]
        for item in FOLD_RESULTS
    ],
    ignore_index=True
)

unique_alignment = all_alignment.drop_duplicates(
    subset="requirementID"
)

unique_truncated = int(
    unique_alignment["truncated"].sum()
)

require(
    "Three outer folds completed",
    len(FOLD_RESULTS) == 3
)

require(
    "Development slot reconciliation",
    development_slots == 2573
)

require(
    "Unique requirement reconciliation",
    unique_requirements == 1587
)

require(
    "Repeated slot reconciliation",
    repeated_slots == 986
)


# ============================================================
# SAVE TOKENIZATION ARTIFACTS
# ============================================================

locked_folds = []

for item in FOLD_RESULTS:

    outer = item["outer_fold"]

    token_path = (
        TOKEN_DIR
        / f"10D_distilbert_outer_{outer:02d}_tokens.npz"
    )

    alignment_path = (
        TOKEN_DIR
        / f"10D_distilbert_outer_{outer:02d}_alignment.csv"
    )

    save_tokens(
        token_path,
        item["input_ids"],
        item["attention_mask"]
    )

    save_csv(
        alignment_path,
        item["alignment"]
    )

    with np.load(
        token_path,
        allow_pickle=False
    ) as restored:

        require(
            "Serialized input IDs reproduced",
            np.array_equal(
                restored["input_ids"],
                item["input_ids"]
            )
        )

        require(
            "Serialized attention masks reproduced",
            np.array_equal(
                restored["attention_mask"],
                item["attention_mask"]
            )
        )

    locked_folds.append({

        "outer_fold": outer,

        "development_records": len(
            item["alignment"]
        ),

        "maximum_sequence_length": MAX_LENGTH,

        "tokens": artifact(token_path),

        "alignment": artifact(alignment_path)
    })

save_csv(
    profile_path,
    profile_frame
)


# ============================================================
# TOKENIZATION LOCK
# ============================================================

lock = {

    "research_name": "DSHC",

    "phase": 13,

    "stage": "10D",

    "model_id": MODEL_ID,

    "analysis_role": "EXPLORATORY",

    "checkpoint_revision": REVISION,

    "maximum_sequence_length": MAX_LENGTH,

    "padding": "MAX_LENGTH",

    "truncation": True,

    "input_ids_dtype": "int32",

    "attention_mask_dtype": "int8",

    "approved_contract_sha256": CONTRACT_HASH,

    "loader_source_sha256": LOADER_HASH,

    "development_slots": development_slots,

    "unique_requirements": unique_requirements,

    "folds": locked_folds
}

save_json(
    lock_path,
    lock
)


# ============================================================
# RESEARCH MANIFEST
# ============================================================

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "stage": "10D",

    "script": Path(__file__).name,

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "analysis_role": "EXPLORATORY",

    "model_id": MODEL_ID,

    "checkpoint_revision": REVISION,

    "maximum_sequence_length": MAX_LENGTH,

    "development_folds": 3,

    "development_slots": development_slots,

    "unique_development_requirements": (
        unique_requirements
    ),

    "repeated_development_slots": repeated_slots,

    "truncated_development_slots": truncated_slots,

    "unique_truncated_requirements": unique_truncated,

    "tokenization_lock_sha256": sha256(lock_path),

    "development_targets_loaded_by_loader": True,

    "classification_targets_used_for_tokenization": False,

    "classification_targets_exported": False,

    "model_weights_loaded": False,

    "model_training_performed": False,

    "outer_test_content_loaded": False,

    "outer_test_outcomes_accessed": False,

    "reserved_calibration_accessed": False,

    "model_downloads_performed": False,

    "frozen_artifacts_modified": False,

    "validation_checks": CHECKS,

    "failed_validation_checks": 0,

    "execution_seconds": perf_counter() - START,

    "script_sha256": sha256(Path(__file__)),

    "verified_inputs": VERIFIED_INPUTS,

    "exported_artifacts": dict(EXPORTED_ARTIFACTS)
}

save_json(
    manifest_path,
    manifest
)


# ============================================================
# COMPACT FINAL REPORT
# ============================================================

print("\n" + "=" * 72)
print("10D | FINAL DISTILBERT TOKENIZATION SUMMARY")
print("=" * 72)

print(f"Outer folds completed           : 3")
print(f"Development slots              : {development_slots}")
print(f"Unique requirements            : {unique_requirements}")
print(f"Repeated development slots     : {repeated_slots}")
print(f"Maximum sequence length        : {MAX_LENGTH}")

print(
    "Maximum original token length  :",
    profile_frame["maximum_original_tokens"].max()
)

print(f"Truncated development slots    : {truncated_slots}")
print(f"Unique truncated requirements  : {unique_truncated}")

print(
    "Truncated slot percentage     : "
    f"{100 * truncated_slots / development_slots:.4f}%"
)

print(
    "Unique truncation percentage  : "
    f"{100 * unique_truncated / unique_requirements:.4f}%"
)

print("Tokenized input matrices       : 3")
print("Attention mask matrices        : 3")
print("Cross-fold token consistency   : PASS")
print(f"Validation checks              : {CHECKS}")
print("Failed validation checks       : 0")

print(
    "Execution seconds              : "
    f"{perf_counter() - START:.2f}"
)

print("\nRESEARCH STATUS")

print("DistilBERT tokenizer            : VERIFIED")
print("Development tokenization       : COMPLETED")
print("Tokenization artifacts          : LOCKED")
print("Sequence-length audit           : COMPLETED")
print("Development targets exported    : NO")
print("Model weights loaded            : NO")
print("Empirical training performed    : NO")
print("Outer test outcomes accessed    : NO")
print("Frozen artifacts modified       : NO")

print("\nTOKENIZATION LOCK CHECKSUM")
print(sha256(lock_path))

print("\nMANIFEST CHECKSUM")
print(sha256(manifest_path))

print("=" * 72)
print("10D | DISTILBERT TOKENIZATION COMPLETED")
print("=" * 72)
