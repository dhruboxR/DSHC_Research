from pathlib import Path
import os
import sys
import json
import time
import hashlib
import gc

# Offline operation: no pretrained model downloads.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer


# ============================================================
# 09A | PATHS AND CONSTANTS
# ============================================================

START = time.perf_counter()

ROOT = Path(__file__).resolve().parents[3]

ADV = ROOT / "experiments/advanced_research"

V = ADV / "outputs/validated"

T = ADV / "outputs/tables"

CACHE = Path.home() / ".cache/huggingface/hub"

MANIFEST = (

    V / "09A_frozen_encoder_synthetic_preflight_manifest.json"
)

PROFILE = (

    T / "09A_frozen_encoder_synthetic_profiles.csv"
)

CHECKPOINT_PROFILE = (

    T / "09A_verified_encoder_checkpoint_files.csv"
)

CHECKS = 0

VERIFIED = {}

SAVED = []

SEQUENCE_LENGTH = 128

CHECKPOINTS = {

    "MINILM": {

        "directory":
            "models--sentence-transformers--all-MiniLM-L6-v2",

        "revision":
            "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",

        "dimensions": 384,

        "registered_files": 11,

        "classifiers": ["A03", "A04"]
    },

    "DISTILBERT": {

        "directory":
            "models--distilbert--distilbert-base-uncased",

        "revision":
            "12040accade4e8a0f71eabdb258fecc2e7e948be",

        "dimensions": 768,

        "registered_files": 5,

        "classifiers": ["A05"]
    }
}

# Artificial requirements written only for system verification.
# No empirical requirement records are loaded.

TEXTS = [

    "The system shall authenticate registered users.",

    "The application shall respond within two seconds.",

    "The interface shall provide accessible navigation tools.",

    "The service shall preserve confidential account information.",

    "The system shall authenticate registered users."
]


# ============================================================
# 1. INTEGRITY UTILITIES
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


def verify(path, expected):

    path = Path(path)

    require(

        f"Required file exists: {path.name}",

        path.is_file()
    )

    require(

        f"Checksum verified: {path.name}",

        sha256(path) == expected
    )

    VERIFIED[str(path)] = expected

    return path


def read_json(path):

    return json.loads(
        path.read_text()
    )


def artifact(path):

    return {

        "path": str(path.relative_to(ROOT)),

        "sha256": sha256(path)
    }


def save_csv(path, frame):

    frame.to_csv(

        path,

        index=False,

        mode="x"
    )

    SAVED.append(path)


def save_json(path, document):

    with path.open("x", encoding="utf-8") as handle:

        json.dump(

            document,

            handle,

            indent=2,

            allow_nan=False
        )

    SAVED.append(path)


def is_digest(value):

    return (

        isinstance(value, str)

        and len(value) == 64

        and all(

            char in "0123456789abcdef"

            for char in value.lower()
        )
    )


print("=" * 72)

print("DSHC RESEARCH")

print("PHASE 13 | ADVANCED DSHC RESEARCH")

print("09A | FROZEN ENCODER SYNTHETIC PREFLIGHT")

print("=" * 72)

for directory in [V, T]:

    directory.mkdir(

        parents=True,

        exist_ok=True
    )

for path in [

    MANIFEST,

    PROFILE,

    CHECKPOINT_PROFILE
]:

    require(

        f"Output not previously generated: {path.name}",

        not path.exists()
    )


# ============================================================
# 2. VERIFY INHERITED EXPERIMENTAL APPROVAL
# ============================================================

expected_manifests = {

    "07C_model_specific_protocol_manifest.json":
        "33f20a96143a9b1a54d1f6515a562fd26"
        "c75f7d5085bb25e235ca40066550cac",

    "07D_final_protocol_approval_manifest.json":
        "126bb3222963d9886fb2b0f925eb5a2b9"
        "4454009f04eef844e7016735ac44fbb",

    "08E_final_traditional_classifier_refitting_manifest.json":
        "9748d972343ead0c5ab47b3bbb6c73e19"
        "b8d20f549fb6655ec72ca61b9728ec0"
}

documents = []

for filename, digest in expected_manifests.items():

    path = V / filename

    # Resolve a different historical filename only when
    # the exact original checksum identifies the artifact.

    if not path.is_file():

        matches = [

            item

            for item in V.glob("*.json")

            if sha256(item) == digest
        ]

        require(

            f"Unique original manifest: {filename}",

            len(matches) == 1
        )

        path = matches[0]

    documents.append(

        read_json(

            verify(path, digest)
        )
    )

verify(

    V / "08E_traditional_classifier_training_lock.json",

    "9836db3cb277caec5632ebbae72f8df18"
    "13e1108e6c713120adca38c49bc99eb"
)


def recover_config(digest):

    matches = [

        path

        for path in (ADV / "configs").rglob("*.json")

        if sha256(path) == digest
    ]

    require(

        "Unique original experimental configuration",

        len(matches) == 1
    )

    return read_json(

        verify(matches[0], digest)
    )


model_protocol = recover_config(

    "734a2d7e4b199c92492858e4878ad8813"
    "85e0f284d9eb526ce18769a77a13399"
)

approved_protocol = recover_config(

    "d4c37d4e2288d3949e74c803d7a12b8ff"
    "ef85a2ca5fd267b66303ace48c9e01a"
)

print("\nOriginal experimental protocol: VERIFIED")

print("Traditional classifier training lock: VERIFIED")

print("Synthetic inference authorization: VERIFIED")


# ============================================================
# 3. RECOVER ORIGINAL CHECKPOINT CHECKSUM REFERENCES
# ============================================================

references = []


def recover_references(value, trail=(), context=""):

    if isinstance(value, dict):

        direct_strings = [

            item

            for item in value.values()

            if isinstance(item, str)
        ]

        current_context = " ".join(

            [context, *trail, *direct_strings]
        ).lower()

        digest = value.get("sha256")

        if is_digest(digest):

            names = [

                value.get("path"),

                value.get("file"),

                value.get("filename"),

                value.get("relative_path"),

                value.get("snapshot_relative_path"),

                value.get("name")
            ]

            if trail:

                names.append(trail[-1])

            for name in names:

                if isinstance(name, str):

                    references.append(

                        (name, digest, current_context)
                    )

        for key, item in value.items():

            if is_digest(item):

                references.append(

                    (key, item, current_context)
                )

            elif isinstance(item, (dict, list)):

                recover_references(

                    item,

                    (*trail, str(key)),

                    current_context
                )

    elif isinstance(value, list):

        for item in value:

            recover_references(

                item,

                trail,

                context
            )


for document in [

    documents[0],

    model_protocol
]:

    recover_references(document)


def expected_checkpoint_digest(
    file,
    snapshot,
    family,
    revision
):

    relative_name = file.relative_to(snapshot).as_posix()

    exact = set()

    scoped = set()

    family_scoped = set()

    for name, digest, context in references:

        name = name.replace("\\", "/")

        if name == str(file):

            exact.add(digest)

        matches_relative = (

            name == relative_name

            or name.endswith("/" + relative_name)
        )

        if not matches_relative:
            continue

        if (

            revision.lower() in context

            or revision.lower() in name.lower()
        ):

            scoped.add(digest)

        elif family.lower() in context:

            family_scoped.add(digest)

    expected = exact or scoped or family_scoped

    require(

        "Unique registered checkpoint checksum: "

        f"{family}/{relative_name}",

        len(expected) == 1
    )

    return next(iter(expected))


# ============================================================
# 4. VERIFY LOCAL CHECKPOINTS
# ============================================================

checkpoint_rows = []

snapshots = {}

for family, config in CHECKPOINTS.items():

    snapshot = (

        CACHE

        / config["directory"]

        / "snapshots"

        / config["revision"]
    )

    require(

        f"Registered local snapshot exists: {family}",

        snapshot.is_dir()
    )

    files = sorted(

        path

        for path in snapshot.rglob("*")

        if path.is_file()
    )

    require(

        f"Original checkpoint file inventory: {family}",

        len(files) == config["registered_files"]
    )

    for path in files:

        expected = expected_checkpoint_digest(

            path,

            snapshot,

            family,

            config["revision"]
        )

        verify(path, expected)

        checkpoint_rows.append({

            "checkpoint_family": family,

            "revision": config["revision"],

            "relative_file":

                path.relative_to(snapshot).as_posix(),

            "path": str(path),

            "size_bytes": path.stat().st_size,

            "sha256": expected
        })

    snapshots[family] = snapshot

    print(

        f"{family} | "

        f"Files={len(files)} | "

        f"Revision={config['revision']} | VERIFIED"
    )


# ============================================================
# 5. COMPUTATIONAL PREFLIGHT
# ============================================================

require(

    "CUDA available for synthetic encoder inference",

    torch.cuda.is_available()
)

torch.set_num_threads(1)

torch.manual_seed(42)

DEVICE = torch.device("cuda:0")

gpu_name = torch.cuda.get_device_name(DEVICE)

print("\nCOMPUTATIONAL PROFILE")

print("GPU:", gpu_name)

print("PyTorch:", torch.__version__)

print("CUDA:", torch.version.cuda)

print("Synthetic requirements:", len(TEXTS))

print("Diagnostic sequence length:", SEQUENCE_LENGTH)


# ============================================================
# 6. SYNTHETIC VALIDATION UTILITIES
# ============================================================

def validate_embeddings(family, first, repeated, single):

    expected_dimensions = CHECKPOINTS[family]["dimensions"]

    require(

        f"{family}: correct embedding shape",

        first.shape == (len(TEXTS), expected_dimensions)
    )

    require(

        f"{family}: finite embedding values",

        np.isfinite(first).all()

        and np.isfinite(repeated).all()
    )

    norms = np.linalg.norm(

        first,

        axis=1
    )

    require(

        f"{family}: nonzero embeddings",

        (norms > 0).all()
    )

    require(

        f"{family}: L2-normalized diagnostic output",

        np.allclose(

            norms,

            1.0,

            atol=1e-5
        )
    )

    require(

        f"{family}: repeated inference consistency",

        np.allclose(

            first,

            repeated,

            atol=1e-6,

            rtol=1e-5
        )
    )

    require(

        f"{family}: duplicate text embedding consistency",

        np.allclose(

            first[0],

            first[-1],

            atol=1e-6,

            rtol=1e-5
        )
    )

    require(

        f"{family}: batch-size consistency",

        np.allclose(

            first[0],

            single[0],

            atol=5e-5,

            rtol=5e-5
        )
    )

    require(

        f"{family}: distinct input representations",

        not np.allclose(

            first[0],

            first[1]
        )
    )

    return {

        "embedding_dimensions": expected_dimensions,

        "synthetic_records": len(first),

        "finite_embeddings": True,

        "mean_embedding_norm": float(norms.mean()),

        "maximum_repeat_difference": float(

            np.max(np.abs(first - repeated))
        ),

        "maximum_duplicate_difference": float(

            np.max(np.abs(first[0] - first[-1]))
        ),

        "maximum_batch_difference": float(

            np.max(np.abs(first[0] - single[0]))
        ),

        "duplicate_cosine_similarity": float(

            np.dot(first[0], first[-1])
        ),

        "distinct_cosine_similarity": float(

            np.dot(first[0], first[1])
        ),

        "embedding_sha256": hashlib.sha256(

            first.astype("<f4").tobytes()

        ).hexdigest()
    }


# ============================================================
# 7. MINILM SYNTHETIC INFERENCE
# ============================================================

print("\nStarting MiniLM synthetic inference")

gc.collect()

torch.cuda.empty_cache()

torch.cuda.reset_peak_memory_stats(DEVICE)

started = time.perf_counter()

encoder = SentenceTransformer(

    str(snapshots["MINILM"]),

    device=str(DEVICE),

    local_files_only=True,

    trust_remote_code=False
)

encoder.eval()

encoder.requires_grad_(False)

encoder.max_seq_length = SEQUENCE_LENGTH

require(

    "MiniLM parameters frozen",

    not any(

        parameter.requires_grad

        for parameter in encoder.parameters()
    )
)


def encode_minilm(texts, batch_size):

    with torch.inference_mode():

        result = encoder.encode(

            texts,

            batch_size=batch_size,

            show_progress_bar=False,

            convert_to_numpy=True,

            normalize_embeddings=True
        )

    return np.asarray(

        result,

        dtype=np.float32
    )


first = encode_minilm(TEXTS, 4)

repeated = encode_minilm(TEXTS, 4)

single = encode_minilm([TEXTS[0]], 1)

torch.cuda.synchronize(DEVICE)

minilm_profile = validate_embeddings(

    "MINILM",

    first,

    repeated,

    single
)

minilm_profile.update({

    "checkpoint_family": "MINILM",

    "revision": CHECKPOINTS["MINILM"]["revision"],

    "classifier_models": "A03,A04",

    "pooling": "CHECKPOINT_SENTENCE_TRANSFORMER_POOLING",

    "diagnostic_sequence_length": SEQUENCE_LENGTH,

    "normalized_diagnostic_embeddings": True,

    "encoder_parameters": sum(

        parameter.numel()

        for parameter in encoder.parameters()
    ),

    "peak_allocated_gpu_mib":

        torch.cuda.max_memory_allocated(DEVICE) / 1024**2,

    "peak_reserved_gpu_mib":

        torch.cuda.max_memory_reserved(DEVICE) / 1024**2,

    "execution_seconds": time.perf_counter() - started,

    "synthetic_inference_status": "PASS"
})

print(

    "MiniLM | "

    f"Dimensions={first.shape[1]} | "

    "Repeated inference=PASS | "

    "GPU inference=PASS"
)

del encoder

del first, repeated, single

gc.collect()

torch.cuda.empty_cache()


# ============================================================
# 8. DISTILBERT SYNTHETIC INFERENCE
# ============================================================

print("\nStarting DistilBERT synthetic inference")

torch.cuda.reset_peak_memory_stats(DEVICE)

started = time.perf_counter()

tokenizer = AutoTokenizer.from_pretrained(

    str(snapshots["DISTILBERT"]),

    local_files_only=True,

    trust_remote_code=False
)

encoder = AutoModel.from_pretrained(

    str(snapshots["DISTILBERT"]),

    local_files_only=True,

    trust_remote_code=False
)

encoder.to(DEVICE)

encoder.eval()

encoder.requires_grad_(False)

require(

    "DistilBERT parameters frozen",

    not any(

        parameter.requires_grad

        for parameter in encoder.parameters()
    )
)


def encode_distilbert(texts, batch_size):

    outputs = []

    with torch.inference_mode():

        for start in range(0, len(texts), batch_size):

            batch = texts[start:start + batch_size]

            tokens = tokenizer(

                batch,

                padding=True,

                truncation=True,

                max_length=SEQUENCE_LENGTH,

                return_tensors="pt"
            )

            tokens = {

                key: value.to(DEVICE)

                for key, value in tokens.items()
            }

            result = encoder(**tokens)

            hidden = result.last_hidden_state

            attention = tokens["attention_mask"]

            mask = attention.unsqueeze(-1).to(
                hidden.dtype
            )

            pooled = (

                (hidden * mask).sum(dim=1)

                / mask.sum(dim=1).clamp(min=1)
            )

            pooled = F.normalize(

                pooled,

                p=2,

                dim=1
            )

            outputs.append(

                pooled.cpu().numpy()
            )

    return np.concatenate(

        outputs,

        axis=0
    ).astype(np.float32)


first = encode_distilbert(TEXTS, 4)

repeated = encode_distilbert(TEXTS, 4)

single = encode_distilbert([TEXTS[0]], 1)

torch.cuda.synchronize(DEVICE)

distilbert_profile = validate_embeddings(

    "DISTILBERT",

    first,

    repeated,

    single
)

distilbert_profile.update({

    "checkpoint_family": "DISTILBERT",

    "revision": CHECKPOINTS["DISTILBERT"]["revision"],

    "classifier_models": "A05",

    "pooling": "ATTENTION_MASKED_MEAN",

    "diagnostic_sequence_length": SEQUENCE_LENGTH,

    "normalized_diagnostic_embeddings": True,

    "encoder_parameters": sum(

        parameter.numel()

        for parameter in encoder.parameters()
    ),

    "peak_allocated_gpu_mib":

        torch.cuda.max_memory_allocated(DEVICE) / 1024**2,

    "peak_reserved_gpu_mib":

        torch.cuda.max_memory_reserved(DEVICE) / 1024**2,

    "execution_seconds": time.perf_counter() - started,

    "synthetic_inference_status": "PASS"
})

print(

    "DistilBERT | "

    f"Dimensions={first.shape[1]} | "

    "Repeated inference=PASS | "

    "GPU inference=PASS"
)

del encoder, tokenizer

del first, repeated, single

gc.collect()

torch.cuda.empty_cache()


# ============================================================
# 9. CONFIRM ORIGINAL CHECKPOINTS UNCHANGED
# ============================================================

for row in checkpoint_rows:

    verify(

        Path(row["path"]),

        row["sha256"]
    )

profiles = pd.DataFrame([

    minilm_profile,

    distilbert_profile
])

checkpoints = pd.DataFrame(
    checkpoint_rows
)

require(

    "Both frozen encoder families verified",

    len(profiles) == 2

    and profiles["synthetic_inference_status"].eq("PASS").all()
)

save_csv(

    PROFILE,

    profiles
)

save_csv(

    CHECKPOINT_PROFILE,

    checkpoints
)


# ============================================================
# 10. SCIENTIFIC MANIFEST
# ============================================================

elapsed = time.perf_counter() - START

manifest_document = {

    "stage": "09A",

    "description":

        "Frozen contextual encoder synthetic preflight",

    "analysis_role": "SYNTHETIC_ONLY",

    "encoder_families": 2,

    "classifier_candidates": ["A03", "A04", "A05"],

    "checkpoint_files_verified": len(checkpoints),

    "synthetic_requirements_per_encoder": len(TEXTS),

    "synthetic_inference_status": "PASS",

    "diagnostic_sequence_length": SEQUENCE_LENGTH,

    "diagnostic_normalization": "L2",

    "diagnostic_settings_are_empirical_protocol": False,

    "gpu": gpu_name,

    "model_downloads": False,

    "empirical_dataset_loaded": False,

    "empirical_embeddings_generated": False,

    "model_training_performed": False,

    "encoder_parameters_updated": False,

    "outer_test_outcomes_accessed": False,

    "reserved_calibration_accessed": False,

    "empirical_training_authorized": False,

    "validation_checks": CHECKS,

    "failed_validation_checks": 0,

    "execution_seconds": elapsed,

    "verified_inputs": VERIFIED,

    "encoder_profiles": [

        minilm_profile,

        distilbert_profile
    ],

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
# 11. FINAL TERMINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)

print("09A | FINAL FROZEN ENCODER PREFLIGHT SUMMARY")

print("=" * 72)

print("Encoder families verified      : 2")

print("Classifier candidates          : 3")

print("Checkpoint files verified      :", len(checkpoints))

print("Synthetic records per encoder  :", len(TEXTS))

print("MiniLM embedding dimensions    : 384")

print("DistilBERT embedding dimensions: 768")

print("GPU inference checks           : 2/2 PASS")

print("Repeated inference checks      : 2/2 PASS")

print("Batch consistency checks       : 2/2 PASS")

print("Validation checks              :", CHECKS)

print("Failed validation checks       : 0")

print(f"Execution seconds              : {elapsed:.2f}")


print("\nSYNTHETIC ENCODER PROFILES")

print(

    profiles[

        [

            "checkpoint_family",

            "embedding_dimensions",

            "encoder_parameters",

            "maximum_repeat_difference",

            "maximum_batch_difference",

            "peak_allocated_gpu_mib",

            "peak_reserved_gpu_mib",

            "execution_seconds",

            "synthetic_inference_status"
        ]

    ].to_string(

        index=False,

        float_format=lambda value: f"{value:.6f}"
    )
)

print("\nRESEARCH STATUS")

print("Traditional classifiers         : LOCKED")

print("Frozen checkpoint integrity     : VERIFIED")

print("Frozen encoder synthetic pilots : COMPLETED")

print("Empirical embedding extraction  : PENDING")

print("Empirical training authorization: PENDING")

print("Model downloads                 : NO")

print("Empirical dataset loaded        : NO")

print("Model training                  : NO")

print("Encoder parameters updated      : NO")

print("Outer test outcomes accessed    : NO")

print("Frozen artifacts modified       : NO")

print("\nMANIFEST CHECKSUM")

print(sha256(MANIFEST))

print("=" * 72)

print("09A | FROZEN ENCODER SYNTHETIC PREFLIGHT COMPLETED")

print("=" * 72)
