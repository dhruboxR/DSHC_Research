from pathlib import Path

import os
import sys
import ast
import json
import hashlib
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.dont_write_bytecode = True

import importlib.util

import numpy as np
import pandas as pd
import torch

from transformers import AutoTokenizer, AutoModel


# ============================================================
# 09C2 | PATHS AND CONSTANTS
# ============================================================

START = time.perf_counter()

ROOT = Path(__file__).resolve().parents[3]

ADV = ROOT / "experiments/advanced_research"

HIST = ROOT / "experiments/research_extension"

HV = HIST / "outputs/validated"

HE = HIST / "outputs/embeddings/contextual/development"

S = ADV / "scripts"

V = ADV / "outputs/validated"

T = ADV / "outputs/tables"

C = ADV / "configs"

E = ADV / "outputs/embeddings/DISTILBERT/reproduction"

CACHE = Path.home() / ".cache/huggingface/hub"

MANIFEST = (

    V / "09C2_historical_distilbert_reproduction_manifest.json"
)

PROFILE = (

    T / "09C2_historical_distilbert_reproduction_profiles.csv"
)

DIMENSIONS = 768

TOLERANCE = 1e-6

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
# 1. INITIAL VALIDATION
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


print("=" * 72)

print("DSHC RESEARCH")

print("PHASE 13 | ADVANCED DSHC RESEARCH")

print("09C2 | HISTORICAL DISTILBERT REPRODUCTION")

print("=" * 72)


# ============================================================
# 2. RECOVER VERIFIED DEVELOPMENT UTILITIES
# ============================================================

c1_manifest_path = (

    V / "09C1_minilm_development_embedding_manifest.json"
)

require(

    "Original MiniLM extraction manifest integrity",

    sha256(c1_manifest_path)

    == (
        "1a928d0e86ca232cb698f0ad2f241fbe"
        "5a10dbab59d2ebca9cda71d13aeb6729"
    )
)

c1_manifest = json.loads(

    c1_manifest_path.read_text()
)

c1_source = (

    S / "09C1_minilm_development_embedding_extraction.py"
)

require(

    "Original extraction source integrity",

    sha256(c1_source)

    == c1_manifest["source_script"]["sha256"]
)

names = {

    "require",

    "sha256",

    "relative",

    "verify",

    "read_json",

    "artifact",

    "save_json",

    "save_csv",

    "save_array",

    "recover_development_text"
}

tree = ast.parse(

    c1_source.read_text()
)

functions = [

    node

    for node in tree.body

    if isinstance(node, ast.FunctionDef)

    and node.name in names
]

require(

    "Verified extraction utility set",

    {node.name for node in functions} == names
)

exec(

    compile(

        ast.Module(

            body=functions,

            type_ignores=[]
        ),

        str(c1_source),

        "exec"
    ),

    globals()
)

verify(

    c1_source,

    c1_manifest["source_script"]["sha256"]
)

verify(

    c1_manifest_path,

    "1a928d0e86ca232cb698f0ad2f241fbe"
    "5a10dbab59d2ebca9cda71d13aeb6729"
)

for directory in [V, T, E]:

    directory.mkdir(

        parents=True,

        exist_ok=True
    )

destinations = [

    MANIFEST,

    PROFILE
]

for fold in FOLDS:

    destinations.extend([

        E / (

            f"09C2_distilbert_outer_{fold:02d}"

            "_reproduced_embeddings.npy"
        ),

        E / (

            f"09C2_distilbert_outer_{fold:02d}"

            "_reproduced_alignment.csv"
        )
    ])

for path in destinations:

    require(

        f"Output not previously generated: {path.name}",

        not path.exists()
    )


# ============================================================
# 3. VERIFY ORIGINAL EMPIRICAL AUTHORIZATION
# ============================================================

contract = read_json(

    verify(

        C / "09B_contextual_empirical_training_contract.json",

        "c415302a8a70d6ad3d038b7f8fb8e0fa"
        "175224a2b206f3f69b97d8925fbf4a14"
    )
)

verify(

    V / "09B_contextual_empirical_protocol_manifest.json",

    "4081187d7da8ce2524155e367dcc36eaf"
    "91074a48184fcc2faffa96110d85019"
)

require(

    "Approved empirical contract",

    contract["protocol_status"] == "APPROVED"
)

require(

    "Historical reproduction gate required",

    contract["historical_distilbert_reproduction_gate"]["required"]

    is True
)

require(

    "A05 conditional authorization preserved",

    contract["model_authorization"]["A05"]

    == "CONDITIONAL_ON_HISTORICAL_REPRODUCTION_PASS"
)

safeguards = contract["operational_safeguards"]

for restriction in [

    "encoder_fine_tuning_allowed",

    "encoder_parameter_updates_allowed",

    "outer_test_embedding_extraction_allowed",

    "outer_test_outcome_access_allowed",

    "reserved_calibration_access_allowed"
]:

    require(

        f"Original experimental safeguard: {restriction}",

        safeguards[restriction] is False
    )

print("\nContextual reproduction authorization: VERIFIED")


# ============================================================
# 4. VERIFY ORIGINAL PHASE 11 ARTIFACTS
# ============================================================

historical_digests = {

    "06A_contextual_encoder_preflight_manifest.json":

        "5cd9814a25d9e3aebb5fc441cef3e57ca"
        "1e6be80a6c38f3a460adb9861a728fe",

    "06B_development_contextual_embedding_manifest.json":

        "f31ae5070afc8b37e488fc73585add0fb4"
        "e838d44941031459c744b0d3437a76",

    "06B_development_embedding_lock.json":

        "fdf384331380bccea3d784fc2baacb45c"
        "85470fb04032c10ddd742a7bced35ff"
}

historical_documents = {}

for filename, digest in historical_digests.items():

    historical_documents[filename] = read_json(

        verify(

            HV / filename,

            digest
        )
    )


def recover_inventory(value):

    inventory = {}

    def add(name, digest):

        if (

            isinstance(name, str)

            and isinstance(digest, str)

            and len(digest) == 64
        ):

            inventory.setdefault(

                name,

                set()
            ).add(digest)

    def walk(item):

        if isinstance(item, dict):

            if "path" in item and "sha256" in item:

                add(

                    item["path"],

                    item["sha256"]
                )

            for key, nested in item.items():

                if isinstance(nested, str):

                    if len(nested) == 64:

                        add(key, nested)

                elif isinstance(nested, dict):

                    if "sha256" in nested:

                        add(

                            key,

                            nested["sha256"]
                        )

                    walk(nested)

                elif isinstance(nested, list):

                    walk(nested)

        elif isinstance(item, list):

            for nested in item:

                walk(nested)

    walk(value)

    return inventory


inventories = [

    recover_inventory(document)

    for document in historical_documents.values()
]

lock_inventory = recover_inventory(

    historical_documents[

        "06B_development_embedding_lock.json"
    ]
)


def verified_historical_source(path, inventories):

    path = Path(path).resolve()

    expected = set()

    for inventory in inventories:

        for name, digests in inventory.items():

            candidate = Path(name)

            if (

                candidate.resolve() == path

                or (ROOT / candidate).resolve() == path

                or (HIST / candidate).resolve() == path
            ):

                expected.update(digests)

    require(

        f"Unique registered historical checksum: {path.name}",

        len(expected) == 1
    )

    return verify(

        path,

        next(iter(expected))
    )


print("Phase 11 historical encoder provenance: PASS")


# ============================================================
# 5. RECOVER THE ORIGINAL EXTRACTION PROTOCOL
# ============================================================

registered_json_files = set()

for inventory in inventories:

    for name in inventory:

        candidate = Path(name)

        if candidate.suffix != ".json":
            continue

        if not any(

            term in candidate.name.lower()

            for term in [

                "encoder",

                "contextual",

                "embedding",

                "protocol"
            ]
        ):

            continue

        for path in [

            ROOT / candidate,

            HIST / candidate
        ]:

            if path.is_file():

                registered_json_files.add(

                    path.resolve()
                )


def find_encoder_protocol(value):

    matches = []

    if isinstance(value, dict):

        if {

            "pooling",

            "maximum_sequence_length",

            "batch_size"

        } <= set(value):

            if value["pooling"] == "attention_masked_mean":

                matches.append(value)

        for nested in value.values():

            matches.extend(

                find_encoder_protocol(nested)
            )

    elif isinstance(value, list):

        for nested in value:

            matches.extend(

                find_encoder_protocol(nested)
            )

    return matches


protocol_candidates = {}

for path in sorted(registered_json_files):

    document = read_json(

        verified_historical_source(

            path,

            inventories
        )
    )

    for candidate in find_encoder_protocol(document):

        key = json.dumps(

            candidate,

            sort_keys=True
        )

        protocol_candidates[key] = path

require(

    "Unique original historical encoder protocol",

    len(protocol_candidates) == 1
)

protocol_key = next(iter(protocol_candidates))

protocol = json.loads(protocol_key)

protocol_path = protocol_candidates[protocol_key]

MAX_LENGTH = int(

    protocol["maximum_sequence_length"]
)

BATCH_SIZE = int(

    protocol["batch_size"]
)

require(

    "Valid original sequence and batch settings",

    MAX_LENGTH > 0

    and BATCH_SIZE > 0
)

require(

    "Original attention-masked mean pooling",

    protocol["pooling"] == "attention_masked_mean"
)

print("\nHISTORICAL REPRESENTATION SETTINGS")

print("Original protocol:", relative(protocol_path))

print("Maximum sequence length:", MAX_LENGTH)

print("Batch size:", BATCH_SIZE)

print("Pooling:", protocol["pooling"])

print("Padding: MAX_LENGTH")

print("Normalization: L2")

print("Numerical tolerance:", TOLERANCE)


# ============================================================
# 6. VERIFY HISTORICAL DISTILBERT CHECKPOINT
# ============================================================

checkpoint = contract[

    "registered_checkpoints"

]["DISTILBERT"]

REVISION = checkpoint["revision"]

require(

    "Exact historical checkpoint revision",

    REVISION

    == historical_documents[

        "06B_development_contextual_embedding_manifest.json"

    ]["checkpoint_revision"]
)

snapshot = (

    CACHE

    / "models--distilbert--distilbert-base-uncased"

    / "snapshots"

    / REVISION
)

require(

    "Original local DistilBERT snapshot available",

    snapshot.is_dir()
)

checkpoint_files = checkpoint["file_inventory"]

require(

    "Complete registered checkpoint inventory",

    len(checkpoint_files) == 5
)

require(

    "Exact checkpoint file names",

    {

        path.relative_to(snapshot).as_posix()

        for path in snapshot.rglob("*")

        if path.is_file()
    }

    == {

        item["path"]

        for item in checkpoint_files
    }
)

for item in checkpoint_files:

    verify(

        snapshot / item["path"],

        item["sha256"]
    )

print("\nHistorical DistilBERT checkpoint: VERIFIED")


# ============================================================
# 7. RECOVER GUARDED DEVELOPMENT LOADER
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

verify(

    loader_source,

    traditional_manifest["verified_inputs"][

        relative(loader_source)
    ]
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

    "dshc_guarded_loader_09c2",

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
# 8. LOAD FROZEN DISTILBERT ENCODER
# ============================================================

require(

    "CUDA available",

    torch.cuda.is_available()
)

torch.manual_seed(42)

torch.set_num_threads(1)

device = torch.device("cuda:0")

tokenizer = AutoTokenizer.from_pretrained(

    str(snapshot),

    local_files_only=True,

    trust_remote_code=False
)

encoder = AutoModel.from_pretrained(

    str(snapshot),

    local_files_only=True,

    trust_remote_code=False
)

encoder.to(device)

encoder.eval()

encoder.requires_grad_(False)

require(

    "Original frozen encoder state",

    not any(

        parameter.requires_grad

        for parameter in encoder.parameters()
    )
)

print("\nFrozen DistilBERT encoder: LOADED")

print("GPU:", torch.cuda.get_device_name(device))


# ============================================================
# 9. REPRODUCE ORIGINAL 06B ENCODING FUNCTION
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

    require(

        "Embedding batch dimensions",

        embeddings.shape == (

            len(texts),

            DIMENSIONS
        )
    )

    require(

        "Embedding batch finite",

        np.isfinite(embeddings).all()
    )

    return embeddings, lengths


# ============================================================
# 10. REPRODUCE ALL HISTORICAL DEVELOPMENT MATRICES
# ============================================================

profiles = []

reproduced_artifacts = []

print("\nStarting historical development reproduction")

for fold in FOLDS:

    started = time.perf_counter()

    torch.cuda.reset_peak_memory_stats(device)

    historical_matrix_path = (

        HE

        / f"06B_contextual_embeddings_outer_{fold:02d}.npy"
    )

    historical_metadata_path = (

        HE

        / f"06B_contextual_metadata_outer_{fold:02d}.csv"
    )

    verify_matrix = verified_historical_source(

        historical_matrix_path,

        [lock_inventory]
    )

    verify_metadata = verified_historical_source(

        historical_metadata_path,

        [lock_inventory]
    )

    original = np.load(

        verify_matrix,

        allow_pickle=False
    )

    historical_metadata = pd.read_csv(

        verify_metadata,

        dtype={key: str for key in KEYS}
    )

    require(

        "Original historical embedding dimensions",

        original.shape

        == (EXPECTED_RECORDS[fold], DIMENSIONS)
    )

    require(

        "Historical embedding numerical integrity",

        np.isfinite(original).all()
    )

    require(

        "Historical row identity integrity",

        len(historical_metadata) == len(original)

        and historical_metadata["requirementID"].is_unique
    )

    for column in [

        "embedding_row_index",

        "embedding_row",

        "row_index"
    ]:

        if column in historical_metadata:

            require(

                "Original embedding row ordering",

                np.array_equal(

                    historical_metadata[column].to_numpy(dtype=int),

                    np.arange(len(original))
                )
            )

    loader = GuardedDevelopmentLoader(fold)

    metadata, texts = recover_development_text(

        loader,

        fold
    )

    metadata = metadata.copy()

    metadata["requirementText"] = texts

    metadata["requirementID"] = (

        metadata["requirementID"].astype(str)
    )

    require(

        "Exact historical development requirement population",

        set(metadata["requirementID"])

        == set(historical_metadata["requirementID"])
    )

    aligned = (

        metadata.set_index("requirementID")

        .loc[historical_metadata["requirementID"]]

        .reset_index()
    )

    for key in KEYS:

        if key in historical_metadata:

            require(

                f"Historical identity alignment: {key}",

                aligned[key].astype(str).tolist()

                == historical_metadata[key].astype(str).tolist()
            )

    aligned_texts = aligned[

        "requirementText"

    ].tolist()

    matrices = []

    token_lengths = []

    for start in range(

        0,

        len(aligned_texts),

        BATCH_SIZE
    ):

        batch = aligned_texts[

            start:start + BATCH_SIZE
        ]

        embeddings, lengths = encode_texts(batch)

        matrices.append(embeddings)

        token_lengths.extend(lengths.tolist())

    reproduced = np.concatenate(

        matrices,

        axis=0
    ).astype(np.float32)

    require(

        "Historical representation shape reproduced",

        reproduced.shape == original.shape
    )

    norms = np.linalg.norm(

        reproduced,

        axis=1
    )

    require(

        "Historical normalized embedding reproduction",

        np.allclose(

            norms,

            1.0,

            atol=1e-5
        )
    )

    difference = np.abs(

        original.astype(np.float64)

        - reproduced.astype(np.float64)
    )

    max_difference = float(difference.max())

    mean_difference = float(difference.mean())

    rmse = float(

        np.sqrt(

            np.mean(difference ** 2)
        )
    )

    cosine = (

        original.astype(np.float64)

        * reproduced.astype(np.float64)

    ).sum(axis=1)

    cosine = cosine / (

        np.linalg.norm(

            original.astype(np.float64),

            axis=1
        )

        * np.linalg.norm(

            reproduced.astype(np.float64),

            axis=1
        )
    )

    bitwise_equal = (

        original.dtype == reproduced.dtype

        and original.tobytes() == reproduced.tobytes()
    )

    torch.cuda.synchronize(device)

    elapsed = time.perf_counter() - started

    print(

        f"Outer {fold} | "

        f"Records={len(original)} | "

        f"Maximum difference={max_difference:.3e} | "

        f"Bitwise equal={bitwise_equal}"
    )

    require(

        f"Historical embedding reproduction tolerance: Fold {fold}",

        max_difference <= TOLERANCE
    )

    alignment = aligned[KEYS].copy()

    alignment.insert(

        0,

        "embedding_row_index",

        np.arange(len(alignment))
    )

    alignment["outer_fold"] = fold

    alignment["partition_role"] = "development"

    alignment["text_sha256"] = [

        hashlib.sha256(

            text.encode("utf-8")

        ).hexdigest()

        for text in aligned_texts
    ]

    # These are retained token counts after truncation.

    alignment["retained_token_count"] = token_lengths

    reproduced_artifacts.append({

        "outer_fold": fold,

        "matrix": reproduced,

        "alignment": alignment
    })

    profiles.append({

        "outer_fold": fold,

        "development_records": len(original),

        "embedding_dimensions": DIMENSIONS,

        "maximum_sequence_length": MAX_LENGTH,

        "batch_size": BATCH_SIZE,

        "exact_bitwise_reproduction": bitwise_equal,

        "maximum_absolute_difference": max_difference,

        "mean_absolute_difference": mean_difference,

        "root_mean_squared_difference": rmse,

        "minimum_cosine_similarity": float(cosine.min()),

        "mean_cosine_similarity": float(cosine.mean()),

        "acceptance_tolerance": TOLERANCE,

        "peak_allocated_gpu_mib":

            torch.cuda.max_memory_allocated(device) / 1024**2,

        "execution_seconds": elapsed,

        "reproduction_status": "PASS"
    })

    print(

        f"Outer {fold} | Historical reproduction=PASS"
    )


# ============================================================
# 11. EXPORT VERIFIED REPRODUCED MATRICES
# ============================================================

require(

    "All three historical matrices reproduced",

    len(reproduced_artifacts) == 3
)

for item in reproduced_artifacts:

    fold = item["outer_fold"]

    matrix_path = E / (

        f"09C2_distilbert_outer_{fold:02d}"

        "_reproduced_embeddings.npy"
    )

    alignment_path = E / (

        f"09C2_distilbert_outer_{fold:02d}"

        "_reproduced_alignment.csv"
    )

    save_array(

        matrix_path,

        item["matrix"]
    )

    save_csv(

        alignment_path,

        item["alignment"]
    )

    require(

        "Saved reproduced embedding integrity",

        np.array_equal(

            np.load(

                matrix_path,

                allow_pickle=False
            ),

            item["matrix"]
        )
    )

profile = pd.DataFrame(profiles)

require(

    "Complete historical development population reproduced",

    int(profile["development_records"].sum()) == 2573
)

save_csv(

    PROFILE,

    profile
)


# ============================================================
# 12. CONFIRM HISTORICAL ARTIFACT PRESERVATION
# ============================================================

for filename, digest in historical_digests.items():

    verify(

        HV / filename,

        digest
    )

for fold in FOLDS:

    for name in [

        f"06B_contextual_embeddings_outer_{fold:02d}.npy",

        f"06B_contextual_metadata_outer_{fold:02d}.csv"
    ]:

        verified_historical_source(

            HE / name,

            [lock_inventory]
        )

for item in checkpoint_files:

    verify(

        snapshot / item["path"],

        item["sha256"]
    )

require(

    "Historical encoder remains frozen",

    not any(

        parameter.requires_grad

        for parameter in encoder.parameters()
    )
)


# ============================================================
# 13. HISTORICAL REPRODUCTION GATE MANIFEST
# ============================================================

elapsed = time.perf_counter() - START

maximum_difference = float(

    profile["maximum_absolute_difference"].max()
)

exact_matrices = int(

    profile["exact_bitwise_reproduction"].sum()
)

manifest_document = {

    "stage": "09C2",

    "description":

        "Historical DistilBERT representation reproduction",

    "analysis_role": "EXPLORATORY",

    "encoder": "DISTILBERT",

    "checkpoint_revision": REVISION,

    "historical_protocol_path": relative(protocol_path),

    "historical_protocol_sha256": sha256(protocol_path),

    "recovered_historical_maximum_sequence_length": MAX_LENGTH,

    "recovered_historical_batch_size": BATCH_SIZE,

    "pooling": "attention_masked_mean",

    "padding": "max_length",

    "normalization": "L2",

    "embedding_dtype": "float32",

    "embedding_dimensions": DIMENSIONS,

    "reproduced_development_slots": 2573,

    "historical_matrices_reproduced": 3,

    "exact_bitwise_reproduced_matrices": exact_matrices,

    "reproduction_acceptance_tolerance": TOLERANCE,

    "maximum_absolute_difference": maximum_difference,

    "historical_reproduction_gate": "PASS",

    "A05_historical_reproduction_requirement_satisfied": True,

    "reproduced_matrices_generated": 3,

    "reproduced_alignment_files": 3,

    "classification_targets_loaded": False,

    "model_training_performed": False,

    "encoder_parameters_updated": False,

    "outer_test_embeddings_generated": False,

    "outer_test_outcomes_accessed": False,

    "historical_artifacts_modified": False,

    "frozen_artifacts_modified": False,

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
# 14. FINAL TERMINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)

print("09C2 | FINAL HISTORICAL REPRODUCTION SUMMARY")

print("=" * 72)

print("Historical outer folds reproduced : 3")

print("Development slots reproduced      : 2573")

print("Embedding dimensions              : 768")

print("Original sequence length          :", MAX_LENGTH)

print("Original batch size               :", BATCH_SIZE)

print("Bitwise identical matrices        :", exact_matrices)

print("Numerically reproduced matrices   : 3")

print(

    "Maximum numerical difference      :",

    f"{maximum_difference:.3e}"
)

print(

    "Acceptance tolerance              :",

    f"{TOLERANCE:.3e}"
)

print("Reproduced embedding matrices     : 3")

print("Reproduced alignment files        : 3")

print("Validation checks                 :", CHECKS)

print("Failed validation checks          : 0")

print(f"Execution seconds                 : {elapsed:.2f}")

print("\nHISTORICAL REPRODUCTION PROFILES")

print(

    profile[

        [

            "outer_fold",

            "development_records",

            "exact_bitwise_reproduction",

            "maximum_absolute_difference",

            "mean_absolute_difference",

            "minimum_cosine_similarity",

            "reproduction_status"
        ]

    ].to_string(

        index=False,

        float_format=lambda value: f"{value:.9f}"
    )
)

print("\nRESEARCH STATUS")

print("Historical encoder protocol       : RECOVERED")

print("Historical development embeddings : REPRODUCED")

print("Historical reproduction gate       : PASS")

print("A05 reproduction requirement       : SATISFIED")

print("Phase 13 DistilBERT embedding lock  : PENDING")

print("Classification targets loaded      : NO")

print("Additional model training          : NO")

print("Outer test outcomes accessed       : NO")

print("Historical artifacts modified      : NO")

print("Frozen artifacts modified          : NO")

print("\nMANIFEST CHECKSUM")

print(sha256(MANIFEST))

print("=" * 72)

print("09C2 | HISTORICAL DISTILBERT REPRODUCTION COMPLETED")

print("=" * 72)
