from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd


# ============================================================
# DSHC RESEARCH
# PHASE 13 | ADVANCED DSHC RESEARCH
# 09C3 | DISTILBERT DEVELOPMENT EMBEDDING REGISTRATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

ADV = ROOT / "experiments/advanced_research"

V = ADV / "outputs/validated"
T = ADV / "outputs/tables"
E = ADV / "outputs/embeddings"

FOLDS = (1, 2, 3)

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

CHECKS = []
VERIFIED = {}

LOCK = V / (
    "09C3_distilbert_development_embedding_lock.json"
)

MANIFEST = V / (
    "09C3_distilbert_development_embedding_manifest.json"
)

TABLE = T / (
    "09C3_distilbert_development_embedding_profiles.csv"
)


# ============================================================
# VALIDATION UTILITIES
# ============================================================

def check(name, condition):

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


def relative(path):

    return str(
        Path(path).resolve().relative_to(ROOT)
    )


def verify(path, expected):

    path = Path(path)

    check(
        f"Artifact available: {path.name}",
        path.is_file()
    )

    actual = sha256(path)

    check(
        f"Checksum verified: {path.name}",
        actual == expected
    )

    VERIFIED[relative(path)] = actual

    return path


def read_json(path):

    with Path(path).open(
        encoding="utf-8"
    ) as file:

        return json.load(file)


def artifact(path):

    return {
        "path": relative(path),
        "sha256": sha256(path),
        "size_bytes": Path(path).stat().st_size
    }


def save_json(path, document):

    with Path(path).open(
        "x",
        encoding="utf-8"
    ) as file:

        json.dump(
            document,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )


def is_digest(value):

    return (
        isinstance(value, str)
        and len(value) == 64
        and all(
            character in "0123456789abcdef"
            for character in value.lower()
        )
    )


def recover_inventory(document):

    inventory = []

    def walk(value):

        if isinstance(value, dict):

            digest = value.get(
                "sha256",
                value.get("checksum")
            )

            path = value.get(
                "path",
                value.get("relative_path")
            )

            if (
                isinstance(path, str)
                and is_digest(digest)
            ):

                inventory.append(
                    (path, digest)
                )

            for key, item in value.items():

                if (
                    isinstance(key, str)
                    and is_digest(item)
                ):

                    inventory.append(
                        (key, item)
                    )

                walk(item)

        elif isinstance(value, list):

            for item in value:
                walk(item)

    walk(document)

    return inventory


def verified_artifact(path, documents):

    path = Path(path).resolve()

    matching_hashes = set()

    for document in documents:

        for name, digest in recover_inventory(
            document
        ):

            candidate = Path(name)

            possible_paths = (
                [candidate]
                if candidate.is_absolute()
                else [
                    ROOT / candidate,
                    ADV / candidate,
                    ADV / "outputs" / candidate
                ]
            )

            if any(
                possible.resolve() == path
                for possible in possible_paths
            ):

                matching_hashes.add(digest)

    check(
        f"Unique registered hash: {path.name}",
        len(matching_hashes) == 1
    )

    return verify(
        path,
        next(iter(matching_hashes))
    )


def load_alignment(path, fold):

    frame = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )

    check(
        f"Alignment columns: {path.name}",
        set(
            KEYS + [
                "outer_fold",
                "text_sha256"
            ]
        ).issubset(frame.columns)
    )

    check(
        f"Alignment records: {path.name}",
        len(frame) == EXPECTED_RECORDS[fold]
    )

    check(
        f"Unique requirement IDs: {path.name}",
        frame["requirementID"].is_unique
    )

    check(
        f"Nonblank identifiers: {path.name}",
        frame[KEYS].apply(
            lambda column:
            column.str.strip().ne("").all()
        ).all()
    )

    check(
        f"Outer fold alignment: {path.name}",
        frame["outer_fold"].astype(int).eq(
            fold
        ).all()
    )

    check(
        f"Valid text hashes: {path.name}",
        frame["text_sha256"].map(
            is_digest
        ).all()
    )

    row_columns = [
        column
        for column in [
            "embedding_row_index",
            "row_index"
        ]
        if column in frame.columns
    ]

    check(
        f"Row index present: {path.name}",
        len(row_columns) >= 1
    )

    for column in row_columns:

        check(
            f"Matrix row order: {path.name}",
            np.array_equal(
                frame[column].astype(int).to_numpy(),
                np.arange(len(frame))
            )
        )

    if "partition_role" in frame.columns:

        check(
            f"Development-only role: {path.name}",
            frame["partition_role"].eq(
                "development"
            ).all()
        )

    return frame


def validate_matrix(matrix, fold, dimensions, name):

    check(
        f"{name} matrix shape",
        matrix.shape == (
            EXPECTED_RECORDS[fold],
            dimensions
        )
    )

    check(
        f"{name} float32 representation",
        matrix.dtype == np.float32
    )

    check(
        f"{name} finite embeddings",
        np.isfinite(matrix).all()
    )

    norms = np.linalg.norm(
        matrix.astype(np.float64),
        axis=1
    )

    check(
        f"{name} L2 normalization",
        np.allclose(
            norms,
            1.0,
            atol=1e-6,
            rtol=0
        )
    )

    return norms


# ============================================================
# START
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("09C3 | DISTILBERT DEVELOPMENT EMBEDDING REGISTRATION")
print("=" * 72)

for destination in [
    LOCK,
    MANIFEST,
    TABLE
]:

    check(
        f"Output does not already exist: {destination.name}",
        not destination.exists()
    )


# ============================================================
# INHERITED PROVENANCE
# ============================================================

contract_path = verify(

    ADV / "configs/"
    "09B_contextual_empirical_training_contract.json",

    "c415302a8a70d6ad3d038b7f8fb8e0fa"
    "175224a2b206f3f69b97d8925fbf4a14"
)

minilm_manifest_path = verify(

    V / "09C1_minilm_development_embedding_manifest.json",

    "1a928d0e86ca232cb698f0ad2f241fbe5"
    "a10dbab59d2ebca9cda71d13aeb6729"
)

minilm_lock_path = verify(

    V / "09C1_minilm_development_embedding_lock.json",

    "931437192f47f9a7d8cebdb2398192bce"
    "46825f371c0775a1c93e3651ca36cfe"
)

distilbert_manifest_path = verify(

    V / "09C2_historical_distilbert_reproduction_manifest.json",

    "59bb91e3ba9f0e8205ae324fa5ea9cc4"
    "86ff50edc49f6433ec66ae8e55f505c0"
)

minilm_manifest = read_json(
    minilm_manifest_path
)

minilm_lock = read_json(
    minilm_lock_path
)

distilbert_manifest = read_json(
    distilbert_manifest_path
)

check(
    "Historical DistilBERT reproduction gate",
    distilbert_manifest.get(
        "historical_reproduction_gate"
    ) == "PASS"
)

check(
    "Historical A05 reproduction requirement",
    distilbert_manifest.get(
        "A05_historical_reproduction_requirement_satisfied"
    ) is True
)

print("\nContextual empirical protocol: VERIFIED")
print("MiniLM embedding lock: VERIFIED")
print("Historical DistilBERT reproduction: VERIFIED")
print("A05 reproduction condition: SATISFIED")


# ============================================================
# MATCHED EMBEDDING VALIDATION
# ============================================================

profiles = []
registered_folds = []

seen = {}

maximum_repeat_difference = 0.0

print("\nStarting matched representation validation")

for fold in FOLDS:

    suffix = f"{fold:02d}"

    mini_array_path = verified_artifact(

        E / "MINILM" /
        f"09C1_minilm_outer_{suffix}_development_embeddings.npy",

        [
            minilm_manifest,
            minilm_lock
        ]
    )

    mini_alignment_path = verified_artifact(

        E / "MINILM" /
        f"09C1_minilm_outer_{suffix}_development_alignment.csv",

        [
            minilm_manifest,
            minilm_lock
        ]
    )

    distil_array_path = verified_artifact(

        E / "DISTILBERT/reproduction" /
        f"09C2_distilbert_outer_{suffix}_reproduced_embeddings.npy",

        [distilbert_manifest]
    )

    distil_alignment_path = verified_artifact(

        E / "DISTILBERT/reproduction" /
        f"09C2_distilbert_outer_{suffix}_reproduced_alignment.csv",

        [distilbert_manifest]
    )

    mini = np.load(
        mini_array_path,
        allow_pickle=False
    )

    distil = np.load(
        distil_array_path,
        allow_pickle=False
    )

    mini_meta = load_alignment(
        mini_alignment_path,
        fold
    )

    distil_meta = load_alignment(
        distil_alignment_path,
        fold
    )

    for column in KEYS + [
        "text_sha256"
    ]:

        check(
            f"Outer {fold}: matched {column}",
            mini_meta[column].tolist()
            == distil_meta[column].tolist()
        )

    validate_matrix(
        mini,
        fold,
        384,
        f"Outer {fold} MiniLM"
    )

    norms = validate_matrix(
        distil,
        fold,
        768,
        f"Outer {fold} DistilBERT"
    )

    repeated_records = 0

    fold_repeat_difference = 0.0

    for index, row in distil_meta.iterrows():

        requirement = row["requirementID"]

        identity = tuple(
            row[column]
            for column in KEYS + ["text_sha256"]
        )

        vector = distil[index]

        if requirement in seen:

            previous_identity, previous_vector = seen[
                requirement
            ]

            check(
                f"Repeated identity: {requirement}",
                identity == previous_identity
            )

            difference = float(
                np.max(
                    np.abs(
                        vector.astype(np.float64)
                        - previous_vector.astype(np.float64)
                    )
                )
            )

            fold_repeat_difference = max(
                fold_repeat_difference,
                difference
            )

            repeated_records += 1

        else:

            seen[requirement] = (
                identity,
                vector.copy()
            )

    maximum_repeat_difference = max(
        maximum_repeat_difference,
        fold_repeat_difference
    )

    profiles.append({

        "outer_fold": fold,

        "development_records": len(
            distil_meta
        ),

        "minilm_dimensions": 384,

        "distilbert_dimensions": 768,

        "requirement_alignment": True,

        "text_hash_alignment": True,

        "minimum_embedding_norm": float(
            norms.min()
        ),

        "maximum_embedding_norm": float(
            norms.max()
        ),

        "repeated_development_records": repeated_records,

        "maximum_crossfold_difference":
            fold_repeat_difference,

        "registration_status": "PASS"
    })

    registered_folds.append({

        "outer_fold": fold,

        "development_records": len(
            distil_meta
        ),

        "embedding_dimensions": 768,

        "embedding_dtype": "float32",

        "embeddings": artifact(
            distil_array_path
        ),

        "alignment": artifact(
            distil_alignment_path
        ),

        "matched_minilm_embeddings": artifact(
            mini_array_path
        ),

        "matched_minilm_alignment": artifact(
            mini_alignment_path
        )
    })

    print(
        f"Outer {fold} | "
        f"Records={len(distil_meta)} | "
        f"Dimensions=768 | "
        f"Matched alignment=PASS"
    )


# ============================================================
# FINAL POPULATION VALIDATION
# ============================================================

development_slots = sum(
    profile["development_records"]
    for profile in profiles
)

unique_requirements = len(seen)

repeated_slots = (
    development_slots
    - unique_requirements
)

check(
    "Complete development folds",
    len(registered_folds) == 3
)

check(
    "Development slot reconciliation",
    development_slots == 2573
)

check(
    "Unique development requirements",
    unique_requirements == 1587
)

check(
    "Repeated development slot reconciliation",
    repeated_slots == 986
)

check(
    "No failed validation checks",
    all(
        record["passed"]
        for record in CHECKS
    )
)

timestamp = datetime.now(
    timezone.utc
).isoformat()


# ============================================================
# EMBEDDING REGISTRATION LOCK
# ============================================================

lock = {

    "research_name": "DSHC",

    "phase": 13,

    "script": "09C3",

    "created_at": timestamp,

    "analysis_role": "EXPLORATORY",

    "representation": "DISTILBERT",

    "checkpoint_revision":
        "12040accade4e8a0f71eabdb258fecc2e7e948be",

    "maximum_sequence_length": 256,

    "batch_size": 8,

    "pooling": "attention_masked_mean",

    "normalization": "L2",

    "embedding_dimensions": 768,

    "embedding_dtype": "float32",

    "development_slots": development_slots,

    "unique_development_requirements":
        unique_requirements,

    "repeated_development_slots":
        repeated_slots,

    "historical_reproduction_gate": "PASS",

    "maximum_crossfold_difference":
        maximum_repeat_difference,

    "encoder_trainable": False,

    "A05_historical_reproduction_requirement_satisfied":
        True,

    "A05_development_training_ready": True,

    "embedding_files_reused": True,

    "new_embeddings_generated": False,

    "classification_targets_loaded": False,

    "outer_test_embeddings_generated": False,

    "heldout_outcomes_loaded": False,

    "reserved_calibration_accessed": False,

    "model_training_performed": False,

    "frozen_artifacts_modified": False,

    "folds": registered_folds,

    "source_artifacts": [
        artifact(contract_path),
        artifact(minilm_manifest_path),
        artifact(minilm_lock_path),
        artifact(distilbert_manifest_path)
    ]
}

save_json(
    LOCK,
    lock
)


# ============================================================
# RESULT TABLE
# ============================================================

with TABLE.open(
    "x",
    encoding="utf-8"
) as file:

    pd.DataFrame(
        profiles
    ).to_csv(
        file,
        index=False
    )


# ============================================================
# FINAL MANIFEST
# ============================================================

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "script": "09C3",

    "created_at": timestamp,

    "analysis_role": "EXPLORATORY",

    "representation": "DISTILBERT",

    "development_folds": 3,

    "development_slots": development_slots,

    "unique_development_requirements":
        unique_requirements,

    "repeated_development_slots":
        repeated_slots,

    "embedding_dimensions": 768,

    "registered_embedding_matrices": 3,

    "registered_alignment_files": 3,

    "total_embedding_values":
        development_slots * 768,

    "maximum_crossfold_difference":
        maximum_repeat_difference,

    "historical_reproduction_gate": "PASS",

    "matched_minilm_alignment": "PASS",

    "A05_development_training_ready": True,

    "embedding_lock_sha256": sha256(LOCK),

    "new_embeddings_generated": False,

    "model_training_performed": False,

    "encoder_parameters_updated": False,

    "classification_targets_loaded": False,

    "heldout_outcomes_loaded": False,

    "reserved_calibration_accessed": False,

    "historical_artifacts_modified": False,

    "frozen_artifacts_modified": False,

    "validation_checks": len(CHECKS),

    "failed_validation_checks": sum(
        not record["passed"]
        for record in CHECKS
    ),

    "verified_inputs": VERIFIED,

    "exported_artifacts": [
        artifact(LOCK),
        artifact(TABLE)
    ]
}

save_json(
    MANIFEST,
    manifest
)


# ============================================================
# COMPACT TERMINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("09C3 | FINAL EMBEDDING REGISTRATION SUMMARY")
print("=" * 72)

print("Registered outer folds          : 3")
print(f"Development slots               : {development_slots}")
print(f"Unique development requirements : {unique_requirements}")
print(f"Repeated development slots      : {repeated_slots}")
print("MiniLM dimensions               : 384")
print("DistilBERT dimensions           : 768")
print(f"Total DistilBERT values          : {development_slots * 768}")
print("Matched representation alignment: 3/3 PASS")

print(
    "Maximum cross-fold difference   : "
    f"{maximum_repeat_difference:.3e}"
)

print(f"Validation checks               : {len(CHECKS)}")
print("Failed validation checks        : 0")

print("\nRESEARCH STATUS")
print("MiniLM embeddings              : LOCKED")
print("DistilBERT embeddings          : LOCKED")
print("Historical reproduction        : PASS")
print("A03 development training       : READY")
print("A04 development training       : READY")
print("A05 development training       : READY")
print("Additional embedding extraction: NO")
print("Additional model training      : NO")
print("Outer test outcomes accessed   : NO")
print("Frozen artifacts modified      : NO")

print("\nEMBEDDING LOCK CHECKSUM")
print(sha256(LOCK))

print("\nMANIFEST CHECKSUM")
print(sha256(MANIFEST))

print("=" * 72)
print("09C3 | EMBEDDING REGISTRATION COMPLETED")
print("=" * 72)
