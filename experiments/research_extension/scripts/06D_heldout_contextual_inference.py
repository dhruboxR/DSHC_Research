from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import time
import gc

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import joblib
import torch

from transformers import AutoTokenizer, AutoModel


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path.cwd()

WORK = ROOT / "experiments/research_extension"

V = WORK / "outputs/validated"

TABLES = WORK / "outputs/tables"

EMBEDDINGS = (
    WORK / "outputs/embeddings/contextual/heldout"
)

PREDICTIONS = (
    WORK / "outputs/predictions/contextual"
)

DEVELOPMENT = (
    WORK / "outputs/embeddings/contextual/development"
)

INDEPENDENT = (
    ROOT / "experiments/independent_evaluation"
)

FROZEN = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

CONTRACT = (
    WORK / "configs/06A_contextual_encoder_contract.json"
)

TRAINING_LOCK = (
    V / "06C_contextual_classifier_training_lock.json"
)

TRAINING_MANIFEST = (
    V / "06C_contextual_classifier_training_manifest.json"
)

RECONCILIATION = (
    V / "06CA_artifact_reconciliation.json"
)

OUTPUT_LOCK = (
    V / "06D_contextual_prediction_lock.json"
)

OUTPUT_MANIFEST = (
    V / "06D_heldout_contextual_inference_manifest.json"
)

PROFILE_PATH = (
    TABLES / "06D_contextual_inference_profiles.csv"
)

VALIDATION_PATH = (
    V / "06D_contextual_inference_validation_checks.csv"
)

REGISTER = (
    TABLES / "06C_contextual_classifier_register.csv"
)

MODEL_REGISTER = (
    TABLES / "06C_contextual_final_model_register.csv"
)

EXPECTED_TRAINING_LOCK = (
    "fb06966ee2504baed3a640d6f14f43e49"
    "f7c253025651d6c1c4e3e7b6ad3d6cd"
)

EXPECTED_TRAINING_MANIFEST = (
    "012023f1ddc27c7f7ee73d737c042867"
    "bd148de2dfc0ad751ccf3d5d783a56bb"
)

EXPECTED_RECONCILIATION = (
    "6fed0cc76ce77b103d2f55bf013b5ae0"
    "cf72a91812fb76790ecceefa9715ca78"
)

EXPECTED_PREFLIGHT = (
    "5cd9814a25d9e3aebb5fc441cef3e57ca"
    "1e6be80a6c38f3a460adb9861a728fe"
)

EXPECTED_DEVELOPMENT_LOCK = (
    "fdf384331380bccea3d784fc2baacb45"
    "c85470fb04032c10ddd742a7bced35ff"
)

EXPECTED_CLOSURE = (
    "2968afebc1fc318c4548d101d42b08ccb"
    "3bdffc7a6bae5338d262a3a16699e12"
)

EXPECTED_TEST_MANIFEST = (
    "44fb3cccfa406f029fdd96ee48fff1508"
    "7eabaf30bce22934f8887d0f7779c73"
)

EXPECTED_TEST = {
    1: 562,
    2: 507,
    3: 657
}

EXPECTED_TRAIN = {
    1: 860,
    2: 934,
    3: 779
}

EXPECTED_CONFIGURATIONS = {
    "X06_U05",
    "X06_B05",
    "X06_UT",
    "X06_BT"
}

METADATA_COLUMNS = [
    "requirementID",
    "projectID",
    "leakage_group"
]

CHECKS = []
SOURCES = {}
SAVED = []

START = time.perf_counter()


# ============================================================
# 2. VALIDATION UTILITIES
# ============================================================

def check(name, condition):

    CHECKS.append({
        "check": name,
        "passed": bool(condition)
    })

    if not condition:
        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def relative(path):

    path = Path(path).resolve()

    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def resolve(path):

    return Path(path).resolve()


def read_json(path):

    return json.loads(
        Path(path).read_text()
    )


def register(path):

    path = resolve(path)

    check(
        f"Source exists: {relative(path)}",
        path.is_file()
    )

    SOURCES[relative(path)] = sha256(path)

    return path


def anchored_json(path, expected):

    path = register(path)

    check(
        f"Original checksum: {path.name}",
        SOURCES[relative(path)] == expected
    )

    return read_json(path)


def inventory_from(document):

    inventory = {}

    def add(path, digest):

        path = resolve(path)

        if path in inventory:

            check(
                f"Consistent inventory: {path.name}",
                inventory[path] == digest
            )

        inventory[path] = digest

    def walk(value):

        if isinstance(value, dict):

            if (
                isinstance(value.get("path"), str)
                and isinstance(value.get("sha256"), str)
            ):

                add(
                    value["path"],
                    value["sha256"]
                )

            for key, item in value.items():

                if (
                    isinstance(item, str)
                    and len(item) == 64
                    and key.startswith(
                        ("experiments/", "dataset/", "/")
                    )
                ):

                    add(key, item)

                elif isinstance(item, (dict, list)):

                    walk(item)

        elif isinstance(value, list):

            for item in value:
                walk(item)

    walk(document)

    return inventory


def verified_source(path, inventories):

    path = resolve(path)

    expected = {
        inventory[path]

        for inventory in inventories

        if path in inventory
    }

    check(
        f"Registered source: {relative(path)}",
        len(expected) == 1
    )

    register(path)

    check(
        f"Source checksum: {relative(path)}",
        SOURCES[relative(path)] == next(iter(expected))
    )

    return path


def verify_inventory(inventory):

    check(
        "Inherited inventory recovered",
        len(inventory) > 0
    )

    for path, expected in inventory.items():

        register(path)

        check(
            f"Inherited artifact: {relative(path)}",
            SOURCES[relative(path)] == expected
        )


def save_json(path, document):

    with path.open("x") as handle:

        json.dump(
            document,
            handle,
            indent=2
        )

        handle.write("\n")

    SAVED.append(path)


def save_csv(path, frame):

    frame.to_csv(
        path,
        index=False,
        mode="x"
    )

    SAVED.append(path)


def save_array(path, array):

    with path.open("xb") as handle:
        np.save(handle, array)

    SAVED.append(path)


def read_metadata(path):

    return pd.read_csv(
        path,
        usecols=METADATA_COLUMNS,
        dtype=str,
        keep_default_na=False
    )


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("06D | HELD-OUT CONTEXTUAL INFERENCE")
print("=" * 72)


# ============================================================
# 3. OUTPUT PROTECTION
# ============================================================

for directory in [
    V,
    TABLES,
    EMBEDDINGS,
    PREDICTIONS
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

planned = [
    OUTPUT_LOCK,
    OUTPUT_MANIFEST,
    PROFILE_PATH,
    VALIDATION_PATH
]

for fold in [1, 2, 3]:

    planned.extend([

        EMBEDDINGS /
        f"06D_contextual_embeddings_outer_{fold:02d}.npy",

        EMBEDDINGS /
        f"06D_contextual_metadata_outer_{fold:02d}.csv",

        PREDICTIONS /
        f"06D_contextual_predictions_outer_{fold:02d}.csv"
    ])

for path in planned:

    check(
        f"Output does not exist: {path.name}",
        not path.exists()
    )


# ============================================================
# 4. INHERITED PROVENANCE
# ============================================================

reconciliation = anchored_json(
    RECONCILIATION,
    EXPECTED_RECONCILIATION
)

check(
    "Reconciliation completed",
    reconciliation["status"] == "RECONCILED"
)

verify_inventory(
    inventory_from(
        reconciliation["verified_artifacts"]
    )
)

manifest = anchored_json(
    TRAINING_MANIFEST,
    EXPECTED_TRAINING_MANIFEST
)

manifest_inventory = inventory_from(manifest)

verify_inventory(manifest_inventory)

training_lock = anchored_json(
    TRAINING_LOCK,
    EXPECTED_TRAINING_LOCK
)

lock_inventory = inventory_from(training_lock)

verify_inventory(lock_inventory)

check(
    "Contextual classifiers locked",
    training_lock["status"]
    == "CONTEXTUAL_CLASSIFIERS_LOCKED"
)

check(
    "Held-out extraction not performed during training",
    training_lock["heldout_embeddings_extracted"] is False
)

check(
    "Held-out predictions not generated during training",
    training_lock["heldout_predictions_generated"] is False
)

preflight = anchored_json(

    V / "06A_contextual_encoder_preflight_manifest.json",

    EXPECTED_PREFLIGHT
)

preflight_inventory = inventory_from(preflight)

contract = read_json(

    verified_source(
        CONTRACT,
        [
            manifest_inventory,
            preflight_inventory
        ]
    )
)

development_lock = anchored_json(

    V / "06B_development_embedding_lock.json",

    EXPECTED_DEVELOPMENT_LOCK
)

development_inventory = inventory_from(
    development_lock
)

verify_inventory(development_inventory)

closure = anchored_json(

    INDEPENDENT / "outputs/validated/"
    "phase10_06_scientific_closure_manifest.json",

    EXPECTED_CLOSURE
)

closure_inventory = inventory_from(closure)

test_manifest = anchored_json(

    INDEPENDENT / "outputs/validated/"
    "phase10_outer_test_prediction_manifest.json",

    EXPECTED_TEST_MANIFEST
)

test_inventory = inventory_from(test_manifest)

print("Inherited training integrity: PASS")
print("Original prediction lock integrity: PASS")


# ============================================================
# 5. REGISTERED CLASSIFIER CONFIGURATIONS
# ============================================================

register_path = verified_source(

    REGISTER,

    [
        lock_inventory,
        manifest_inventory
    ]
)

configurations = pd.read_csv(register_path)

model_register = pd.read_csv(

    verified_source(
        MODEL_REGISTER,
        [manifest_inventory]
    )
)

check(
    "Twelve registered configurations",
    len(configurations) == 12
)

check(
    "Configuration identities",
    set(configurations["configuration"])
    == EXPECTED_CONFIGURATIONS
)

check(
    "Six contextual model bundles",
    len(model_register) == 6
)

check(
    "Exploratory configurations only",
    configurations["analysis_role"].eq(
        "EXPLORATORY"
    ).all()
)

check(
    "Frozen regularization",
    configurations["selected_C"].eq(10.0).all()
)

check(
    "Frozen embedding dimensions",
    configurations["embedding_dimensions"].eq(
        768
    ).all()
)

check(
    "Configuration register lock",
    sha256(register_path)
    == training_lock["configuration_register_sha256"]
)

for fold in [1, 2, 3]:

    subset = configurations.loc[
        configurations["outer_fold"].eq(fold)
    ]

    check(
        f"Fold {fold} | Four configurations",
        len(subset) == 4
        and set(subset["configuration"])
        == EXPECTED_CONFIGURATIONS
    )

    for row in subset.itertuples(index=False):

        definition = contract["configurations"][
            row.configuration
        ]

        check(
            f"Fold {fold} | Registered weighting",
            row.weighting == definition["weighting"]
        )

        threshold = definition["threshold"]

        if threshold == "DEVELOPMENT_TUNED":

            check(
                "Registered tuned threshold",
                float(row.classification_threshold)
                in contract["threshold_grid"]
            )

        else:

            check(
                "Registered fixed threshold",
                float(row.classification_threshold)
                == float(threshold)
            )


# ============================================================
# 6. FROZEN TEXT AND TAXONOMY SOURCES
# ============================================================

text_matches = list(

    FROZEN.rglob(
        "02_primary_population_candidate.csv"
    )
)

check(
    "Unique frozen primary text source",
    len(text_matches) == 1
)

text_path = verified_source(

    text_matches[0],

    [
        closure_inventory,
        manifest_inventory
    ]
)

taxonomy_matches = list(

    FROZEN.rglob(
        "03_hierarchical_taxonomy.json"
    )
)

check(
    "Unique frozen taxonomy",
    len(taxonomy_matches) == 1
)

taxonomy_path = verified_source(

    taxonomy_matches[0],

    [
        closure_inventory,
        manifest_inventory
    ]
)

taxonomy = read_json(taxonomy_path)

target_names = (

    taxonomy["parent_target_columns"]

    + taxonomy["child_target_columns"]
)

check(
    "49 hierarchical target dimensions",
    len(target_names) == 49
)

check(
    "Nine parents and forty children",

    len(taxonomy["parent_target_columns"]) == 9
    and len(taxonomy["child_target_columns"]) == 40
)

# Explicitly load text and identity columns only.

text_frame = pd.read_csv(

    text_path,

    usecols=[
        "requirementID",
        "projectID",
        "requirementText"
    ],

    dtype=str,

    keep_default_na=False
)

check(
    "Frozen text identities unique",
    text_frame["requirementID"].is_unique
)

check(
    "Primary population preserved",
    len(text_frame) == 1726
)

check(
    "Nonempty requirement texts",
    text_frame["requirementText"].str.strip().ne("").all()
)

text_frame = text_frame.set_index(
    "requirementID"
)

print("Frozen operational text source: VERIFIED")
print("Gold outcomes loaded: NO")


# ============================================================
# 7. VERIFY HELD-OUT PARTITIONS
# ============================================================

fold_metadata = {}

seen_requirements = set()

seen_projects = set()

seen_components = set()

for fold in [1, 2, 3]:

    test_path = (

        INDEPENDENT / "outputs/predictions/locked"

        / f"test_outer_{fold:02d}_predictions.csv"
    )

    test_path = verified_source(

        test_path,

        [
            test_inventory,
            closure_inventory
        ]
    )

    metadata = pd.read_csv(

        test_path,

        usecols=METADATA_COLUMNS + [
            "outer_fold",
            "role"
        ],

        dtype={
            name: str
            for name in METADATA_COLUMNS
        },

        keep_default_na=False
    )

    check(
        f"Fold {fold} | Held-out count",
        len(metadata) == EXPECTED_TEST[fold]
    )

    check(
        f"Fold {fold} | Held-out roles",
        metadata["role"].eq("test").all()
        and metadata["outer_fold"].eq(fold).all()
    )

    check(
        f"Fold {fold} | Unique requirement identities",
        metadata["requirementID"].is_unique
    )

    dev_path = (

        DEVELOPMENT

        / f"06B_contextual_metadata_outer_{fold:02d}.csv"
    )

    dev_path = verified_source(
        dev_path,
        [development_inventory]
    )

    development = read_metadata(dev_path)

    check(
        f"Fold {fold} | Development count",
        len(development) == EXPECTED_TRAIN[fold]
    )

    for column in METADATA_COLUMNS:

        check(
            f"Fold {fold} | Development/test isolation: {column}",

            set(metadata[column]).isdisjoint(
                development[column]
            )
        )

    for column, previously_seen in [

        ("requirementID", seen_requirements),

        ("projectID", seen_projects),

        ("leakage_group", seen_components)
    ]:

        check(
            f"Outer test fold isolation: {fold}/{column}",

            set(metadata[column]).isdisjoint(
                previously_seen
            )
        )

        previously_seen.update(
            metadata[column]
        )

    aligned = text_frame.loc[
        metadata["requirementID"].tolist()
    ]

    check(
        f"Fold {fold} | Text project alignment",

        np.array_equal(
            aligned["projectID"].to_numpy(),
            metadata["projectID"].to_numpy()
        )
    )

    fold_metadata[fold] = {
        "metadata": metadata,
        "development": development,
        "texts": aligned["requirementText"].tolist()
    }

check(
    "Complete held-out population",
    len(seen_requirements) == 1726
)

check(
    "Exact primary population coverage",

    seen_requirements == set(
        text_frame.index
    )
)

print("Held-out partition isolation: PASS")


# ============================================================
# 8. LOAD FROZEN ENCODER
# ============================================================

CHECKPOINT = Path(
    contract["local_checkpoint_path"]
)

MAX_LENGTH = int(
    contract["maximum_sequence_length"]
)

BATCH_SIZE = int(
    contract["batch_size"]
)

DIMENSIONS = int(
    contract["embedding_dimensions"]
)

REVISION = contract["checkpoint_revision"]

check(
    "Original checkpoint revision",
    REVISION == (
        "12040accade4e8a0f71eabdb258fecc2e7e948be"
    )
)

check(
    "Training checkpoint revision preserved",
    training_lock["checkpoint_revision"] == REVISION
)

check(
    "Encoder protocol preserved",

    contract["encoder_trainable"] is False
    and contract["encoder_mode"] == "eval"
    and contract["encoder_precision"] == "float32"
    and contract["pooling"] == "attention_masked_mean"
    and contract["normalization"] == "L2"
    and contract["special_tokens_included_in_pooling"]
    and MAX_LENGTH == 256
    and BATCH_SIZE == 8
    and DIMENSIONS == 768
)

for item in contract["checkpoint_files"]:

    path = CHECKPOINT / item["filename"]

    check(
        f"Checkpoint file available: {item['filename']}",
        path.is_file()
    )

    check(
        f"Checkpoint file size: {item['filename']}",
        path.stat().st_size == item["size_bytes"]
    )

    check(
        f"Checkpoint checksum: {item['filename']}",
        sha256(path) == item["sha256"]
    )

check(
    "CUDA available",
    torch.cuda.is_available()
)

device = torch.device("cuda:0")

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

tokenizer = AutoTokenizer.from_pretrained(

    str(CHECKPOINT),

    local_files_only=True,

    trust_remote_code=False
)

encoder = AutoModel.from_pretrained(

    str(CHECKPOINT),

    local_files_only=True,

    trust_remote_code=False,

    use_safetensors=True
)

encoder.requires_grad_(False)

encoder.eval()

encoder = encoder.to(
    device=device,
    dtype=torch.float32
)

check(
    "Frozen encoder parameters",
    sum(
        p.numel()
        for p in encoder.parameters()
        if p.requires_grad
    ) == 0
)

check(
    "Encoder evaluation mode",
    not encoder.training
)

print("\nFrozen DistilBERT encoder: LOADED")
print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# 9. ORIGINAL EMBEDDING EXTRACTION PROCEDURE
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


# ============================================================
# 10. LOCKED MODEL INFERENCE
# ============================================================

def predict_probabilities(
    bundle,
    embeddings,
    fold,
    weighting,
    development
):

    check(
        "Bundle outer fold",

        int(bundle["outer_fold"]) == fold
    )

    check(
        "Bundle weighting",

        bundle["weighting"] == weighting
    )

    check(
        "Bundle checkpoint revision",

        bundle["checkpoint_revision"] == REVISION
    )

    check(
        "Bundle encoder frozen",

        bundle["encoder_trainable"] is False
    )

    check(
        "Target schema preserved",

        list(bundle["target_names"]) == target_names
    )

    check(
        "Bundle embedding dimensions",

        int(bundle["embedding_dimensions"])
        == DIMENSIONS
    )

    check(
        "Development training count",

        int(bundle["training_records"])
        == EXPECTED_TRAIN[fold]
    )

    check(
        "Bundle regularization",

        float(bundle["selected_C"]) == 10.0
    )

    training_metadata = pd.DataFrame(
        bundle["training_metadata"]
    )

    for column in METADATA_COLUMNS:

        check(
            f"Bundle development identities: {column}",

            set(
                training_metadata[column].astype(str)
            )

            == set(
                development[column].astype(str)
            )
        )

    trainable = np.asarray(
        bundle["trainable"],
        dtype=bool
    )

    prevalence = np.asarray(
        bundle["training_prevalence"],
        dtype=float
    )

    check(
        "Trainability dimensions",
        trainable.shape == (49,)
    )

    check(
        "Prevalence dimensions",
        prevalence.shape == (49,)
    )

    check(
        "Valid training prevalence",

        np.isfinite(prevalence).all()

        and (
            (prevalence >= 0)
            & (prevalence <= 1)
        ).all()
    )

    models = bundle["models"]

    check(
        "Exact trainable model indices",

        set(models)

        == set(np.flatnonzero(trainable))
    )

    probabilities = np.tile(

        prevalence,

        (len(embeddings), 1)
    )

    for j in np.flatnonzero(trainable):

        estimator = models[int(j)]

        check(
            f"Binary class ordering: {j}",

            list(estimator.classes_) == [0, 1]
        )

        probabilities[:, j] = (

            estimator.predict_proba(
                embeddings
            )[:, 1]
        )

    check(
        "Finite classifier probabilities",

        np.isfinite(probabilities).all()
    )

    check(
        "Valid probability range",

        (
            (probabilities >= 0)

            & (probabilities <= 1)
        ).all()
    )

    check(
        "Constant target restoration",

        np.array_equal(

            probabilities[:, ~trainable],

            np.tile(
                prevalence[~trainable],
                (len(embeddings), 1)
            )
        )
    )

    return probabilities, trainable, prevalence


# ============================================================
# 11. HELD-OUT EMBEDDINGS AND PREDICTIONS
# ============================================================

profiles = []

prediction_records = 0

for fold in [1, 2, 3]:

    fold_start = time.perf_counter()

    data = fold_metadata[fold]

    metadata = data["metadata"]

    texts = data["texts"]

    development = data["development"]

    batches = []
    token_lengths = []

    print(f"\nOuter fold {fold} | Extracting embeddings")

    for start in range(
        0,
        len(texts),
        BATCH_SIZE
    ):

        batch = texts[
            start:start + BATCH_SIZE
        ]

        values, lengths = encode_texts(batch)

        batches.append(values)

        token_lengths.extend(
            lengths.tolist()
        )

        completed = start + len(batch)

        if (
            completed % 200 == 0
            or completed == len(texts)
        ):

            print(
                f"Embeddings={completed}/{len(texts)}"
            )

    x = np.concatenate(
        batches,
        axis=0
    )

    lengths = np.asarray(token_lengths)

    check(
        f"Fold {fold} | Final embedding shape",

        x.shape == (
            EXPECTED_TEST[fold],
            DIMENSIONS
        )
    )

    check(
        f"Fold {fold} | Embedding dtype",

        x.dtype == np.float32
    )

    norms = np.linalg.norm(
        x,
        axis=1
    )

    check(
        f"Fold {fold} | L2 normalization",

        np.allclose(
            norms,
            1.0,
            atol=1e-5,
            rtol=0
        )
    )

    check(
        f"Fold {fold} | Valid effective token lengths",

        (
            (lengths > 0)

            & (lengths <= MAX_LENGTH)
        ).all()
    )

    repeats, _ = encode_texts(
        texts[:BATCH_SIZE]
    )

    repeat_difference = float(

        np.max(
            np.abs(
                repeats - x[:BATCH_SIZE]
            )
        )
    )

    check(
        f"Fold {fold} | Repeated embedding consistency",

        repeat_difference <= 1e-6
    )

    embedding_path = (

        EMBEDDINGS

        / f"06D_contextual_embeddings_outer_{fold:02d}.npy"
    )

    metadata_path = (

        EMBEDDINGS

        / f"06D_contextual_metadata_outer_{fold:02d}.csv"
    )

    saved_metadata = metadata.copy()

    saved_metadata.insert(
        0,
        "embedding_row",
        np.arange(len(metadata))
    )

    saved_metadata[
        "effective_token_length"
    ] = lengths

    fold_configurations = configurations.loc[

        configurations["outer_fold"].eq(fold)
    ]

    weight_cache = {}

    frames = []

    for row in fold_configurations.itertuples(
        index=False
    ):

        weighting = row.weighting

        if weighting not in weight_cache:

            model_row = model_register.loc[

                model_register["outer_fold"].eq(fold)

                & model_register["weighting"].eq(
                    weighting
                )
            ]

            check(
                "Unique model register entry",

                len(model_row) == 1
            )

            model_row = model_row.iloc[0]

            model_path = verified_source(

                model_row["model_path"],

                [
                    lock_inventory,
                    manifest_inventory
                ]
            )

            check(
                "Model register checksum",

                sha256(model_path)
                == model_row["model_sha256"]
            )

            bundle = joblib.load(model_path)

            weight_cache[weighting] = (

                predict_probabilities(

                    bundle,

                    x,

                    fold,

                    weighting,

                    development
                )
            )

            del bundle

        probabilities, trainable, prevalence = (
            weight_cache[weighting]
        )

        threshold = float(
            row.classification_threshold
        )

        binary = (

            probabilities >= threshold

        ).astype(np.int8)

        output = {

            column: metadata[column].to_numpy()

            for column in metadata.columns
        }

        output.update({

            "configuration": row.configuration,

            "weighting": weighting,

            "selected_C": 10.0,

            "classification_threshold": threshold,

            "analysis_role": "EXPLORATORY"
        })

        for j, label in enumerate(target_names):

            output[f"prob__{label}"] = (
                probabilities[:, j]
            )

            output[f"pred__{label}"] = (
                binary[:, j]
            )

            output[f"trainable__{label}"] = int(
                trainable[j]
            )

            output[f"prevalence__{label}"] = float(
                prevalence[j]
            )

        frame = pd.DataFrame(output)

        check(
            "Operational output excludes gold columns",

            not any(

                column.startswith("gold__")

                for column in frame.columns
            )
        )

        check(
            "Prediction record count",

            len(frame) == EXPECTED_TEST[fold]
        )

        frames.append(frame)

        child_predictions = binary[:, 9:]

        profiles.append({

            "outer_fold": fold,

            "configuration": row.configuration,

            "weighting": weighting,

            "classification_threshold": threshold,

            "records": len(frame),

            "embedding_dimensions": DIMENSIONS,

            "prediction_dimensions": 49,

            "trainable_targets": int(trainable.sum()),

            "constant_targets": int((~trainable).sum()),

            "empty_child_predictions": int(

                (child_predictions.sum(axis=1) == 0).sum()
            ),

            "mean_predicted_child_cardinality": float(

                child_predictions.sum(axis=1).mean()
            ),

            "mean_effective_token_length": float(

                lengths.mean()
            ),

            "maximum_effective_token_length": int(

                lengths.max()
            ),

            "records_at_maximum_length": int(

                (lengths == MAX_LENGTH).sum()
            ),

            "maximum_repeated_embedding_difference":
                repeat_difference,

            "analysis_role": "EXPLORATORY"
        })

        print(
            f"{row.configuration} | "
            f"Threshold={threshold:.2f} | "
            f"Predictions={len(frame)} | PASS"
        )

    fold_predictions = pd.concat(

        frames,

        ignore_index=True
    )

    check(
        "Unique configuration/requirement predictions",

        not fold_predictions.duplicated(

            subset=[
                "configuration",
                "requirementID"
            ]

        ).any()
    )

    check(
        "Four complete prediction configurations",

        len(fold_predictions)
        == EXPECTED_TEST[fold] * 4
    )

    prediction_path = (

        PREDICTIONS

        / f"06D_contextual_predictions_outer_{fold:02d}.csv"
    )

    save_array(
        embedding_path,
        x
    )

    save_csv(
        metadata_path,
        saved_metadata
    )

    save_csv(
        prediction_path,
        fold_predictions
    )

    recovered = np.load(

        embedding_path,

        allow_pickle=False
    )

    check(
        "Serialized embedding reproduction",

        np.array_equal(recovered, x)
    )

    prediction_records += len(
        fold_predictions
    )

    print(
        f"Fold {fold} | "
        f"Embeddings and predictions locked | "
        f"Seconds={time.perf_counter() - fold_start:.2f}"
    )

    del (
        x,
        recovered,
        batches,
        frames,
        weight_cache,
        fold_predictions
    )

    gc.collect()

check(
    "Complete held-out prediction records",

    prediction_records == 6904
)


# ============================================================
# 12. LOCK PREDICTIONS AND EXPORT MANIFEST
# ============================================================

profiles_frame = pd.DataFrame(profiles)

check(
    "Twelve inference profiles",
    len(profiles_frame) == 12
)

prediction_artifacts = [

    {
        "path": relative(path),
        "sha256": sha256(path)
    }

    for path in SAVED
]

check(
    "Nine locked inference artifacts",

    len(prediction_artifacts) == 9
)

check(
    "Training lock remained unchanged",

    sha256(TRAINING_LOCK)
    == EXPECTED_TRAINING_LOCK
)

check(
    "Training manifest remained unchanged",

    sha256(TRAINING_MANIFEST)
    == EXPECTED_TRAINING_MANIFEST
)

# Confirm all registered inputs remained unchanged.

for name, expected in SOURCES.items():

    check(
        f"Source preserved: {name}",

        sha256(resolve(name)) == expected
    )

prediction_lock = {

    "research_name": "DSHC",

    "phase": 11,

    "script": "06D",

    "status": "CONTEXTUAL_PREDICTIONS_LOCKED",

    "analysis_role": "EXPLORATORY",

    "checkpoint_revision": REVISION,

    "training_lock_sha256":
        EXPECTED_TRAINING_LOCK,

    "training_manifest_sha256":
        EXPECTED_TRAINING_MANIFEST,

    "completed_outer_folds": [1, 2, 3],

    "heldout_requirements": 1726,

    "classifier_configurations": 4,

    "prediction_records": prediction_records,

    "embedding_dimensions": DIMENSIONS,

    "target_dimensions": 49,

    "gold_outcomes_loaded": False,

    "heldout_performance_evaluated": False,

    "additional_model_training": False,

    "thresholds_changed": False,

    "primary_classifier_changed": False,

    "exported_artifacts": prediction_artifacts
}

save_json(
    OUTPUT_LOCK,
    prediction_lock
)

save_csv(
    PROFILE_PATH,
    profiles_frame
)

save_csv(
    VALIDATION_PATH,
    pd.DataFrame(CHECKS)
)

peak_allocated = (

    torch.cuda.max_memory_allocated(0)

    / 1024 ** 2
)

peak_reserved = (

    torch.cuda.max_memory_reserved(0)

    / 1024 ** 2
)

elapsed = time.perf_counter() - START

document = {

    "research_name": "DSHC",

    "phase": 11,

    "script": "06D",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "analysis_role": "EXPLORATORY",

    "checkpoint_revision": REVISION,

    "encoder_trainable": False,

    "heldout_requirements": 1726,

    "prediction_records": prediction_records,

    "completed_outer_folds": 3,

    "embedding_dimensions": DIMENSIONS,

    "classifier_configurations": 4,

    "serialized_classifier_bundles_reused": 6,

    "prediction_lock_sha256": sha256(
        OUTPUT_LOCK
    ),

    "peak_allocated_gpu_mib": peak_allocated,

    "peak_reserved_gpu_mib": peak_reserved,

    "execution_seconds": elapsed,

    "validation_checks": len(CHECKS),

    "failed_validation_checks": 0,

    "gold_outcomes_loaded": False,

    "heldout_performance_evaluated": False,

    "additional_model_training": False,

    "thresholds_changed": False,

    "original_phase10_preserved": True,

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

save_json(
    OUTPUT_MANIFEST,
    document
)


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("06D | FINAL HELD-OUT CONTEXTUAL INFERENCE SUMMARY")
print("=" * 72)

print("Outer folds completed          : 3")
print("Held-out requirements          : 1726")
print("Embedding dimensions           : 768")
print("Classifier configurations      : 4")
print("Original contextual models used: 6")
print("Locked embedding matrices      : 3")
print("Locked prediction files        : 3")
print(f"Locked prediction records      : {prediction_records}")
print(f"Peak allocated GPU memory      : {peak_allocated:.2f} MiB")
print(f"Peak reserved GPU memory       : {peak_reserved:.2f} MiB")
print(f"Execution seconds              : {elapsed:.2f}")
print(f"Validation checks              : {len(CHECKS)}")
print("Failed validation checks       : 0")

print("\nCONTEXTUAL INFERENCE PROFILES")

print(

    profiles_frame[[
        "outer_fold",
        "configuration",
        "classification_threshold",
        "records",
        "trainable_targets",
        "empty_child_predictions",
        "mean_predicted_child_cardinality"
    ]].to_string(index=False)
)

print("\nRESEARCH STATUS")
print("Frozen encoder inference       : COMPLETED")
print("Held-out contextual embeddings : LOCKED")
print("Held-out contextual predictions: LOCKED")
print("Gold outcomes loaded           : NO")
print("Held-out performance evaluated : NO")
print("Additional model training      : NO")
print("Classification thresholds      : PRESERVED")
print("Original Phase 10 conclusions  : PRESERVED")
print("Research role                  : EXPLORATORY")
print("Frozen artifacts modified      : NO")

print("\nPREDICTION LOCK CHECKSUM")
print(sha256(OUTPUT_LOCK))

print("\nMANIFEST CHECKSUM")
print(sha256(OUTPUT_MANIFEST))

print("\n" + "=" * 72)
print("06D | HELD-OUT CONTEXTUAL INFERENCE COMPLETED")
print("=" * 72)

del encoder

gc.collect()

torch.cuda.empty_cache()
