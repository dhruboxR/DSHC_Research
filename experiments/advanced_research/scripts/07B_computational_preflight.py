from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError

import ast
import hashlib
import json
import os
import platform
import shutil
import sys


ROOT = Path.cwd()

ADV = ROOT / "experiments/advanced_research"

C = ADV / "configs"
V = ADV / "outputs/validated"

MANIFEST = (
    V / "07B_computational_preflight_manifest.json"
)

CHECKS = []
SOURCES = {}


def check(name, condition):

    CHECKS.append({

        "check": name,

        "passed": bool(condition)
    })

    if not condition:

        raise RuntimeError(name)


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def register(path):

    path = path.resolve()

    check(
        f"Source exists: {path.name}",
        path.is_file()
    )

    SOURCES[str(path)] = sha256(path)

    return path


def package_version(name):

    try:

        return version(name)

    except PackageNotFoundError:

        return "NOT_INSTALLED"


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("07B | COMPUTATIONAL AND MODEL AVAILABILITY PREFLIGHT")
print("=" * 72)

check(
    "Preflight not previously completed",
    not MANIFEST.exists()
)


# ============================================================
# 1. VERIFY ADVANCED PROTOCOL
# ============================================================

previous = register(

    V / "07A_advanced_experimental_protocol_manifest.json"
)

check(

    "Protocol manifest integrity",

    sha256(previous)

    == "73f94cecee26d024825c2f4f860da3c34"
       "d732c124ed2ec29900a7855f9f466be"
)

previous_document = json.loads(
    previous.read_text()
)

for artifact in previous_document[
    "exported_artifacts"
]:

    path = ROOT / artifact["path"]

    check(

        f"Verified artifact: {path.name}",

        path.is_file()

        and sha256(path) == artifact["sha256"]
    )

    register(path)

protocol_path = register(

    C / "07A_advanced_experimental_protocol.json"
)

check(

    "Original protocol checksum",

    sha256(protocol_path)

    == "8d73f9c77b022c38f238e242220f8cf"
       "7e68519caea473121995b9e821f9a0c19"
)

protocol = json.loads(
    protocol_path.read_text()
)

check(

    "Training remains unauthorized",

    not protocol["authorization"][
        "model_training_authorized"
    ]
)

print("Advanced protocol integrity: PASS")


# ============================================================
# 2. SYSTEM RESOURCE INSPECTION
# ============================================================

GIB = 1024 ** 3

system = {

    "operating_system": platform.platform(),

    "python_version": sys.version,

    "python_executable": sys.executable,

    "logical_cpu_count": os.cpu_count()
}

memory = {}

meminfo = Path("/proc/meminfo")

if meminfo.is_file():

    for line in meminfo.read_text().splitlines():

        key, _, value = line.partition(":")

        if key in [

            "MemTotal",

            "MemAvailable",

            "SwapTotal",

            "SwapFree"
        ]:

            memory[key] = round(

                int(value.split()[0])

                * 1024 / GIB,

                3
            )

system["memory_gib"] = memory

disk = shutil.disk_usage(ROOT)

system["project_disk"] = {

    "total_gib": round(disk.total / GIB, 3),

    "used_gib": round(disk.used / GIB, 3),

    "free_gib": round(disk.free / GIB, 3)
}

print("\nSYSTEM RESOURCES")

for key, value in system.items():

    print(f"{key}: {value}")


# ============================================================
# 3. MACHINE LEARNING PACKAGE INVENTORY
# ============================================================

package_names = [

    "numpy",

    "pandas",

    "scipy",

    "scikit-learn",

    "joblib",

    "torch",

    "transformers",

    "tokenizers",

    "sentence-transformers",

    "accelerate",

    "datasets",

    "safetensors",

    "huggingface-hub",

    "sentencepiece",

    "protobuf",

    "matplotlib",

    "seaborn"
]

packages = {

    name: package_version(name)

    for name in package_names
}

print("\nMACHINE LEARNING LIBRARIES")

for name, installed in packages.items():

    print(f"{name:25s}: {installed}")


# ============================================================
# 4. GPU AND CUDA INSPECTION
# ============================================================

gpu_profile = {

    "cuda_available": False,

    "device_count": 0,

    "devices": [],

    "inspection_error": None
}

try:

    import torch

    gpu_profile["torch_version"] = str(
        torch.__version__
    )

    gpu_profile["compiled_cuda_version"] = (
        torch.version.cuda
    )

    gpu_profile["cuda_available"] = (
        torch.cuda.is_available()
    )

    if gpu_profile["cuda_available"]:

        gpu_profile["device_count"] = (
            torch.cuda.device_count()
        )

        for index in range(
            torch.cuda.device_count()
        ):

            properties = (
                torch.cuda.get_device_properties(
                    index
                )
            )

            free, total = (
                torch.cuda.mem_get_info(index)
            )

            gpu_profile["devices"].append({

                "device_index": index,

                "name": properties.name,

                "total_vram_gib": round(
                    total / GIB,
                    3
                ),

                "free_vram_gib": round(
                    free / GIB,
                    3
                ),

                "compute_capability": [

                    properties.major,

                    properties.minor
                ]
            })

        gpu_profile["bf16_supported"] = (
            torch.cuda.is_bf16_supported()
        )

except Exception as error:

    gpu_profile["inspection_error"] = str(error)

print("\nGPU AND CUDA PROFILE")

print(

    json.dumps(
        gpu_profile,
        indent=2
    )
)


# ============================================================
# 5. HUGGING FACE LOCAL CACHE INSPECTION
# ============================================================

default_hf_home = (

    Path(

        os.environ.get(

            "XDG_CACHE_HOME",

            str(Path.home() / ".cache")
        )
    )

    / "huggingface"
)

hf_home = Path(

    os.environ.get(

        "HF_HOME",

        str(default_hf_home)
    )

).expanduser()

cache = Path(

    os.environ.get(

        "HF_HUB_CACHE",

        os.environ.get(

            "HUGGINGFACE_HUB_CACHE",

            str(hf_home / "hub")
        )
    )

).expanduser()

cached_models = []

if cache.is_dir():

    for repository in sorted(
        cache.glob("models--*")
    ):

        snapshots = repository / "snapshots"

        if not snapshots.is_dir():

            continue

        for snapshot in sorted(
            snapshots.iterdir()
        ):

            if not snapshot.is_dir():

                continue

            config_path = snapshot / "config.json"

            model_config = {}

            if config_path.is_file():

                try:

                    model_config = json.loads(
                        config_path.read_text()
                    )

                except Exception:

                    model_config = {}

            weight_files = [

                path

                for path in snapshot.iterdir()

                if path.is_file()

                and path.suffix in [
                    ".safetensors",
                    ".bin"
                ]

                and path.name.startswith(
                    ("model", "pytorch_model")
                )
            ]

            tokenizer_files = [

                path.name

                for path in snapshot.iterdir()

                if path.is_file()

                and path.name in [

                    "tokenizer.json",

                    "tokenizer_config.json",

                    "vocab.txt",

                    "vocab.json",

                    "merges.txt",

                    "sentencepiece.bpe.model",

                    "spiece.model"
                ]
            ]

            cached_models.append({

                "repository": (

                    repository.name
                    .removeprefix("models--")
                    .replace("--", "/")
                ),

                "revision": snapshot.name,

                "snapshot_path": str(snapshot),

                "model_type": model_config.get(
                    "model_type",
                    "UNKNOWN"
                ),

                "hidden_size": model_config.get(
                    "hidden_size"
                ),

                "config_available": (
                    config_path.is_file()
                ),

                "weight_files": [

                    path.name

                    for path in weight_files
                ],

                "weight_size_mib": round(

                    sum(

                        path.stat().st_size

                        for path in weight_files

                    ) / 1024 ** 2,

                    3
                ),

                "tokenizer_files": tokenizer_files,

                "runtime_loading_verified": False
            })

print("\nLOCAL MODEL CACHE")

print("Cache location:", cache)

print("Cached snapshots:", len(cached_models))

for model in cached_models:

    print("\nMODEL:", model["repository"])

    print("Revision:", model["revision"])

    print("Architecture:", model["model_type"])

    print("Hidden size:", model["hidden_size"])

    print("Config available:", model["config_available"])

    print("Weights:", model["weight_files"])

    print("Weight size MiB:", model["weight_size_mib"])

    print("Tokenizer files:", model["tokenizer_files"])


# ============================================================
# 6. ORIGINAL DATASET LOADER INTERFACE
# ============================================================

loader_path = register(

    ROOT / "experiments/baselines/scripts/"
    "dshc_dataset_loader.py"
)

loader_source = loader_path.read_text()

tree = ast.parse(loader_source)

loader_interfaces = []

for node in tree.body:

    if isinstance(node, ast.ClassDef):

        methods = []

        for child in node.body:

            if isinstance(child, ast.FunctionDef):

                methods.append({

                    "method": child.name,

                    "arguments": ast.unparse(
                        child.args
                    )
                })

        loader_interfaces.append({

            "class": node.name,

            "methods": methods
        })

print("\nORIGINAL DATASET LOADER INTERFACE")

for item in loader_interfaces:

    print("\nCLASS:", item["class"])

    for method in item["methods"]:

        print(

            f'{method["method"]}'
            f'({method["arguments"]})'
        )


# ============================================================
# 7. PRELIMINARY MODEL READINESS
# ============================================================

readiness = [

    (
        "A01",
        "TF-IDF Logistic Regression",
        "LIBRARY_AVAILABLE"
        if packages["scikit-learn"] != "NOT_INSTALLED"
        else "DEPENDENCY_MISSING"
    ),

    (
        "A02",
        "TF-IDF Linear SVM",
        "LIBRARY_AVAILABLE"
        if packages["scikit-learn"] != "NOT_INSTALLED"
        else "DEPENDENCY_MISSING"
    ),

    (
        "A03/A04",
        "Sentence-BERT classifiers",
        "CHECKPOINT_AND_DEPENDENCY_REVIEW_REQUIRED"
    ),

    (
        "A05",
        "Frozen DistilBERT",
        "CHECKPOINT_VERIFICATION_REQUIRED"
    ),

    (
        "A06",
        "Fine-tuned DistilBERT",
        "GPU_TRAINING_PILOT_REQUIRED"
    ),

    (
        "A07",
        "Fine-tuned BERT",
        "GPU_TRAINING_PILOT_REQUIRED"
    ),

    (
        "A08",
        "Fine-tuned RoBERTa",
        "GPU_TRAINING_PILOT_REQUIRED"
    ),

    (
        "A09",
        "Hierarchy-aware contextual classifier",
        "ARCHITECTURE_AND_MEMORY_REVIEW_REQUIRED"
    ),

    (
        "A10",
        "Fixed-prompt LLM classifier",
        "CONDITIONAL_MODEL_AND_PROTOCOL_REVIEW"
    )
]

print("\nPRELIMINARY MODEL READINESS")

for model_id, name, status in readiness:

    print(f"{model_id:8s} | {name:40s} | {status}")


# ============================================================
# 8. SAVE COMPUTATIONAL PREFLIGHT MANIFEST
# ============================================================

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "script": "07B_computational_preflight",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "system": system,

    "packages": packages,

    "gpu_profile": gpu_profile,

    "huggingface_cache": str(cache),

    "cached_models": cached_models,

    "dataset_loader_interfaces": loader_interfaces,

    "preliminary_model_readiness": [

        {

            "model_id": model_id,

            "name": name,

            "status": status
        }

        for model_id, name, status in readiness
    ],

    "computational_inspection_completed": True,

    "transformer_training_feasibility_verified": False,

    "model_weights_loaded": False,

    "model_downloads_performed": False,

    "model_training_performed": False,

    "heldout_outcomes_loaded": False,

    "protocol_approved": False,

    "original_artifacts_modified": False,

    "validation_checks": len(CHECKS),

    "failed_validation_checks": 0,

    "source_artifacts": SOURCES
}

MANIFEST.write_text(

    json.dumps(

        manifest,

        indent=2
    ) + "\n"
)


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("07B | FINAL COMPUTATIONAL PREFLIGHT SUMMARY")
print("=" * 72)

print("CUDA available             :",
      gpu_profile["cuda_available"])

print("GPU devices                :",
      gpu_profile["device_count"])

print("Libraries inspected        :", len(packages))

print("Cached model snapshots     :", len(cached_models))

print("Free project disk GiB      :",
      system["project_disk"]["free_gib"])

print("Available system RAM GiB   :",
      memory.get("MemAvailable", "N/A"))

print("Validation checks          :", len(CHECKS))

print("Failed validation checks   : 0")

print("\nRESEARCH STATUS")

print("Computational inspection    : COMPLETED")
print("Model availability inventory: COMPLETED")
print("Transformer training pilot  : PENDING")
print("Model-specific protocols    : PENDING")
print("Protocol approval           : PENDING")
print("Model downloads             : NO")
print("Model training              : NO")
print("Held-out outcomes loaded    : NO")
print("Frozen artifacts modified   : NO")

print("\nManifest checksum:")

print(sha256(MANIFEST))

print("=" * 72)
print("07B | COMPUTATIONAL PREFLIGHT COMPLETED")
print("=" * 72)
