import ast
import hashlib
import json

from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


ROOT = Path.cwd()

BASE = ROOT / "experiments/baselines"
WORK = ROOT / "experiments/independent_evaluation"

FROZEN = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

CONFIG = WORK / "configs"
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"

for directory in [CONFIG, TABLES, VALIDATED]:
    directory.mkdir(parents=True, exist_ok=True)

CHECKS = []
SAVED = []
SOURCES = {}

EXPECTED_COUNTS = {
    1: 860,
    2: 934,
    3: 779
}

MANIFEST_HASH = (
    "a109f60d8e1aec0cf51440acf0724379"
    "ab0724a81796bf8dbb37790d8d81511b"
)


def check(name, condition):

    condition = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if condition else "FAIL"
    })

    if not condition:
        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def relative(path):
    return str(path.relative_to(ROOT))


def save_json(path, content):

    path.write_text(
        json.dumps(content, indent=2) + "\n"
    )

    SAVED.append(path)


def save_table(name, rows, columns=None):

    path = TABLES / name

    pd.DataFrame(
        rows,
        columns=columns
    ).to_csv(path, index=False)

    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
print("02 | INDEPENDENT BASE MODEL INTEGRATION")
print("=" * 72)


# ----------------------------------------------------------
# 1. Protocol approval and frozen integrity
# ----------------------------------------------------------

approval_path = (
    CONFIG /
    "01B_practical_effect_calibration_contract.json"
)

approval = json.loads(approval_path.read_text())

SOURCES[relative(approval_path)] = sha256(
    approval_path
)

check(
    "Scientific reconciliation approved",
    approval["researcher_explicit_approval"] is True
)

for key in [
    "additional_training_authorized",
    "independent_prediction_authorized",
    "reserved_calibration_access_authorized",
    "outer_test_access_authorized"
]:

    check(
        f"Protected authorization: {key}",
        approval[key] is False
    )

manifest_path = (
    FROZEN / "DSHC_v1_release_manifest.json"
)

check(
    "Frozen release manifest verified",
    sha256(manifest_path) == MANIFEST_HASH
)

release = json.loads(manifest_path.read_text())

check(
    "Frozen inventory size",
    len(release["artifacts"]) == 422
)

frozen_hashes = {}

for artifact in release["artifacts"]:

    path = FROZEN / artifact["path"]

    check(
        f"Frozen checksum: {artifact['path']}",
        path.is_file()
        and sha256(path) == artifact["sha256"]
    )

    frozen_hashes[path] = artifact["sha256"]


# ----------------------------------------------------------
# 2. Recover original model implementation interfaces
# ----------------------------------------------------------

source_files = [
    "04_tfidf_logistic_classification_baseline.py",
    "05_specification_defect_baselines.py",
    "dshc_training_preprocessing.py",
    "dshc_dataset_loader.py"
]

interfaces = []
interface_details = []

for filename in source_files:

    path = BASE / "scripts" / filename

    check(
        f"Original source available: {filename}",
        path.is_file()
    )

    SOURCES[relative(path)] = sha256(path)

    source = path.read_text()
    tree = ast.parse(source)

    for node in ast.walk(tree):

        if isinstance(node, ast.ClassDef):

            interfaces.append({
                "source": filename,
                "interface": node.name,
                "type": "CLASS",
                "line": node.lineno
            })

            interface_details.append(
                ast.get_source_segment(source, node)
            )

        elif isinstance(node, ast.FunctionDef):

            if node.name in {
                "fit_model",
                "select_configuration",
                "select_C",
                "save_model",
                "load_batch",
                "predict_proba",
                "predict",
                "fit"
            }:

                interfaces.append({
                    "source": filename,
                    "interface": node.name,
                    "type": "FUNCTION",
                    "line": node.lineno
                })

                interface_details.append(
                    ast.get_source_segment(source, node)
                )

check(
    "Original model interfaces recovered",
    len(interfaces) > 0
)


# ----------------------------------------------------------
# 3. Discover existing final-refit model registers
# ----------------------------------------------------------

register_sources = []
candidate_models = []

for path in sorted(
    (BASE / "outputs").rglob("*.csv")
):

    name = path.name.lower()

    if not (
        "refit" in name
        or "model_register" in name
    ):
        continue

    header = pd.read_csv(path, nrows=0)

    columns = set(header.columns)

    if not {
        "outer_fold",
        "model_path"
    } <= columns:
        continue

    selected_columns = [
        column
        for column in [
            "model_id",
            "target",
            "population",
            "outer_fold",
            "crossfit_fold",
            "selected_C",
            "development_records",
            "training_records",
            "model_path",
            "model_sha256",
            "sha256",
            "outer_test_predictions_generated",
            "evaluation_scope"
        ]
        if column in columns
    ]

    table = pd.read_csv(
        path,
        usecols=selected_columns
    )

    SOURCES[relative(path)] = sha256(path)

    register_sources.append({
        "source": relative(path),
        "records": len(table),
        "columns": ";".join(selected_columns)
    })

    for _, row in table.iterrows():

        model_id = str(
            row.get("model_id", "")
        )

        if model_id == "":

            if path.name.startswith("04_"):
                model_id = "B02"
            else:
                continue

        if model_id not in {"B02", "D02"}:
            continue

        if model_id == "D02":

            if str(row.get("target", "")) != (
                "non_conformance"
            ):
                continue

        if "population" in columns:

            if str(row["population"]) != "primary":
                continue

        if "crossfit_fold" in columns:

            value = row["crossfit_fold"]

            if (
                not pd.isna(value)
                and str(value).lower() not in {
                    "none",
                    "final",
                    "final_refit"
                }
            ):
                continue

        elif "refit" not in name:

            # A generic register without crossfit metadata
            # cannot establish final-refit identity.

            continue

        fold = int(row["outer_fold"])

        check(
            "Valid final refit outer fold",
            fold in EXPECTED_COUNTS
        )

        model_path = (
            ROOT / str(row["model_path"])
        ).resolve()

        check(
            "Model path within baseline workspace",
            model_path.is_relative_to(BASE.resolve())
        )

        exists = model_path.is_file()

        actual_hash = (
            sha256(model_path)
            if exists else None
        )

        registered_hash = row.get(
            "model_sha256",
            row.get("sha256")
        )

        hash_verified = (
            exists
            and not pd.isna(registered_hash)
            and actual_hash == str(registered_hash)
        )

        count = row.get(
            "development_records",
            row.get("training_records")
        )

        count_verified = (
            not pd.isna(count)
            and float(count) == EXPECTED_COUNTS[fold]
        )

        selected_C = row.get("selected_C")

        C_verified = (
            not pd.isna(selected_C)
            and float(selected_C) in [0.1, 1.0, 10.0]
        )

        # Candidate identity and provenance are assessed
        # without deserializing the model.

        candidate_models.append({
            "model_id": model_id,
            "outer_fold": fold,
            "target": (
                "non_conformance"
                if model_id == "D02"
                else "hierarchical_classification"
            ),
            "source_register": relative(path),
            "model_path": relative(model_path),
            "model_exists": exists,
            "model_sha256": actual_hash,
            "registered_hash_verified": hash_verified,
            "selected_C": (
                float(selected_C)
                if not pd.isna(selected_C)
                else None
            ),
            "C_verified": C_verified,
            "training_records": (
                int(count)
                if not pd.isna(count)
                else None
            ),
            "training_count_verified": count_verified,
            "model_deserialized": False
        })


# ----------------------------------------------------------
# 4. Reconcile required final model identities
# ----------------------------------------------------------

registry = []

for model_id in ["B02", "D02"]:

    for fold in [1, 2, 3]:

        matches = [
            row for row in candidate_models
            if row["model_id"] == model_id
            and row["outer_fold"] == fold
        ]

        verified = [
            row for row in matches
            if row["registered_hash_verified"]
            and row["C_verified"]
            and row["training_count_verified"]
        ]

        unique_models = {
            row["model_path"]
            for row in verified
        }

        verified_settings = {
            (
                row["model_sha256"],
                row["selected_C"],
                row["training_records"]
            )
            for row in verified
        }

        if (
            len(unique_models) == 1
            and len(verified_settings) == 1
        ):

            selected = verified[0].copy()

            selected["status"] = (
                "VERIFIED_REFIT_ARTIFACT"
            )

        else:

            selected = {
                "model_id": model_id,
                "outer_fold": fold,
                "model_path": None,
                "selected_C": None,
                "training_records": None,
                "model_sha256": None,
                "status": "RECONCILIATION_REQUIRED"
            }

        selected["candidate_records"] = len(matches)

        registry.append(selected)

verified_count = sum(
    row["status"] == "VERIFIED_REFIT_ARTIFACT"
    for row in registry
)


# ----------------------------------------------------------
# 5. Register final inference configuration
# ----------------------------------------------------------

model_contract = {
    "research_name": "DSHC",
    "phase": 9,
    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "primary_classifier": "B02",
    "primary_defect_predictor": "D02",
    "primary_defect": "non_conformance",

    "primary_population": "primary",

    "training_scope": "Current outer development only",

    "final_tuning_stage": "final_refit_tuning",

    "final_tuning_roles": [
        "refit_tuning_fit",
        "refit_tuning_validation"
    ],

    "final_training_records": EXPECTED_COUNTS,

    "classification_threshold": 0.5,
    "defect_threshold": 0.5,

    "C_candidates": [0.1, 1.0, 10.0],

    "classifier_selection_metric": (
        "Mean validation child micro-F1"
    ),

    "defect_selection_metric": (
        "Mean validation average precision"
    ),

    "tie_break": (
        "First candidate in registered grid"
    ),

    "tfidf": {
        "analyzer": "word",
        "ngram_range": [1, 2],
        "min_df": 2,
        "max_features": 20000,
        "sublinear_tf": True,
        "lowercase": True,
        "norm": "l2",
        "stop_words": None
    },

    "logistic_regression": {
        "solver": "lbfgs",
        "regularization": "L2",
        "max_iter": 2000,
        "class_weight": None,
        "random_state": 42
    },

    "expected_final_models": 6,
    "verified_final_model_artifacts": verified_count,

    "reuse_existing_final_models_preferred": True,
    "model_deserialization_performed": False,
    "synthetic_inference_validated": False,

    "additional_training_authorized": False,
    "independent_prediction_authorized": False,
    "reserved_calibration_access_authorized": False,
    "outer_test_access_authorized": False,

    "hypotheses_tested": False,

    "registered_models": registry,

    "source_artifacts": SOURCES
}


# ----------------------------------------------------------
# 6. Artifact preservation
# ----------------------------------------------------------

for path, expected in frozen_hashes.items():

    check(
        f"Frozen artifact preserved: {path.name}",
        sha256(path) == expected
    )

for source, expected in SOURCES.items():

    check(
        f"Inherited source preserved: {source}",
        sha256(ROOT / source) == expected
    )


# ----------------------------------------------------------
# 7. Save outputs
# ----------------------------------------------------------

save_table(
    "02_original_model_interface_register.csv",
    interfaces
)

save_table(
    "02_refit_source_register.csv",
    register_sources,
    columns=["source", "records", "columns"]
)

save_table(
    "02_final_model_candidates.csv",
    candidate_models
)

save_table(
    "02_final_base_model_register.csv",
    registry
)

interface_path = (
    VALIDATED / "02_recovered_model_interfaces.txt"
)

interface_path.write_text(
    "\n\n" + "\n\n".join(interface_details)
)

SAVED.append(interface_path)

save_json(
    CONFIG / "02_final_base_model_contract.json",
    model_contract
)

save_table(
    "02_validation_checks.csv",
    CHECKS
)

save_json(
    VALIDATED /
    "02_independent_base_model_manifest.json",
    {
        "script": Path(__file__).name,
        "status": "SOURCE_AND_ARTIFACT_AUDIT_COMPLETED",
        "frozen_artifacts_verified": len(frozen_hashes),
        "expected_final_models": 6,
        "verified_final_models": verified_count,
        "validation_checks": len(CHECKS),
        "failed_validation_checks": 0,

        "input_artifacts": SOURCES,

        "artifacts": [
            {
                "path": relative(path),
                "sha256": sha256(path)
            }
            for path in SAVED
        ],

        "model_training_performed": False,
        "model_deserialization_performed": False,
        "reserved_data_loaded": False
    }
)


# ----------------------------------------------------------
# 8. Compact summary
# ----------------------------------------------------------

print("\n" + "=" * 72)
print("02 | FINAL BASE MODEL INTEGRATION SUMMARY")
print("=" * 72)

print(f"Frozen artifacts verified    : {len(frozen_hashes)}")
print(f"Original sources recovered   : {len(source_files)}")
print(f"Model interfaces recovered   : {len(interfaces)}")
print(f"Refit registers discovered   : {len(register_sources)}")
print(f"Candidate model records      : {len(candidate_models)}")
print(f"Final model artifacts verified: {verified_count}/6")
print(f"Validation checks            : {len(CHECKS)}")
print("Failed validation checks     : 0")

print("\nFINAL MODEL REGISTER")

table = pd.DataFrame(registry)

print(
    table[[
        "model_id",
        "outer_fold",
        "selected_C",
        "training_records",
        "status"
    ]].to_string(index=False)
)

print("\nRESEARCH STATUS")
print("Original model implementations: RECOVERED")
print("Final model provenance audit  : COMPLETED")

print(
    "Final model artifact recovery : "
    + (
        "COMPLETED"
        if verified_count == 6
        else "RECONCILIATION REQUIRED"
    )
)

print("Guarded inference interface   : PENDING")
print("Synthetic inference validation: PENDING")
print("Additional model training     : NO")
print("Models deserialized           : NO")
print("Independent prediction        : BLOCKED")
print("Reserved calibration access   : BLOCKED")
print("Outer test access             : BLOCKED")
print("Frozen artifacts modified     : NO")

print("\n" + "=" * 72)
print("02 | BASE MODEL PROVENANCE AUDIT COMPLETED")
print("=" * 72)
