from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json


# ============================================================
# 09B | PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

ADV = ROOT / "experiments/advanced_research"

V = ADV / "outputs/validated"

C = ADV / "configs"

HISTORICAL = (

    ROOT / "experiments/research_extension/outputs/validated"
)

CONTRACT = (

    C / "09B_contextual_empirical_training_contract.json"
)

MANIFEST = (

    V / "09B_contextual_empirical_protocol_manifest.json"
)

CHECKS = 0

VERIFIED = {}


parser = argparse.ArgumentParser(

    description="09B contextual empirical protocol approval"
)

parser.add_argument(

    "--approve",

    action="store_true"
)

args = parser.parse_args()


# ============================================================
# 1. VALIDATION UTILITIES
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

        f"Required artifact available: {path.name}",

        path.is_file()
    )

    require(

        f"Original checksum verified: {path.name}",

        sha256(path) == digest
    )

    VERIFIED[relative(path)] = digest

    return path


def read_json(path):

    return json.loads(
        path.read_text()
    )


def save_json(path, document):

    with path.open("x", encoding="utf-8") as handle:

        json.dump(

            document,

            handle,

            indent=2,

            ensure_ascii=False,

            allow_nan=False
        )


def recover_config(digest):

    matches = [

        path

        for path in C.rglob("*.json")

        if sha256(path) == digest
    ]

    require(

        "Unique original approved configuration",

        len(matches) == 1
    )

    return verify(

        matches[0],

        digest
    )


print("=" * 72)

print("DSHC RESEARCH")

print("PHASE 13 | ADVANCED DSHC RESEARCH")

print("09B | CONTEXTUAL EMPIRICAL PROTOCOL APPROVAL")

print("=" * 72)


# ============================================================
# 2. VERIFY ORIGINAL EXPERIMENTAL EVIDENCE
# ============================================================

preflight_path = verify(

    V / "09A_frozen_encoder_synthetic_preflight_manifest.json",

    "a9480174ea378bdf83ec0fe4c67d8d2d6"
    "cf06bb268ad766d6317f980b2dc1f27"
)

preflight = read_json(preflight_path)

require(

    "Original synthetic inference completed",

    preflight["synthetic_inference_status"] == "PASS"

    and preflight["failed_validation_checks"] == 0
)

require(

    "Synthetic preflight did not train encoders",

    preflight["model_training_performed"] is False

    and preflight["encoder_parameters_updated"] is False
)

require(

    "No empirical data accessed during preflight",

    preflight["empirical_dataset_loaded"] is False

    and preflight["empirical_embeddings_generated"] is False
)

for item in preflight["artifacts"]:

    verify(

        ROOT / item["path"],

        item["sha256"]
    )

verify(

    V / "08E_traditional_classifier_training_lock.json",

    "9836db3cb277caec5632ebbae72f8df18"
    "13e1108e6c713120adca38c49bc99eb"
)

verify(

    V / "08E_final_traditional_classifier_refitting_manifest.json",

    "9748d972343ead0c5ab47b3bbb6c73e19"
    "b8d20f549fb6655ec72ca61b9728ec0"
)

model_protocol_path = recover_config(

    "734a2d7e4b199c92492858e4878ad8813"
    "85e0f284d9eb526ce18769a77a13399"
)

original_approval_path = recover_config(

    "d4c37d4e2288d3949e74c803d7a12b8ff"
    "ef85a2ca5fd267b66303ace48c9e01a"
)

model_protocol = read_json(
    model_protocol_path
)

print("\nOriginal experimental provenance: PASS")

print("Frozen encoder synthetic preflight: VERIFIED")

print("Original traditional classifier models: PRESERVED")


# ============================================================
# 3. VERIFY HISTORICAL DISTILBERT EVIDENCE
# ============================================================

historical_manifest = verify(

    HISTORICAL

    / "06B_development_contextual_embedding_manifest.json",

    "f31ae5070afc8b37e488fc73585add0fb4"
    "e838d44941031459c744b0d3437a76"
)

historical_lock = verify(

    HISTORICAL

    / "06B_development_embedding_lock.json",

    "fdf384331380bccea3d784fc2baacb45c"
    "85470fb04032c10ddd742a7bced35ff"
)

print("Phase 11 historical embedding provenance: VERIFIED")


# ============================================================
# 4. RECOVER EXACT EMBEDDING PROTOCOL
# ============================================================

embedding = model_protocol["embedding_models"]

minilm = embedding["MINILM"]

distilbert = embedding["DISTILBERT"]

require(

    "Original MiniLM dimensions",

    minilm["expected_embedding_dimensions"] == 384
)

require(

    "Original MiniLM maximum sequence length",

    minilm["maximum_sequence_length"] == 256
)

require(

    "Original MiniLM batch size",

    minilm["initial_batch_size"] == 8
)

require(

    "Original MiniLM pooling",

    minilm["pooling"]

    == "ORIGINAL_SENTENCE_TRANSFORMER_PIPELINE"
)

require(

    "Original DistilBERT dimensions",

    distilbert["expected_embedding_dimensions"] == 768
)

require(

    "Original DistilBERT pooling dependency",

    distilbert["pooling"]

    == "EXACT_PHASE_11_REGISTERED_POOLING"
)

require(

    "Historical DistilBERT reproduction required",

    distilbert["historical_reproduction_required"] is True
)

require(

    "Original embedding normalization",

    minilm["normalize_embeddings"] is True

    and distilbert["normalize_embeddings"] is True
)

require(

    "Encoder parameters remain frozen",

    embedding["encoder_trainable"] is False
)

require(

    "Original classifier C grid",

    embedding["regularization_C"]

    == [0.01, 0.1, 1.0, 10.0, 100.0]
)

require(

    "Original weighting strategies",

    len(embedding["class_weight"]) == 2

    and "balanced" in embedding["class_weight"]
)

calibration = embedding["svm_calibration"]

require(

    "Original SVM calibration method",

    calibration["method"] == "sigmoid"
)

require(

    "Group-isolated internal calibration",

    calibration["internal_group_folds"] == 3

    and calibration["calibration_scope"]

    == "CURRENT_TRAINING_PARTITION_ONLY"
)

require(

    "Original calibration margin source",

    calibration["calibration_source"]

    == "GROUP_ISOLATED_INTERNAL_OOF_MARGINS"
)

require(

    "Original fallback protocol",

    calibration["invalid_calibration_fallback"]

    == "LAPLACE_SMOOTHED_TRAINING_PREVALENCE"
)

require(

    "Historical calibration fallback reporting",

    calibration["fallback_must_be_reported"] is True
)

require(

    "Held-out embedding extraction restriction",

    embedding["heldout_extraction_before_training_lock"] is False
)

print("Original frozen representation settings: VERIFIED")

print("Original SVM calibration safeguards: VERIFIED")


# ============================================================
# 5. PREPARE CONTEXTUAL AUTHORIZATION CONTRACT
# ============================================================

contract = {

    "research_name": "DSHC",

    "phase": 13,

    "stage": "09B",

    "protocol_status": (

        "APPROVED"

        if args.approve

        else "PENDING_APPROVAL"
    ),

    "analysis_role": "EXPLORATORY",

    "approval_scope": "FROZEN_CONTEXTUAL_DEVELOPMENT_ONLY",

    "original_model_protocol": {

        "path": relative(model_protocol_path),

        "sha256": sha256(model_protocol_path)
    },

    "original_approval": {

        "path": relative(original_approval_path),

        "sha256": sha256(original_approval_path)
    },

    "synthetic_preflight_manifest": {

        "path": relative(preflight_path),

        "sha256": sha256(preflight_path)
    },

    "classification_taxonomy": {

        "parent_targets": 9,

        "child_targets": 40,

        "total_targets": 49
    },

    "development_partition_policy": {

        "outer_folds": [1, 2, 3],

        "development_records": {

            "1": 860,

            "2": 934,

            "3": 779
        },

        "development_slots": 2573,

        "guarded_loader_required": True,

        "project_isolation_required": True,

        "leakage_component_isolation_required": True,

        "original_frozen_partitions_required": True,

        "nested_tuning_required": True,

        "cross_fitted_development_predictions_required": True
    },

    "embedding_models": embedding,

    "traditional_model_policy":

        model_protocol["traditional_models"],

    "threshold_optimization":

        model_protocol["threshold_optimization"],

    "model_selection":

        model_protocol["model_selection"],

    "registered_checkpoints": {

        "MINILM":

            model_protocol["checkpoints"]["MINILM"],

        "DISTILBERT":

            model_protocol["checkpoints"]["DISTILBERT"]
    },

    "runtime_verification": {

        "MINILM": "09A_SYNTHETIC_PASS",

        "DISTILBERT": "09A_SYNTHETIC_PASS"
    },

    "historical_distilbert_reproduction_gate": {

        "required": True,

        "status": "PENDING",

        "historical_manifest": {

            "path": relative(historical_manifest),

            "sha256": sha256(historical_manifest)
        },

        "historical_embedding_lock": {

            "path": relative(historical_lock),

            "sha256": sha256(historical_lock)
        },

        "historical_pooling_recovery_required": True,

        "historical_sequence_length_recovery_required": True,

        "historical_normalization_recovery_required": True,

        "historical_development_embedding_comparison_required": True,

        "unaudited_parameter_substitution_prohibited": True,

        "successful_reproduction_manifest_required_for_A05_training": True
    },

    "model_authorization": {

        "A03": "FROZEN_EMBEDDING_DEVELOPMENT_TRAINING",

        "A04": "FROZEN_EMBEDDING_DEVELOPMENT_TRAINING",

        "A05": "CONDITIONAL_ON_HISTORICAL_REPRODUCTION_PASS",

        "A06": "SYNTHETIC_TRAINING_ONLY",

        "A07": "SYNTHETIC_TRAINING_ONLY",

        "A08": "SYNTHETIC_TRAINING_ONLY",

        "A09": "SEPARATE_PROTOCOL_REQUIRED",

        "A10": "DEFERRED"
    },

    "operational_safeguards": {

        "model_downloads_allowed": False,

        "encoder_fine_tuning_allowed": False,

        "encoder_parameter_updates_allowed": False,

        "gold_operational_features_allowed": False,

        "outer_test_embedding_extraction_allowed": False,

        "outer_test_predictions_allowed": False,

        "outer_test_outcome_access_allowed": False,

        "reserved_calibration_access_allowed": False,

        "external_dataset_evaluation_allowed": False,

        "confirmatory_claims_allowed": False,

        "historical_artifact_modification_allowed": False,

        "downstream_error_estimator_training_allowed": False,

        "downstream_action_risk_training_allowed": False
    }
}


# ============================================================
# 6. DISPLAY APPROVAL SCOPE
# ============================================================

print("\nFROZEN CONTEXTUAL MODEL REGISTER")

for model, status in contract["model_authorization"].items():

    print(

        f"{model:4s} | {status}"
    )

print("\nEMPIRICAL REPRESENTATION SETTINGS")

print("MiniLM maximum sequence length : 256")

print("MiniLM initial batch size       : 8")

print("MiniLM embedding dimensions     : 384")

print("DistilBERT embedding dimensions : 768")

print("DistilBERT historical settings  : REQUIRED")

print("DistilBERT reproduction gate    : PENDING")

print("L2 embedding normalization      : REQUIRED")

print("Encoder parameter updates       : PROHIBITED")

print("Internal SVM calibration folds  : 3")

print("Development slots               : 2573")

print("Outer test outcome access       : PROHIBITED")

print("Independent external evaluation : NOT APPROVED")

print("Research role                   : EXPLORATORY")


# ============================================================
# 7. REQUIRE EXPLICIT APPROVAL
# ============================================================

if not args.approve:

    print("\nREVIEW COMPLETED")

    print("Protocol approval: PENDING")

    print("No files generated.")

    print("Run with --approve after reviewing the scope.")

    raise SystemExit(0)

for path in [CONTRACT, MANIFEST]:

    require(

        f"Output not previously generated: {path.name}",

        not path.exists()
    )

contract["approval_timestamp_utc"] = (

    datetime.now(timezone.utc).isoformat()
)

contract["explicit_approval_flag"] = "--approve"

save_json(

    CONTRACT,

    contract
)

contract_digest = sha256(CONTRACT)

verify(

    CONTRACT,

    contract_digest
)


# ============================================================
# 8. FINAL APPROVAL MANIFEST
# ============================================================

manifest_document = {

    "stage": "09B",

    "description":

        "Contextual empirical protocol approval",

    "analysis_role": "EXPLORATORY",

    "approval_status": "APPROVED",

    "approved_contract": {

        "path": relative(CONTRACT),

        "sha256": contract_digest
    },

    "immediately_authorized_classifier_models": [

        "A03",

        "A04"
    ],

    "conditionally_authorized_classifier_models": [

        "A05"
    ],

    "historical_distilbert_reproduction_gate": "PENDING",

    "encoder_fine_tuning_authorized": False,

    "outer_test_evaluation_authorized": False,

    "external_dataset_evaluation_authorized": False,

    "model_training_performed": False,

    "empirical_dataset_loaded": False,

    "empirical_embeddings_generated": False,

    "frozen_artifacts_modified": False,

    "validation_checks": CHECKS,

    "failed_validation_checks": 0,

    "verified_inputs": VERIFIED,

    "source_script": {

        "path": relative(Path(__file__)),

        "sha256": sha256(Path(__file__))
    },

    "artifacts": [

        {

            "path": relative(CONTRACT),

            "sha256": contract_digest
        }
    ]
}

save_json(

    MANIFEST,

    manifest_document
)


# ============================================================
# 9. FINAL APPROVAL SUMMARY
# ============================================================

print("\n" + "=" * 72)

print("09B | FINAL CONTEXTUAL PROTOCOL SUMMARY")

print("=" * 72)

print("Immediately authorized classifiers : 2")

print("Conditionally authorized models    : 1")

print("Frozen encoder families            : 2")

print("Development slots                  : 2573")

print("Parent classification targets      : 9")

print("Child classification targets       : 40")

print("Regularization candidates          : 5")

print("Weighting strategies               : 2")

print("Internal calibration folds         : 3")

print("Validation checks                  :", CHECKS)

print("Failed validation checks           : 0")

print("\nRESEARCH STATUS")

print("Contextual empirical protocol   : APPROVED")

print("MiniLM development training     : AUTHORIZED")

print("DistilBERT development training : CONDITIONAL")

print("Historical reproduction gate    : PENDING")

print("Encoder fine-tuning             : PROHIBITED")

print("Model training performed        : NO")

print("Empirical embeddings generated  : NO")

print("Outer test outcomes accessed    : NO")

print("Frozen artifacts modified       : NO")

print("\nAPPROVED CONTRACT CHECKSUM")

print(contract_digest)

print("\nMANIFEST CHECKSUM")

print(sha256(MANIFEST))

print("\nNEXT STAGE: DEVELOPMENT EMBEDDING EXTRACTION")

print("=" * 72)

print("09B | CONTEXTUAL EMPIRICAL PROTOCOL APPROVED")

print("=" * 72)
