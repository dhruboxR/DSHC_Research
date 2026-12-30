from pathlib import Path
from datetime import datetime, timezone

import hashlib
import json


ROOT = Path.cwd()

ADV = ROOT / "experiments/advanced_research"

C = ADV / "configs"
V = ADV / "outputs/validated"

OUTPUT = C / "07C_model_specific_protocol.json"

MANIFEST = (
    V / "07C_model_specific_protocol_manifest.json"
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

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(

            lambda: file.read(1024 * 1024),

            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def register(path):

    check(

        f"Artifact exists: {path.name}",

        path.is_file()
    )

    SOURCES[str(path)] = sha256(path)

    return path


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("07C | MODEL-SPECIFIC EXPERIMENTAL PROTOCOL")
print("=" * 72)

check(

    "Protocol not previously generated",

    not OUTPUT.exists()

    and not MANIFEST.exists()
)


# ============================================================
# 1. INHERITED PROTOCOL VERIFICATION
# ============================================================

draft_path = register(

    C / "07A_advanced_experimental_protocol.json"
)

check(

    "Original protocol integrity",

    sha256(draft_path)

    == "8d73f9c77b022c38f238e242220f8cf"
       "7e68519caea473121995b9e821f9a0c19"
)

draft = json.loads(
    draft_path.read_text()
)

preflight_path = register(

    V / "07B_computational_preflight_manifest.json"
)

check(

    "Computational preflight integrity",

    sha256(preflight_path)

    == "c1de45e1fb74d49abbc0a93950adda26"
       "c58301b415cd23c24a45def32dd6989f"
)

preflight = json.loads(
    preflight_path.read_text()
)

check(

    "Training remains unauthorized",

    not draft["authorization"][
        "model_training_authorized"
    ]
)

check(

    "No previous preflight model training",

    not preflight["model_training_performed"]
)

check(

    "CUDA available",

    preflight["gpu_profile"]["cuda_available"]
)

check(

    "BF16 hardware support",

    preflight["gpu_profile"]["bf16_supported"]
)

print("Advanced protocol provenance: PASS")
print("Computational preflight provenance: PASS")


# ============================================================
# 2. PIN ORIGINAL PRETRAINED CHECKPOINTS
# ============================================================

requested = {

    "MINILM": (

        "sentence-transformers/all-MiniLM-L6-v2",

        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    ),

    "DISTILBERT": (

        "distilbert/distilbert-base-uncased",

        "12040accade4e8a0f71eabdb258fecc2e7e948be"
    ),

    "BERT": (

        "google-bert/bert-base-uncased",

        "86b5e0934494bd15c9632b12f734a8a67f723594"
    ),

    "ROBERTA": (

        "FacebookAI/roberta-base",

        "e2da8e2f811d1448a5b465c236feacd80ffbac7b"
    )
}

checkpoints = {}

print("\nREGISTERED PRETRAINED CHECKPOINTS")

for model_name, specification in requested.items():

    repository, revision = specification

    matches = [

        model

        for model in preflight["cached_models"]

        if model["repository"] == repository

        and model["revision"] == revision
    ]

    check(

        f"Unique cached checkpoint: {model_name}",

        len(matches) == 1
    )

    model = matches[0]

    snapshot = Path(
        model["snapshot_path"]
    )

    check(

        f"Checkpoint configuration: {model_name}",

        (snapshot / "config.json").is_file()
    )

    check(

        f"Checkpoint weights: {model_name}",

        (snapshot / "model.safetensors").is_file()
    )

    files = sorted(

        path

        for path in snapshot.rglob("*")

        if path.is_file()
    )

    inventory = []

    for path in files:

        register(path)

        inventory.append({

            "path": str(
                path.relative_to(snapshot)
            ),

            "sha256": SOURCES[str(path)],

            "size_bytes": path.stat().st_size
        })

    checkpoints[model_name] = {

        "repository": repository,

        "revision": revision,

        "local_snapshot": str(snapshot),

        "local_files_only": True,

        "file_inventory": inventory,

        "runtime_load_verified": False
    }

    print(

        model_name,

        "| Files:", len(inventory),

        "| Revision:", revision,

        "| PASS"
    )


# ============================================================
# 3. TRADITIONAL MODEL PROTOCOL
# ============================================================

traditional = {

    "models": [

        "A01_TFIDF_LOGISTIC_REGRESSION",

        "A02_TFIDF_LINEAR_SVM"
    ],

    "historical_reproduction":

        "ORIGINAL_B02_CONFIGURATION_RETAINED_SEPARATELY",

    "regularization_C": [

        0.01,

        0.1,

        1.0,

        10.0,

        100.0
    ],

    "class_weight": [

        None,

        "balanced"
    ],

    "representations": [

        "WORD_ONLY",

        "WORD_AND_CHARACTER"
    ],

    "word_tfidf": {

        "analyzer": "word",

        "ngram_range": [1, 2],

        "min_df": 2,

        "max_features": 20000,

        "sublinear_tf": True,

        "norm": "l2",

        "lowercase": True
    },

    "character_tfidf": {

        "analyzer": "char_wb",

        "ngram_range": [3, 5],

        "min_df": 2,

        "max_features": 20000,

        "sublinear_tf": True,

        "norm": "l2",

        "lowercase": True
    },

    "combined_representation":
        "SPARSE_CONCATENATION_WITH_FINAL_L2_NORMALIZATION",

    "target_training":
        "INDEPENDENT_BINARY_MODELS_FOR_49_TARGETS",

    "logistic_regression": {

        "solver": "liblinear",

        "max_iter": 2000
    },

    "linear_svm": {

        "max_iter": 10000,

        "probability_calibration": {

            "method": "sigmoid",

            "calibration_source":
                "GROUP_ISOLATED_INTERNAL_OOF_MARGINS",

            "internal_group_folds": 3,

            "calibration_scope":
                "CURRENT_TRAINING_PARTITION_ONLY",

            "invalid_calibration_fallback":
                "LAPLACE_SMOOTHED_TRAINING_PREVALENCE",

            "fallback_must_be_reported": True
        }
    },

    "constant_target_policy":
        "PRESERVE_ORIGINAL_ZERO_OR_ONE_TARGET_HANDLING",

    "fit_concurrency": 1
}


# ============================================================
# 4. SENTENCE EMBEDDING PROTOCOL
# ============================================================

embeddings = {

    "models": [

        "A03_MINILM_LOGISTIC_REGRESSION",

        "A04_MINILM_LINEAR_SVM",

        "A05_FROZEN_DISTILBERT_LOGISTIC_REGRESSION"
    ],

    "MINILM": {

        "checkpoint": "MINILM",

        "expected_embedding_dimensions": 384,

        "pooling":
            "ORIGINAL_SENTENCE_TRANSFORMER_PIPELINE",

        "normalize_embeddings": True,

        "initial_batch_size": 8,

        "maximum_sequence_length": 256
    },

    "DISTILBERT": {

        "checkpoint": "DISTILBERT",

        "expected_embedding_dimensions": 768,

        "pooling":
            "EXACT_PHASE_11_REGISTERED_POOLING",

        "normalize_embeddings": True,

        "historical_reproduction_required": True
    },

    "encoder_trainable": False,

    "regularization_C": [

        0.01,

        0.1,

        1.0,

        10.0,

        100.0
    ],

    "class_weight": [

        None,

        "balanced"
    ],

    "svm_calibration":
        traditional["linear_svm"][
            "probability_calibration"
        ],

    "heldout_extraction_before_training_lock": False
}


# ============================================================
# 5. TRANSFORMER TRAINING PROTOCOL
# ============================================================

transformers = {

    "models": [

        "A06_FINE_TUNED_DISTILBERT",

        "A07_FINE_TUNED_BERT",

        "A08_FINE_TUNED_ROBERTA"
    ],

    "execution_order": [

        "DISTILBERT",

        "BERT",

        "ROBERTA"
    ],

    "targets": {

        "parent": 9,

        "child": 40,

        "total": 49
    },

    "architecture":
        "SHARED_ENCODER_AND_49_BINARY_OUTPUT_LOGITS",

    "loss":

        "MASKED_BINARY_CROSS_ENTROPY_WITH_LOGITS",

    "constant_targets_excluded_from_loss": True,

    "positive_class_weighting": [

        "UNWEIGHTED",

        "CLIPPED_NEGATIVE_TO_POSITIVE_RATIO"
    ],

    "positive_weight_clip": [1.0, 10.0],

    "optimizer": "AdamW",

    "learning_rates": [

        1e-5,

        2e-5
    ],

    "weight_decay": 0.01,

    "warmup_fraction": 0.1,

    "learning_rate_schedule": "LINEAR_DECAY",

    "maximum_gradient_norm": 1.0,

    "epochs": 3,

    "early_stopping": False,

    "initial_maximum_sequence_length": 128,

    "initial_micro_batch_size": 2,

    "initial_gradient_accumulation": 4,

    "effective_batch_size": 8,

    "mixed_precision": "BF16",

    "gradient_checkpointing": True,

    "dataloader_workers": 0,

    "concurrent_training_processes": 1,

    "seeds": [

        42,

        123,

        2026
    ],

    "hyperparameter_selection_seed": 42,

    "repeat_selected_configuration_for_all_seeds": True,

    "select_best_seed_from_test": False,

    "synthetic_training_memory_pilot_required": True,

    "memory_fallback": {

        "micro_batch_size": 1,

        "gradient_accumulation": 8,

        "effective_batch_size": 8
    },

    "if_memory_fallback_fails":
        "MARK_MODEL_INFEASIBLE_PENDING_PROTOCOL_AMENDMENT",

    "training_authorized": False
}


# ============================================================
# 6. THRESHOLD OPTIMIZATION
# ============================================================

grid = draft[
    "threshold_optimization"
]["proposed_global_grid"]

thresholds = {

    "strategies": [

        "FIXED_0_5",

        "GLOBAL_TUNED",

        "LEVEL_SPECIFIC_TUNED",

        "REGULARIZED_PER_LABEL"
    ],

    "grid": grid,

    "global_objective": "CHILD_MICRO_F1",

    "parent_level_objective": "PARENT_MICRO_F1",

    "child_level_objective": "CHILD_MICRO_F1",

    "per_label_objective": "BINARY_LABEL_F1",

    "per_label_minimum_positive_support": 10,

    "per_label_minimum_negative_support": 10,

    "per_label_support_scope":
        "CURRENT_DEVELOPMENT_THRESHOLD_SELECTION_DATA",

    "per_label_shrinkage": 0.5,

    "per_label_formula":

        "0.5 * label_optimal_threshold "
        "+ 0.5 * level_optimal_threshold",

    "insufficient_support_fallback":
        "CORRESPONDING_LEVEL_THRESHOLD",

    "tie_tolerance": 1e-12,

    "threshold_tie_break": [

        "CLOSEST_TO_0_5",

        "HIGHER_THRESHOLD"
    ],

    "absent_training_targets":
        "PRESERVE_ORIGINAL_NONTRAINABLE_TARGET_POLICY",

    "heldout_threshold_selection": False
}


# ============================================================
# 7. LEAKAGE-CONTROLLED MODEL SELECTION
# ============================================================

selection = {

    "outer_folds": [1, 2, 3],

    "crossfit_folds": [1, 2, 3],

    "nested_tuning_folds": [1, 2, 3],

    "primary_metric":
        "MEAN_NESTED_VALIDATION_CHILD_MICRO_F1",

    "secondary_metric":
        "MEAN_NESTED_VALIDATION_CHILD_MACRO_F1",

    "base_configuration_threshold_strategy":
        "GLOBAL_TUNED",

    "model_selection_scope":
        "EACH_OUTER_DEVELOPMENT_PARTITION_INDEPENDENTLY",

    "traditional_configuration_tie_break": [

        "LOWER_C",

        "UNWEIGHTED",

        "SIMPLER_REPRESENTATION"
    ],

    "transformer_configuration_tie_break": [

        "LOWER_LEARNING_RATE",

        "UNWEIGHTED"
    ],

    "crossfit_predictions": {

        "configuration_selection":
            "NESTED_TUNING_WITHIN_CROSSFIT_TRAIN",

        "excluded_partition":
            "OWN_CROSSFIT_HOLDOUT",

        "downstream_features":
            "OUT_OF_FOLD_ONLY"
    },

    "final_refit": {

        "configuration_selection":
            "FINAL_REFIT_TUNING_FOLDS",

        "training_partition":
            "ORIGINAL_OUTER_DEVELOPMENT"
    },

    "stochastic_repetitions": {

        "seed_specific_development_thresholds": True,

        "report_every_seed": True,

        "report_mean_and_standard_deviation": True,

        "heldout_best_seed_selection": False
    },

    "original_group_boundaries_preserved": True,

    "reserved_calibration_population_accessed": False,

    "outer_test_used_for_tuning": False,

    "external_data_used_for_tuning": False
}


# ============================================================
# 8. PROJECT EXECUTION BUDGET
# ============================================================

resources = {

    "initial_cpu_thread_limit": 2,

    "concurrent_model_fits": 1,

    "concurrent_gpu_jobs": 1,

    "dataloader_workers": 0,

    "checkpoint_downloads": False,

    "training_models_sequentially": True,

    "save_only_required_model_artifacts": True,

    "gpu_memory_logging_required": True,

    "runtime_logging_required": True,

    "system_ram_monitoring_required": True
}

deferred = {

    "A09_HIERARCHY_AWARE_CLASSIFIER":

        "REQUIRES_SEPARATE_ARCHITECTURE_AND_LOSS_PROTOCOL",

    "A10_LLM_CLASSIFIER":

        "REQUIRES_SEPARATE_MODEL_AND_PROMPT_PROTOCOL",

    "CALIBRATION_AND_SELECTIVE_ESTIMATION":

        "REQUIRES_DOWNSTREAM_PROTOCOL",

    "EXTERNAL_VALIDATION":

        "REQUIRES_APPROVED_INDEPENDENT_DATA"
}


# ============================================================
# 9. REGISTER MODEL-SPECIFIC PROTOCOL
# ============================================================

document = {

    "research_name": "DSHC",

    "phase": 13,

    "protocol_status": "DRAFT_PENDING_APPROVAL",

    "analysis_role": "EXPLORATORY",

    "checkpoints": checkpoints,

    "traditional_models": traditional,

    "embedding_models": embeddings,

    "transformers": transformers,

    "threshold_optimization": thresholds,

    "model_selection": selection,

    "resource_constraints": resources,

    "deferred_model_protocols": deferred,

    "design_amendments": [

        "Reduce transformer learning-rate grid to two values.",

        "Use fixed three-epoch training initially.",

        "Use 128-token transformer inputs initially.",

        "Use sequential fits due to limited available RAM.",

        "Require synthetic training memory validation.",

        "Freeze traditional and transformer protocols separately "
        "from downstream selective and hierarchy-aware protocols."
    ],

    "authorization": {

        "protocol_approved": False,

        "synthetic_training_pilot_authorized": False,

        "empirical_training_authorized": False,

        "model_downloads_authorized": False,

        "heldout_inference_authorized": False,

        "heldout_outcome_access_authorized": False
    }
}


# ============================================================
# 10. CONSISTENCY CHECKS
# ============================================================

check(

    "Four checkpoint families registered",

    len(checkpoints) == 4
)

check(

    "Historical classification dimensions preserved",

    transformers["targets"]["parent"]

    + transformers["targets"]["child"]

    == 49
)

check(

    "Effective initial batch size",

    transformers["initial_micro_batch_size"]

    * transformers["initial_gradient_accumulation"]

    == transformers["effective_batch_size"]
)

check(

    "Effective fallback batch size preserved",

    transformers["memory_fallback"][
        "micro_batch_size"
    ]

    * transformers["memory_fallback"][
        "gradient_accumulation"
    ]

    == transformers["effective_batch_size"]
)

check(

    "Three training seeds preserved",

    transformers["seeds"] == [42, 123, 2026]
)

check(

    "Extended threshold grid preserved",

    min(grid) == 0.01

    and 0.5 in grid
)

check(

    "All model files registered",

    all(

        len(item["file_inventory"]) > 0

        for item in checkpoints.values()
    )
)

check(

    "Historical test excluded from model tuning",

    not selection["outer_test_used_for_tuning"]
)

check(

    "Experimental training remains unauthorized",

    not document["authorization"][
        "empirical_training_authorized"
    ]
)


# ============================================================
# 11. EXPORT PROTOCOL
# ============================================================

OUTPUT.write_text(

    json.dumps(

        document,

        indent=2
    ) + "\n"
)

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "script": "07C_model_specific_protocol",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "protocol_status": "DRAFT_PENDING_APPROVAL",

    "checkpoint_families": len(checkpoints),

    "traditional_model_families": 2,

    "embedding_model_families": 3,

    "transformer_model_families": 3,

    "threshold_candidates": len(grid),

    "stochastic_training_seeds": 3,

    "model_training_performed": False,

    "model_downloads_performed": False,

    "model_weights_loaded": False,

    "heldout_outcomes_loaded": False,

    "frozen_artifacts_modified": False,

    "validation_checks": len(CHECKS),

    "failed_validation_checks": 0,

    "source_artifacts": SOURCES,

    "exported_artifacts": [

        {

            "path": str(
                OUTPUT.relative_to(ROOT)
            ),

            "sha256": sha256(OUTPUT)
        }
    ]
}

MANIFEST.write_text(

    json.dumps(

        manifest,

        indent=2
    ) + "\n"
)


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("07C | FINAL MODEL-SPECIFIC PROTOCOL SUMMARY")
print("=" * 72)

print("Checkpoint families registered : 4")

print("Traditional model families     : 2")

print("Frozen embedding classifiers   : 3")

print("Fine-tuned transformer families: 3")

print("Traditional C candidates       : 5")

print("Transformer learning rates     : 2")

print("Transformer training epochs    : 3")

print("Initial sequence length        : 128")

print("Effective training batch size  : 8")

print("Threshold candidates           :", len(grid))

print("Threshold strategies           : 4")

print("Stochastic training seeds      : 3")

print("Validation checks              :", len(CHECKS))

print("Failed validation checks       : 0")

print("\nRESEARCH STATUS")

print("Pretrained checkpoints         : CHECKSUM REGISTERED")
print("Traditional model protocol     : DRAFTED")
print("Sentence embedding protocol    : DRAFTED")
print("Transformer protocol           : DRAFTED")
print("Threshold optimization         : DRAFTED")
print("Hierarchy-aware protocol       : PENDING")
print("Synthetic memory pilot         : PENDING")
print("Protocol approval              : PENDING")
print("Model downloads                : NO")
print("Model training                 : NO")
print("Held-out outcomes loaded       : NO")
print("Frozen artifacts modified      : NO")

print("\nProtocol checksum:")

print(sha256(OUTPUT))

print("\nManifest checksum:")

print(sha256(MANIFEST))

print("=" * 72)
print("07C | MODEL-SPECIFIC PROTOCOL COMPLETED")
print("=" * 72)
