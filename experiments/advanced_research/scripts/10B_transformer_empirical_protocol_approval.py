from pathlib import Path
from datetime import datetime, timezone

import argparse
import sys
import hashlib
import json

import pandas as pd


# ============================================================
# DSHC RESEARCH
# PHASE 13 | ADVANCED DSHC RESEARCH
# 10B | EMPIRICAL TRANSFORMER PROTOCOL APPROVAL
# ============================================================

ROOT = Path(__file__).resolve().parents[3]
ADV = ROOT / "experiments/advanced_research"

C = ADV / "configs"
V = ADV / "outputs/validated"
T = ADV / "outputs/tables"

CONTRACT = C / "10B_transformer_empirical_training_contract.json"

MANIFEST = (
    V / "10B_transformer_empirical_protocol_manifest.json"
)

CHECKS = []
VERIFIED = {}

MODELS = {
    "A06": "DISTILBERT",
    "A07": "BERT",
    "A08": "ROBERTA"
}


# ============================================================
# VALIDATION UTILITIES
# ============================================================

def require(name, condition):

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

    require(
        f"Artifact available: {path.name}",
        path.is_file()
    )

    actual = sha256(path)

    require(
        f"Artifact integrity: {path.name}",
        actual == expected
    )

    VERIFIED[relative(path)] = actual

    return path


def read_json(path):

    with Path(path).open(
        encoding="utf-8"
    ) as file:

        return json.load(file)


def save_json(path, document):

    with Path(path).open(
        "x",
        encoding="utf-8"
    ) as file:

        json.dump(
            document,
            file,
            indent=2,
            allow_nan=False
        )


def artifact(path):

    return {

        "path": relative(path),

        "sha256": sha256(path),

        "size_bytes": Path(path).stat().st_size
    }


def find_protocol(prefix, expected):

    matches = [

        path

        for path in C.glob(f"{prefix}*.json")

        if sha256(path) == expected
    ]

    require(
        f"Unique approved protocol: {prefix}",
        len(matches) == 1
    )

    return verify(
        matches[0],
        expected
    )


def verify_export(document, path):

    registered = [

        entry

        for entry in document["exported_artifacts"]

        if (
            ROOT / entry["path"]
        ).resolve() == Path(path).resolve()
    ]

    require(
        f"Unique registered export: {path.name}",
        len(registered) == 1
    )

    return verify(
        path,
        registered[0]["sha256"]
    )


# ============================================================
# COMMAND-LINE APPROVAL
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--approve",
    action="store_true"
)

args = parser.parse_args()

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("10B | EMPIRICAL TRANSFORMER PROTOCOL APPROVAL")
print("=" * 72)


# ============================================================
# INHERITED EXPERIMENTAL PROVENANCE
# ============================================================

protocol_path = find_protocol(

    "07C",

    "734a2d7e4b199c92492858e4878ad8813"
    "85e0f284d9eb526ce18769a77a13399"
)

approval_path = find_protocol(

    "07D",

    "d4c37d4e2288d3949e74c803d7a12b8f"
    "fef85a2ca5fd267b66303ace48c9e01a"
)

pilot_manifest_path = verify(

    V / "10A_synthetic_transformer_training_feasibility_manifest.json",

    "a7bf77f28335e3ee2ef7eaea2416a850"
    "e7b9f6316cd254547ab3dc7dbfe476b1"
)

contextual_manifest_path = verify(

    V / "09H_final_contextual_classifier_refitting_manifest.json",

    "ba115885af543cdacd4a6de144daeb7a6"
    "78b27a60fed939d6ec5533a12bb77ab"
)

contextual_lock_path = verify(

    V / "09H_final_contextual_classifier_training_lock.json",

    "e1146a98397c715a7e6c16a9e9ebda67"
    "edccb01da60801ccfca8e2daffbe6232"
)

comparison_manifest_path = verify(

    V / "09G_matched_contextual_classifier_comparison_manifest.json",

    "eeda76ffba2c5618787b2a63aa174f428"
    "f20666a15a72bf2efab3537d5221997"
)

partition_manifest_path = verify(

    V / "08A2_development_partition_integrity_manifest.json",

    "63b39bb77c2ef3fb9e92e2743e241612"
    "285af02bb594febb830a9260f1522e01"
)

loader_manifest_path = verify(

    V / "08A3_guarded_development_loader_manifest.json",

    "cc447de984267285cae94c27567c4b400"
    "9d8dd768f05a4642040e52918143e6f"
)

protocol = read_json(protocol_path)

pilot = read_json(pilot_manifest_path)

contextual = read_json(contextual_manifest_path)

settings = protocol["transformers"]

require(
    "Previous empirical transformer restriction",
    settings["training_authorized"] is False
)

require(
    "All three synthetic transformer pilots passed",
    pilot["successful_pilots"] == 3
    and pilot["infeasible_pilots"] == 0
)

require(
    "Synthetic-only training preserved",
    pilot["empirical_dataset_loaded"] is False
    and pilot["empirical_training_performed"] is False
    and pilot["empirical_training_authorized"] is False
)

require(
    "Synthetic weights not retained",
    pilot["synthetic_model_weights_saved"] is False
)

require(
    "Final contextual lock identity",

    contextual["training_lock_sha256"]
    == sha256(contextual_lock_path)
)

require(
    "Original contextual classifiers complete",
    contextual["final_classifier_refits"] == 9
    and contextual["failed_validation_checks"] == 0
)

print("\nInherited research provenance: PASS")
print("Original experimental protocols: VERIFIED")
print("Synthetic transformer feasibility: PASS")
print("Contextual classifier artifacts: PRESERVED")
print("Guarded development infrastructure: VERIFIED")


# ============================================================
# VERIFY SYNTHETIC FEASIBILITY RESULTS
# ============================================================

profile_path = verify_export(

    pilot,

    T / "10A_synthetic_transformer_training_profiles.csv"
)

attempt_path = verify_export(

    pilot,

    T / "10A_transformer_memory_attempts.csv"
)

profiles = pd.read_csv(profile_path)

attempts = pd.read_csv(attempt_path)

require(
    "Three successful feasibility profiles",
    len(profiles) == 3
    and set(profiles["model_id"]) == set(MODELS)
    and profiles["status"].eq("PASS").all()
)

require(
    "Registered synthetic optimizer updates",
    profiles["optimizer_steps"].eq(6).all()
)

require(
    "Successful encoder parameter updates",
    profiles["encoder_parameter_change"].gt(0).all()
)

require(
    "Successful classifier parameter updates",
    profiles["classifier_parameter_change"].gt(0).all()
)

require(
    "Approved effective batch size reproduced",
    profiles["effective_batch_size"].eq(8).all()
)

require(
    "Registered sequence length reproduced",
    profiles["sequence_length"].eq(128).all()
)

require(
    "Original taxonomy reproduced",
    profiles["classification_targets"].eq(49).all()
)

require(
    "Approved precision reproduced",
    profiles["mixed_precision"].eq("BF16").all()
)

require(
    "Initial memory settings successful",
    profiles["micro_batch_size"].eq(2).all()
    and profiles["gradient_accumulation"].eq(4).all()
)

require(
    "No memory fallback required",
    len(attempts) == 3
    and attempts["status"].eq("PASS").all()
)

print("Synthetic training and memory evidence: VERIFIED")


# ============================================================
# EMPIRICAL TRANSFORMER ARCHITECTURE
# ============================================================

architecture = {

    "encoder": "FULL_PRETRAINED_ENCODER_FINE_TUNING",

    "pooling": "FIRST_TOKEN",

    "classification_head": "LINEAR_768_TO_49",

    "additional_head_dropout": 0.0,

    "output_activation_during_training": "NONE",

    "inference_activation": "SIGMOID",

    "classification_targets": 49,

    "parent_targets": 9,

    "child_targets": 40,

    "loss": "MASKED_BINARY_CROSS_ENTROPY_WITH_LOGITS",

    "constant_targets_excluded_from_loss": True,

    "constant_target_inference_probability":
        "EXACT_CURRENT_TRAINING_PREVALENCE",

    "hierarchy_constraints":
        "DEFERRED_TO_SEPARATE_A09_PROTOCOL"
}


# ============================================================
# EMPIRICAL OPTIMIZATION POLICY
# ============================================================

training_policy = {

    "epochs": settings["epochs"],

    "optimizer": settings["optimizer"],

    "adamw_foreach": False,

    "learning_rates": settings["learning_rates"],

    "weight_decay": settings["weight_decay"],

    "warmup_fraction": settings["warmup_fraction"],

    "warmup_rounding": "CEILING",

    "learning_rate_schedule":
        settings["learning_rate_schedule"],

    "maximum_gradient_norm":
        settings["maximum_gradient_norm"],

    "early_stopping": False,

    "initial_maximum_sequence_length": 128,

    "sequence_padding": "MAX_LENGTH",

    "truncation": True,

    "truncation_statistics_required": True,

    "initial_micro_batch_size": 2,

    "initial_gradient_accumulation": 4,

    "effective_batch_size": 8,

    "partial_effective_batch":
        "RETAIN_ALL_RECORDS_AND_NORMALIZE_BY_ACTUAL_COUNT",

    "mixed_precision": "BF16",

    "gradient_checkpointing": True,

    "gradient_checkpointing_use_reentrant": False,

    "positive_class_weighting":
        settings["positive_class_weighting"],

    "positive_weight_clip":
        settings["positive_weight_clip"],

    "class_weight_population":
        "CURRENT_TRAINING_PARTITION_ONLY",

    "training_shuffle": True,

    "dataloader_workers": 0,

    "concurrent_training_processes": 1,

    "checkpoint_downloads": False,

    "save_intermediate_tuning_weights": False,

    "memory_fallback": {

        "micro_batch_size": 1,

        "gradient_accumulation": 8,

        "effective_batch_size": 8,

        "restart_complete_failed_fit": True,

        "reuse_partial_optimizer_state": False,

        "failure_action":
            "STOP_MODEL_PENDING_PROTOCOL_AMENDMENT"
    }
}


# ============================================================
# GROUP-ISOLATED PARTITION POLICY
# ============================================================

partition_policy = {

    "population": "primary",

    "outer_folds": [1, 2, 3],

    "crossfit_folds": [1, 2, 3],

    "tuning_folds": [1, 2, 3],

    "development_slots": 2573,

    "authorized_training_contexts": [

        {
            "stage": "nested_tuning",
            "role": "tuning_fit"
        },

        {
            "stage": "final_refit_tuning",
            "role": "refit_tuning_fit"
        },

        {
            "stage": "crossfit",
            "role": "crossfit_fit"
        },

        {
            "stage": "outer",
            "role": "train"
        }
    ],

    "authorized_validation_contexts": [

        {
            "stage": "nested_tuning",
            "role": "tuning_validation"
        },

        {
            "stage": "final_refit_tuning",
            "role": "refit_tuning_validation"
        }
    ],

    "crossfit_holdout_role": "PREDICTION_ONLY_BEFORE_LOCK",

    "crossfit_outcome_scoring":
        "AUTHORIZED_ONLY_AFTER_PREDICTION_LOCK",

    "requirement_isolation": True,

    "project_isolation": True,

    "leakage_component_isolation": True,

    "outer_test_embeddings_authorized": False,

    "outer_test_predictions_authorized": False,

    "outer_test_outcomes_authorized": False,

    "reserved_calibration_access_authorized": False,

    "gold_defect_features_authorized": False
}


# ============================================================
# MODEL SELECTION AND SEED POLICY
# ============================================================

selection_policy = {

    "hyperparameter_selection_seed":
        settings["hyperparameter_selection_seed"],

    "selected_configuration_repeat_seeds":
        settings["seeds"],

    "learning_rate_candidates":
        settings["learning_rates"],

    "weighting_candidates":
        settings["positive_class_weighting"],

    "configuration_candidates": 4,

    "selection_population": "DEVELOPMENT_ONLY",

    "primary_selection_metric":
        "MEAN_VALIDATION_CHILD_MICRO_F1",

    "secondary_selection_metric":
        "MEAN_VALIDATION_CHILD_MACRO_F1",

    "remaining_exact_tie_break_order": [

        "LOWER_LEARNING_RATE",

        "UNWEIGHTED"
    ],

    "threshold_policy":
        protocol["threshold_optimization"],

    "inherited_model_selection":
        protocol["model_selection"],

    "threshold_strategies": [

        "FIXED_0_5",

        "GLOBAL_TUNED",

        "LEVEL_SPECIFIC_TUNED",

        "REGULARIZED_PER_LABEL"
    ],

    "threshold_training_scope":
        "MATCHED_CURRENT_DEVELOPMENT_TUNING_CONTEXT",

    "thresholds_for_seed_repeats":
        "REUSE_SEED_42_SELECTED_THRESHOLD_VECTORS",

    "per_seed_metric_reporting": True,

    "mean_seed_performance_reporting": True,

    "seed_dispersion_reporting": True,

    "best_seed_selection_from_test": False,

    "best_seed_selection_from_oof": False,

    "ensemble_authorized": False,

    "primary_classifier_selection_authorized": False
}


# ============================================================
# COMPUTATIONAL WORKLOAD
# ============================================================

configurations = (

    len(settings["learning_rates"])

    * len(settings["positive_class_weighting"])
)

nested_pairs = 27

final_tuning_pairs = 9

tuning_fits = (

    nested_pairs + final_tuning_pairs

) * configurations

seed_count = len(
    settings["seeds"]
)

crossfit_refits = 9 * seed_count

final_refits = 3 * seed_count

total_fits = (
    tuning_fits
    + crossfit_refits
    + final_refits
)

require(
    "Registered hyperparameter configurations",
    configurations == 4
)

require(
    "Registered stochastic seeds",
    settings["seeds"] == [
        42,
        123,
        2026
    ]
)

require(
    "Hyperparameter selection seed",
    settings["hyperparameter_selection_seed"] == 42
)

require(
    "Expected model fitting workload",
    total_fits == 180
)

workload = {

    "model_families_planned": 3,

    "hyperparameter_configurations": configurations,

    "nested_tuning_partition_pairs": nested_pairs,

    "final_refit_tuning_partition_pairs":
        final_tuning_pairs,

    "tuning_fits_per_model": tuning_fits,

    "crossfit_refits_per_model": crossfit_refits,

    "final_refits_per_model": final_refits,

    "total_fits_per_model": total_fits,

    "total_planned_fits_all_models":
        3 * total_fits
}


# ============================================================
# STAGED TRAINING AUTHORIZATION
# ============================================================

authorization = {

    "analysis_role": "EXPLORATORY",

    "A06": (
        "DEVELOPMENT_TRAINING_AUTHORIZED"
        if args.approve
        else "PENDING_APPROVAL"
    ),

    "A07":
        "CONDITIONAL_ON_A06_RUNTIME_AND_IMPLEMENTATION_REVIEW",

    "A08":
        "CONDITIONAL_ON_A06_RUNTIME_AND_IMPLEMENTATION_REVIEW",

    "A09":
        "SEPARATE_HIERARCHICAL_PROTOCOL_REQUIRED",

    "A10":
        "DEFERRED",

    "outer_test_evaluation": "PROHIBITED",

    "independent_external_validation": "NOT_APPROVED",

    "reserved_calibration_access": "PROHIBITED",

    "downstream_error_model_training": "NOT_AUTHORIZED",

    "new_confirmatory_claims": "PROHIBITED",

    "original_scientific_conclusions": "PRESERVED",

    "frozen_artifact_modification": "PROHIBITED"
}


# ============================================================
# FINAL CONTRACT
# ============================================================

contract = {

    "research_name": "DSHC",

    "phase": 13,

    "script": "10B",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "protocol_status": (
        "APPROVED_LIMITED"
        if args.approve
        else "DRAFT_REVIEW"
    ),

    "analysis_role": "EXPLORATORY",

    "registered_models": MODELS,

    "registered_checkpoints": {

        family: protocol["checkpoints"][family]

        for family in MODELS.values()
    },

    "architecture": architecture,

    "training_policy": training_policy,

    "partition_policy": partition_policy,

    "selection_policy": selection_policy,

    "workload": workload,

    "resource_constraints":
        protocol["resource_constraints"],

    "runtime_review_required": True,

    "synthetic_feasibility_manifest_sha256":
        sha256(pilot_manifest_path),

    "authorization": authorization,

    "empirical_training_performed": False,

    "dataset_accessed": False,

    "heldout_outcomes_loaded": False,

    "frozen_artifacts_modified": False,

    "verified_inputs": VERIFIED
}


# ============================================================
# REVIEW SUMMARY
# ============================================================

print("\nEMPIRICAL ARCHITECTURE")
print("Encoder: Fully trainable pretrained transformer")
print("Pooling: First token")
print("Classification head: 768 -> 49 logits")
print("Loss: Masked binary cross-entropy")
print("Constant targets: Excluded from training loss")
print("Hierarchy constraints: Separate A09 experiment")

print("\nTRAINING POLICY")
print("Epochs: 3")
print("Learning rates: 1e-5, 2e-5")
print("Weighting strategies: 2")
print("Sequence length: 128")
print("Initial micro-batch: 2")
print("Gradient accumulation: 4")
print("Effective batch size: 8")
print("Precision: BF16")
print("Gradient checkpointing: ENABLED")
print("Selection seed: 42")
print("Repeat seeds: 42, 123, 2026")

print("\nPLANNED WORKLOAD")

for name, value in workload.items():

    print(
        f"{name.replace('_', ' ').capitalize():38s}: {value}"
    )

print("\nMODEL AUTHORIZATION REGISTER")

for model_id in [
    "A06",
    "A07",
    "A08",
    "A09",
    "A10"
]:

    print(
        f"{model_id} | {authorization[model_id]}"
    )

print("\nRESEARCH RESTRICTIONS")
print("Outer test outcome access: PROHIBITED")
print("Reserved calibration access: PROHIBITED")
print("External validation: NOT APPROVED")
print("Primary classifier selection: NOT AUTHORIZED")
print("Confirmatory claims: PROHIBITED")
print("Frozen artifact modification: PROHIBITED")


# ============================================================
# REVIEW-ONLY MODE
# ============================================================

if not args.approve:

    print("\nREVIEW COMPLETED")
    print("Protocol approval: PENDING")
    print("Model training performed: NO")
    print("Empirical dataset accessed: NO")
    print("No files generated.")
    print("\nRun with --approve after reviewing the scope.")

    sys.exit(0)


# ============================================================
# EXPLICIT APPROVAL
# ============================================================

for path in [
    CONTRACT,
    MANIFEST
]:

    require(
        f"Output does not already exist: {path.name}",
        not path.exists()
    )

for name, digest in VERIFIED.items():

    require(
        f"Inherited artifact preserved: {Path(name).name}",
        sha256(ROOT / name) == digest
    )

save_json(
    CONTRACT,
    contract
)

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "script": "10B",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "protocol_status": "APPROVED_LIMITED",

    "analysis_role": "EXPLORATORY",

    "synthetic_transformer_pilots_passed": 3,

    "immediately_authorized_models": [
        "A06"
    ],

    "conditionally_authorized_models": [
        "A07",
        "A08"
    ],

    "hyperparameter_configurations": configurations,

    "training_seeds": seed_count,

    "planned_A06_training_fits": total_fits,

    "total_planned_transformer_fits":
        3 * total_fits,

    "approved_contract_sha256": sha256(CONTRACT),

    "empirical_training_performed": False,

    "dataset_accessed": False,

    "heldout_outcomes_loaded": False,

    "outer_test_evaluation_authorized": False,

    "reserved_calibration_access_authorized": False,

    "primary_classifier_selected": False,

    "frozen_artifacts_modified": False,

    "validation_checks": len(CHECKS),

    "failed_validation_checks": 0,

    "verified_inputs": VERIFIED,

    "exported_artifacts": [
        artifact(CONTRACT)
    ]
}

save_json(
    MANIFEST,
    manifest
)


# ============================================================
# FINAL APPROVAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("10B | FINAL EMPIRICAL TRANSFORMER PROTOCOL SUMMARY")
print("=" * 72)

print("Successful synthetic pilots     : 3")
print("Immediately authorized models   : 1")
print("Conditionally authorized models : 2")
print("Hyperparameter configurations   : 4")
print("Stochastic training seeds        : 3")
print(f"Planned A06 model fits            : {total_fits}")
print(f"Total planned transformer fits   : {3 * total_fits}")
print(f"Validation checks                 : {len(CHECKS)}")
print("Failed validation checks         : 0")

print("\nRESEARCH STATUS")
print("Empirical transformer protocol  : APPROVED")
print("Approval scope                   : LIMITED")
print("A06 development training         : AUTHORIZED")
print("A07 development training         : CONDITIONAL")
print("A08 development training         : CONDITIONAL")
print("Model training performed         : NO")
print("Empirical dataset accessed       : NO")
print("Outer test evaluation             : NOT AUTHORIZED")
print("Confirmatory claims               : PROHIBITED")
print("Frozen artifacts modified         : NO")

print("\nAPPROVED CONTRACT CHECKSUM")
print(sha256(CONTRACT))

print("\nMANIFEST CHECKSUM")
print(sha256(MANIFEST))

print("=" * 72)
print("10B | EMPIRICAL TRANSFORMER PROTOCOL APPROVED")
print("=" * 72)
