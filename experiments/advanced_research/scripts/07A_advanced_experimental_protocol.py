from pathlib import Path
from datetime import datetime, timezone

import hashlib
import json


ROOT = Path.cwd()

ADV = ROOT / "experiments/advanced_research"

C = ADV / "configs"
V = ADV / "outputs/validated"

PROTOCOL = (
    C / "07A_advanced_experimental_protocol.json"
)

MANIFEST = (
    V / "07A_advanced_experimental_protocol_manifest.json"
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


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("07A | ADVANCED EXPERIMENTAL PROTOCOL")
print("=" * 72)

check(

    "Protocol not previously generated",

    not PROTOCOL.exists()

    and not MANIFEST.exists()
)


# ============================================================
# 1. INHERITED SCIENTIFIC PROVENANCE
# ============================================================

previous = register(

    V / "06_external_dataset_suitability_manifest.json"
)

check(

    "Stage 06 integrity",

    sha256(previous)

    == "45f29f561c165cd8abe71ed65f34db777d"
       "20856060c059d452af90045837ca03"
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

check(

    "Original dataset investigation completed",

    previous_document[
        "dataset_investigation_completed"
    ]
)

check(

    "No unjustified external dataset approval",

    not previous_document[
        "independent_external_validation_approved"
    ]
)

print("Inherited dataset suitability: VERIFIED")


# ============================================================
# 2. PRESERVE ORIGINAL SCIENTIFIC CLOSURES
# ============================================================

closures = [

    (
        "PHASE_10",

        ROOT / "experiments/independent_evaluation",

        "2968afebc1fc318c4548d101d42b08ccb"
        "3bdffc7a6bae5338d262a3a16699e12"
    ),

    (
        "PHASE_11",

        ROOT / "experiments/research_extension",

        "cd01faefa33210b17403b186b98553aee"
        "ab99c85fe67063df6e3dcdba38e2934"
    )
]

for name, directory, expected in closures:

    matches = [

        path

        for path in directory.rglob(
            "*manifest.json"
        )

        if sha256(path) == expected
    ]

    check(

        f"Original {name} closure recovered",

        len(matches) == 1
    )

    register(matches[0])

    print(f"{name} scientific closure: VERIFIED")


# ============================================================
# 3. RESEARCH QUESTIONS
# ============================================================

research_questions = [

    {
        "id": "RQ1",

        "question":
            "How much can stronger classifiers improve "
            "hierarchical requirements classification?",

        "primary_metric":
            "child_micro_f1",

        "secondary_metrics": [
            "child_macro_f1",
            "child_micro_precision",
            "child_micro_recall",
            "exact_set_accuracy",
            "empty_prediction_rate"
        ]
    },

    {
        "id": "RQ2",

        "question":
            "How do hierarchy-aware learning, imbalance "
            "handling and threshold optimization affect "
            "classification performance?",

        "metrics": [
            "child_micro_f1",
            "child_macro_f1",
            "rare_label_recall",
            "hierarchy_violation_rate",
            "automation_coverage_ceiling"
        ]
    },

    {
        "id": "RQ3",

        "question":
            "Do specification defects provide incremental "
            "error detection value beyond classifier "
            "confidence and uncertainty?",

        "primary_comparison":
            "matched_estimator_with_vs_without_defect_features",

        "metrics": [
            "average_precision",
            "auroc",
            "brier_score",
            "log_loss"
        ],

        "required_scopes": [
            "POOLED",
            "NONEMPTY",
            "EMPTY_ONLY_DIAGNOSTIC"
        ]
    },

    {
        "id": "RQ4",

        "question":
            "Can defect-informed selective policies reduce "
            "hierarchical risk at matched automation coverage?",

        "metrics": [
            "realized_hierarchical_risk",
            "matched_coverage_risk_difference",
            "specificity",
            "correct_child_recall",
            "common_range_aurc"
        ]
    },

    {
        "id": "RQ5",

        "question":
            "Do DSHC findings generalize to independently "
            "annotated software requirements?",

        "status":
            "CONDITIONAL_ON_EXTERNAL_DATA_APPROVAL"
    }
]


# ============================================================
# 4. PROPOSED CLASSIFIER REGISTER
# ============================================================

models = [

    {
        "id": "A01",
        "name": "TF-IDF Logistic Regression",
        "family": "TRADITIONAL_ML",
        "role": "HISTORICAL_REPRODUCTION_AND_TUNING"
    },

    {
        "id": "A02",
        "name": "TF-IDF Linear SVM",
        "family": "TRADITIONAL_ML",
        "role": "STRONG_TRADITIONAL_BASELINE"
    },

    {
        "id": "A03",
        "name": "Sentence-BERT Logistic Regression",
        "family": "FROZEN_EMBEDDINGS",
        "role": "SEMANTIC_REPRESENTATION_BASELINE"
    },

    {
        "id": "A04",
        "name": "Sentence-BERT Linear SVM",
        "family": "FROZEN_EMBEDDINGS",
        "role": "SEMANTIC_REPRESENTATION_BASELINE"
    },

    {
        "id": "A05",
        "name": "Frozen DistilBERT Logistic Regression",
        "family": "FROZEN_EMBEDDINGS",
        "role": "PHASE_11_REPRODUCTION"
    },

    {
        "id": "A06",
        "name": "Fine-tuned DistilBERT",
        "family": "TRANSFORMER",
        "role": "SUPERVISED_CONTEXTUAL_CLASSIFIER"
    },

    {
        "id": "A07",
        "name": "Fine-tuned BERT",
        "family": "TRANSFORMER",
        "role": "SUPERVISED_CONTEXTUAL_CLASSIFIER"
    },

    {
        "id": "A08",
        "name": "Fine-tuned RoBERTa",
        "family": "TRANSFORMER",
        "role": "SUPERVISED_CONTEXTUAL_CLASSIFIER"
    },

    {
        "id": "A09",
        "name": "Hierarchy-aware contextual classifier",
        "family": "HIERARCHICAL_LEARNING",
        "role": "HIERARCHICAL_EXTENSION"
    },

    {
        "id": "A10",
        "name": "Fixed-prompt LLM classifier",
        "family": "LLM",
        "role": "OPTIONAL_BASELINE"
    }
]


# ============================================================
# 5. DRAFT EXPERIMENTAL PROTOCOL
# ============================================================

protocol = {

    "research_name": "DSHC",

    "phase": 13,

    "protocol_status": "DRAFT_PENDING_APPROVAL",

    "analysis_role": "EXPLORATORY",

    "central_question":

        "Do specification-defect signals improve selective "
        "hierarchical requirements classification when "
        "the underlying classifier is sufficiently strong "
        "and properly calibrated?",

    "research_questions": research_questions,

    "dataset": {

        "name": "PROMISE++",

        "original_records": 3650,

        "primary_population": 1726,

        "parent_targets": 9,

        "child_targets": 40,

        "total_targets": 49,

        "original_outer_folds": 3,

        "historical_heldout_outcomes_previously_accessed":
            True,

        "new_independent_validation_available":
            False
    },

    "classifier_register": models,

    "validation_design": {

        "preserve_original_partitions": True,

        "preserve_project_groups": True,

        "preserve_duplicate_leakage_groups": True,

        "development_only_model_tuning": True,

        "development_only_threshold_tuning": True,

        "development_only_feature_learning": True,

        "nested_grouped_validation": True,

        "out_of_fold_downstream_features": True,

        "reserved_calibration_partition_policy":
            "PRESERVE_UNTIL_EXPLICIT_PROTOCOL_APPROVAL",

        "heldout_model_selection": False,

        "heldout_threshold_selection": False,

        "gold_operational_features": False,

        "prediction_lock_before_outcome_alignment": True
    },

    "model_selection": {

        "primary_selection_metric":
            "development_child_micro_f1",

        "secondary_selection_metric":
            "development_child_macro_f1",

        "selection_scope":
            "WITHIN_EACH_OUTER_DEVELOPMENT_PARTITION",

        "outer_test_performance_used_for_selection":
            False,

        "tie_breaking":
            "TO_BE_FIXED_IN_MODEL_SPECIFIC_PROTOCOL"
    },

    "traditional_models": {

        "proposed_regularization_grid": [
            0.01,
            0.1,
            1.0,
            10.0,
            100.0
        ],

        "weighting": [
            "UNWEIGHTED",
            "BALANCED"
        ],

        "tfidf_word_features": True,

        "tfidf_character_features": True,

        "svm_probability_calibration_required": True,

        "all_calibration_fits_group_isolated": True
    },

    "threshold_optimization": {

        "historical_threshold": 0.5,

        "proposed_global_grid": sorted(

            {
                0.01,
                0.02,
                0.03,
                0.04,
                0.05,
                0.075
            }

            | {

                round(i / 100, 2)

                for i in range(10, 100, 5)
            }

            | {

                0.975,

                0.99
            }
        ),

        "strategies": [

            "FIXED_0_5",

            "GLOBAL_DEVELOPMENT_TUNED",

            "PARENT_CHILD_LEVEL_TUNED",

            "REGULARIZED_PER_LABEL_TUNING"
        ],

        "per_label_minimum_support":
            "TO_BE_PRESPECIFIED",

        "rare_label_fallback":
            "LEVEL_OR_GLOBAL_THRESHOLD"
    },

    "transformer_training": {

        "preflight_required": True,

        "gpu_memory_feasibility_required": True,

        "checkpoint_revisions_must_be_recorded": True,

        "development_only_fine_tuning": True,

        "candidate_learning_rates": [

            1e-5,

            2e-5,

            5e-5
        ],

        "candidate_max_epochs": [

            3,

            5
        ],

        "candidate_max_sequence_lengths": [

            128,

            256
        ],

        "gradient_accumulation_permitted": True,

        "mixed_precision_permitted": True,

        "early_stopping_development_only": True,

        "stochastic_training_seeds": [

            42,

            123,

            2026
        ],

        "deterministic_models":
            "SINGLE_FIT_WITH_REPRODUCIBILITY_CHECK"
    },

    "hierarchy_aware_learning": {

        "compare_independent_prediction": True,

        "compare_parent_child_output_heads": True,

        "compare_hierarchy_constrained_decoding": True,

        "compare_hierarchy_consistency_penalty": True,

        "compare_class_imbalance_losses": True,

        "preserve_original_taxonomy": True
    },

    "error_estimation": {

        "defects": [

            "non_conformance",

            "non_singularity",

            "ambiguity_cue_present"
        ],

        "simple_baselines": [

            "RANDOM_ERROR_RANKING",

            "MEAN_BINARY_ENTROPY",

            "PREDICTED_LABEL_MARGIN",

            "MAXIMUM_CHILD_PROBABILITY",

            "EMPTY_PREDICTION_INDICATOR"
        ],

        "matched_feature_sets": [

            "CONFIDENCE_ONLY",

            "CONFIDENCE_AND_LINGUISTIC",

            "CONFIDENCE_LINGUISTIC_AND_DEFECTS"
        ],

        "development_oof_training_required": True,

        "report_error_prevalence": True,

        "report_nonempty_results": True,

        "ap_headroom_diagnostic_required": True,

        "report_negative_results": True
    },

    "selective_evaluation": {

        "candidate_actions": [

            "FINE",

            "PARENT",

            "REVIEW"
        ],

        "simple_baselines": [

            "RANDOM_DEFERRAL",

            "MAXIMUM_PROBABILITY",

            "MARGIN",

            "ENTROPY"
        ],

        "matched_action_availability_required": True,

        "matched_coverage_required": True,

        "coverage_targets": [

            0.4,

            0.5,

            0.6,

            0.7,

            0.8,

            0.9
        ],

        "infeasible_coverage_reporting": True,

        "original_hierarchical_loss_preserved": True,

        "cost_sensitivity_analysis": True,

        "new_practical_success_criteria":
            "PENDING_JUSTIFICATION_AND_APPROVAL"
    },

    "statistical_evaluation": {

        "paired_cluster_bootstrap_replicates":
            10000,

        "cluster_unit":
            "ORIGINAL_LEAKAGE_COMPONENT",

        "report_confidence_intervals": True,

        "report_absolute_effect_sizes": True,

        "report_undefined_replicates": True,

        "multiple_comparison_policy":
            "TO_BE_PRESPECIFIED",

        "firth_logistic_regression":
            "CONDITIONAL_NEW_ASSOCIATION_PROTOCOL",

        "confirmatory_claims_on_historical_test":
            False
    },

    "external_evaluation": {

        "full_external_validation":
            "PENDING_INDEPENDENT_DATA",

        "binary_external_experiment":
            "CONDITIONAL_SEPARATE_TASK",

        "multiclass_external_experiment":
            "CONDITIONAL_SEPARATE_TASK",

        "synthetic_robustness_experiment":
            "CONDITIONAL_SEPARATE_TASK",

        "automatic_label_mapping": False,

        "external_label_annotation_protocol_required":
            True
    },

    "historical_research": {

        "phase10_conclusions_preserved": True,

        "phase11_findings_preserved": True,

        "historical_hypotheses_rewritten": False,

        "new_primary_classifier_selected": False,

        "original_frozen_artifacts_modified": False
    },

    "authorization": {

        "protocol_approved": False,

        "model_training_authorized": False,

        "model_downloads_authorized": False,

        "heldout_inference_authorized": False,

        "heldout_outcome_access_authorized": False
    }
}


# ============================================================
# 6. PROTOCOL CONSISTENCY VALIDATION
# ============================================================

check(

    "Five revised research questions",

    len(research_questions) == 5
)

check(

    "Unique classifier identifiers",

    len({model["id"] for model in models})

    == len(models)
)

check(

    "Original target dimensions preserved",

    protocol["dataset"]["parent_targets"]

    + protocol["dataset"]["child_targets"]

    == 49
)

grid = protocol[
    "threshold_optimization"
]["proposed_global_grid"]

check(

    "Threshold grid extends below old lower bound",

    min(grid) < 0.1
)

check(

    "Fixed historical threshold retained",

    0.5 in grid
)

check(

    "Valid threshold range",

    all(0 < value < 1 for value in grid)
)

check(

    "No gold operational features",

    not protocol["validation_design"][
        "gold_operational_features"
    ]
)

check(

    "No historical confirmatory claims",

    not protocol["statistical_evaluation"][
        "confirmatory_claims_on_historical_test"
    ]
)

check(

    "No training before protocol approval",

    not protocol["authorization"][
        "model_training_authorized"
    ]
)

check(

    "Original conclusions preserved",

    protocol["historical_research"][
        "phase10_conclusions_preserved"
    ]

    and protocol["historical_research"][
        "phase11_findings_preserved"
    ]
)


# ============================================================
# 7. EXPORT DRAFT PROTOCOL
# ============================================================

C.mkdir(

    parents=True,

    exist_ok=True
)

PROTOCOL.write_text(

    json.dumps(

        protocol,

        indent=2
    ) + "\n"
)

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "script": "07A_advanced_experimental_protocol",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "protocol_status": "DRAFT_PENDING_APPROVAL",

    "research_questions": len(research_questions),

    "classifier_candidates": len(models),

    "threshold_candidates": len(grid),

    "proposed_training_seeds": [

        42,

        123,

        2026
    ],

    "model_training_authorized": False,

    "model_training_performed": False,

    "heldout_outcomes_loaded": False,

    "external_dataset_approved": False,

    "original_artifacts_modified": False,

    "validation_checks": len(CHECKS),

    "failed_validation_checks": 0,

    "source_artifacts": SOURCES,

    "exported_artifacts": [

        {

            "path": str(
                PROTOCOL.relative_to(ROOT)
            ),

            "sha256": sha256(PROTOCOL)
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
# 8. FINAL SUMMARY
# ============================================================

print("\nREVISED RESEARCH QUESTIONS")

for question in research_questions:

    print(

        question["id"],

        "|",

        question["question"]
    )

print("\nPROPOSED CLASSIFIER REGISTER")

for model in models:

    print(

        model["id"],

        "|",

        model["name"],

        "|",

        model["family"]
    )

print("\nPROPOSED THRESHOLD GRID")

print(grid)

print("\n" + "=" * 72)
print("07A | FINAL ADVANCED PROTOCOL SUMMARY")
print("=" * 72)

print("Research questions            :", len(research_questions))
print("Classifier candidates         :", len(models))
print("Threshold candidates          :", len(grid))
print("Stochastic training seeds     : 3")
print("Parent classification targets: 9")
print("Child classification targets  : 40")
print("Bootstrap replicates proposed : 10000")
print("Validation checks             :", len(CHECKS))
print("Failed validation checks      : 0")

print("\nRESEARCH STATUS")

print("Revised research questions    : DOCUMENTED")
print("Advanced experimental protocol: DRAFT")
print("Original scientific conclusions: PRESERVED")
print("Simple confidence baselines   : PLANNED")
print("Hierarchy-aware classification: PLANNED")
print("Independent external validation: PENDING")
print("Protocol approval             : PENDING")
print("Model training                : NOT AUTHORIZED")
print("Held-out outcomes loaded      : NO")
print("Frozen artifacts modified     : NO")

print("\nProtocol checksum:")

print(sha256(PROTOCOL))

print("\nManifest checksum:")

print(sha256(MANIFEST))

print("=" * 72)
print("07A | ADVANCED EXPERIMENTAL PROTOCOL COMPLETED")
print("=" * 72)
