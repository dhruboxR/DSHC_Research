from pathlib import Path
from datetime import datetime, timezone

import argparse
import hashlib
import json


ROOT = Path.cwd()

ADV = ROOT / "experiments/advanced_research"

C = ADV / "configs"
V = ADV / "outputs/validated"

OUTPUT = C / "07D_approved_experimental_protocol.json"

MANIFEST = V / "07D_protocol_approval_manifest.json"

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


def verify_file(path, expected):

    path = Path(path).expanduser()

    if not path.is_absolute():

        path = ROOT / path

    register(path)

    check(

        f"Artifact checksum verified: {path.name}",

        SOURCES[str(path)] == expected
    )

    return path


parser = argparse.ArgumentParser()

parser.add_argument(

    "--approve",

    action="store_true",

    help="Approve the limited Phase 13 experimental scope."
)

args = parser.parse_args()


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 13 | ADVANCED DSHC RESEARCH")
print("07D | FINAL PROTOCOL REVIEW AND APPROVAL")
print("=" * 72)

check(

    "Protocol not previously approved",

    not OUTPUT.exists()

    and not MANIFEST.exists()
)


# ============================================================
# 1. VERIFY INHERITED PROTOCOLS
# ============================================================

expected_manifests = [

    (

        "07A_advanced_experimental_protocol_manifest.json",

        "73f94cecee26d024825c2f4f860da3c34"
        "d732c124ed2ec29900a7855f9f466be"
    ),

    (

        "07B_computational_preflight_manifest.json",

        "c1de45e1fb74d49abbc0a93950adda26"
        "c58301b415cd23c24a45def32dd6989f"
    ),

    (

        "07C_model_specific_protocol_manifest.json",

        "33f20a96143a9b1a54d1f6515a562fd26"
        "c75f7d5085bb25e235ca40066550cac"
    )
]

documents = {}

for filename, expected in expected_manifests:

    path = verify_file(

        V / filename,

        expected
    )

    document = json.loads(
        path.read_text()
    )

    documents[filename] = document

    for source, digest in document.get(
        "source_artifacts", {}
    ).items():

        verify_file(source, digest)

    for artifact in document.get(
        "exported_artifacts", []
    ):

        verify_file(

            artifact["path"],

            artifact["sha256"]
        )

    print(filename, "| PASS")


draft_path = verify_file(

    C / "07A_advanced_experimental_protocol.json",

    "8d73f9c77b022c38f238e242220f8cf"
    "7e68519caea473121995b9e821f9a0c19"
)

model_path = verify_file(

    C / "07C_model_specific_protocol.json",

    "734a2d7e4b199c92492858e4878ad8813"
    "85e0f284d9eb526ce18769a77a13399"
)

draft = json.loads(
    draft_path.read_text()
)

models = json.loads(
    model_path.read_text()
)

print("\nInherited research protocols: VERIFIED")


# ============================================================
# 2. REVIEW SCIENTIFIC SAFEGUARDS
# ============================================================

check(

    "Original Phase 10 conclusions preserved",

    draft["historical_research"][
        "phase10_conclusions_preserved"
    ]
)

check(

    "Original Phase 11 findings preserved",

    draft["historical_research"][
        "phase11_findings_preserved"
    ]
)

check(

    "Original hypotheses not rewritten",

    not draft["historical_research"][
        "historical_hypotheses_rewritten"
    ]
)

check(

    "Historical outcomes previously examined",

    draft["dataset"][
        "historical_heldout_outcomes_previously_accessed"
    ]
)

check(

    "Exploratory analysis designation preserved",

    draft["analysis_role"] == "EXPLORATORY"

    and models["analysis_role"] == "EXPLORATORY"
)

check(

    "No gold operational inputs",

    not draft["validation_design"][
        "gold_operational_features"
    ]
)

check(

    "Original leakage groups preserved",

    draft["validation_design"][
        "preserve_duplicate_leakage_groups"
    ]
)

check(

    "Development-only model selection",

    not models["model_selection"][
        "outer_test_used_for_tuning"
    ]
)

check(

    "No historical confirmatory claims",

    not draft["statistical_evaluation"][
        "confirmatory_claims_on_historical_test"
    ]
)

check(

    "Independent external data remains unavailable",

    not draft["dataset"][
        "new_independent_validation_available"
    ]
)

check(

    "Original draft remains unapproved",

    not models["authorization"][
        "protocol_approved"
    ]
)

print("Scientific safeguards: PASS")


# ============================================================
# 3. REGISTER INITIAL MODEL AUTHORIZATIONS
# ============================================================

authorization = {

    "A01": {

        "model": "TF-IDF Logistic Regression",

        "development_training": True,

        "heldout_inference": False
    },

    "A02": {

        "model": "TF-IDF Linear SVM",

        "development_training": True,

        "heldout_inference": False
    },

    "A03": {

        "model": "MiniLM Logistic Regression",

        "synthetic_inference": True,

        "development_training": False
    },

    "A04": {

        "model": "MiniLM Linear SVM",

        "synthetic_inference": True,

        "development_training": False
    },

    "A05": {

        "model": "Frozen DistilBERT Logistic Regression",

        "synthetic_inference": True,

        "development_training": False
    },

    "A06": {

        "model": "Fine-tuned DistilBERT",

        "synthetic_training_pilot": True,

        "development_training": False
    },

    "A07": {

        "model": "Fine-tuned BERT",

        "synthetic_training_pilot": True,

        "development_training": False
    },

    "A08": {

        "model": "Fine-tuned RoBERTa",

        "synthetic_training_pilot": True,

        "development_training": False
    },

    "A09": {

        "model": "Hierarchy-aware classifier",

        "status": "SEPARATE_PROTOCOL_REQUIRED",

        "development_training": False
    },

    "A10": {

        "model": "Fixed-prompt LLM classifier",

        "status": "DEFERRED",

        "development_training": False
    }
}

authorized_training = [

    model_id

    for model_id, item in authorization.items()

    if item.get("development_training", False)
]

check(

    "Only traditional classifier training authorized",

    set(authorized_training)

    == {"A01", "A02"}
)


# ============================================================
# 4. LOCK IMPLEMENTATION CONVENTIONS
# ============================================================

conventions = {

    "classification": {

        "target_order": "ORIGINAL_FROZEN_TAXONOMY",

        "parent_targets": 9,

        "child_targets": 40,

        "probability_threshold_rule":
            "PROBABILITY_GREATER_THAN_OR_EQUAL_TO_THRESHOLD",

        "constant_targets":
            "EXACT_ORIGINAL_REGISTERED_HANDLING",

        "unsupported_trainability":
            "PRESERVE_ORIGINAL_MASKING",

        "hierarchy_postprocessing":
            "SEPARATE_REGISTERED_ABLATION"
    },

    "traditional_fit": {

        "seed": 42,

        "cpu_threads": 2,

        "parallel_fits": 1,

        "logistic_penalty": "l2",

        "linear_svm_penalty": "l2",

        "linear_svm_loss": "squared_hinge",

        "linear_svm_dual": "auto",

        "convergence_warning_policy":
            "RECORD_WARNINGS_WITHOUT_SILENT_PARAMETER_CHANGES"
    },

    "svm_calibration": {

        "grouping":
            "ORIGINAL_LEAKAGE_COMPONENT",

        "learned_preprocessing_refitted_inside_each_calibration_fold":
            True,

        "calibration_features":
            "INTERNAL_GROUP_ISOLATED_OOF_DECISION_MARGINS",

        "calibration_model":
            "FIXED_L2_LOGISTIC_REGRESSION_C_1",

        "minimum_group_folds": 3,

        "class_presence_required_in_internal_training": True,

        "invalid_calibration_fallback":
            "LAPLACE_SMOOTHED_TRAINING_PREVALENCE",

        "fallback_formula":
            "(positive_training_records + 1) / "
            "(training_records + 2)",

        "original_constant_targets_excluded_from_calibration":
            True,

        "fallback_reported_for_each_target": True
    },

    "model_tuning": {

        "evaluate_same_threshold_across_tuning_folds": True,

        "primary_score":
            "MEAN_TUNING_FOLD_CHILD_MICRO_F1",

        "secondary_score":
            "MEAN_TUNING_FOLD_CHILD_MACRO_F1",

        "tie_tolerance": 1e-12,

        "threshold_tie_break": [

            "CLOSEST_TO_0_5",

            "HIGHER_THRESHOLD"
        ],

        "configuration_tie_break": [

            "LOWER_C",

            "UNWEIGHTED",

            "SIMPLER_REPRESENTATION"
        ],

        "model_specific_development_selection": True,

        "heldout_selection": False
    },

    "threshold_ablations": {

        "fixed_threshold": 0.5,

        "global_threshold_metric": "CHILD_MICRO_F1",

        "level_specific_metrics": {

            "parent": "PARENT_MICRO_F1",

            "child": "CHILD_MICRO_F1"
        },

        "per_label_support": {

            "minimum_positive_records": 10,

            "minimum_negative_records": 10,

            "scope":
                "CONCATENATED_GROUP_ISOLATED_DEVELOPMENT_PREDICTIONS"
        },

        "per_label_shrinkage": 0.5,

        "unsupported_label_threshold":
            "CORRESPONDING_LEVEL_THRESHOLD",

        "constant_target_thresholds":
            "NOT_TUNED"
    }
}


# ============================================================
# 5. APPROVAL DOCUMENT
# ============================================================

approved = {

    "research_name": "DSHC",

    "phase": 13,

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "protocol_status":
        "APPROVED_LIMITED_EXPERIMENTAL_SCOPE",

    "approval_method":
        "EXPLICIT_LOCAL_COMMAND_LINE_APPROVAL",

    "analysis_role": "EXPLORATORY",

    "protocol_references": {

        "07A": {

            "path": str(
                draft_path.relative_to(ROOT)
            ),

            "sha256": sha256(draft_path)
        },

        "07C": {

            "path": str(
                model_path.relative_to(ROOT)
            ),

            "sha256": sha256(model_path)
        }
    },

    "model_authorizations": authorization,

    "implementation_conventions": conventions,

    "global_restrictions": {

        "model_downloads_authorized": False,

        "heldout_inference_authorized": False,

        "heldout_outcome_access_authorized": False,

        "reserved_calibration_access_authorized": False,

        "classifier_selection_on_heldout_authorized": False,

        "downstream_estimator_training_authorized": False,

        "independent_external_validation_authorized": False,

        "gold_operational_inputs_authorized": False,

        "historical_confirmatory_claims_authorized": False,

        "frozen_artifact_modification_authorized": False
    },

    "historical_conclusions_preserved": True,

    "public_preregistration_claim": False,

    "additional_approval_required_for_scope_expansion": True
}


# ============================================================
# 6. REVIEW APPROVAL SCOPE
# ============================================================

print("\nMODEL AUTHORIZATION REGISTER")

for model_id, item in authorization.items():

    if item.get("development_training"):

        status = "DEVELOPMENT_TRAINING"

    elif item.get("synthetic_training_pilot"):

        status = "SYNTHETIC_TRAINING_ONLY"

    elif item.get("synthetic_inference"):

        status = "SYNTHETIC_INFERENCE_ONLY"

    else:

        status = item["status"]

    print(

        f"{model_id:4s} | "

        f'{item["model"]:39s} | '

        f"{status}"
    )

print("\nRESEARCH RESTRICTIONS")

print("Analysis designation       : EXPLORATORY")

print("Held-out outcome access    : PROHIBITED")

print("Reserved calibration access: PROHIBITED")

print("Gold operational inputs    : PROHIBITED")

print("External validation        : NOT APPROVED")

print("Historical conclusions     : PRESERVED")

print("Frozen artifact changes    : PROHIBITED")

if not args.approve:

    print("\nREVIEW COMPLETED")

    print("Protocol approval: PENDING")

    print("No files generated.")

    print("Run with --approve after reviewing the scope.")

    raise SystemExit(0)


# ============================================================
# 7. EXPORT APPROVED PROTOCOL
# ============================================================

OUTPUT.write_text(

    json.dumps(

        approved,

        indent=2
    ) + "\n"
)

manifest = {

    "research_name": "DSHC",

    "phase": 13,

    "script": "07D_protocol_approval",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "protocol_status":
        "APPROVED_LIMITED_EXPERIMENTAL_SCOPE",

    "analysis_role": "EXPLORATORY",

    "development_training_models": authorized_training,

    "synthetic_inference_models": [

        "A03",

        "A04",

        "A05"
    ],

    "synthetic_training_pilot_models": [

        "A06",

        "A07",

        "A08"
    ],

    "model_training_performed": False,

    "model_downloads_performed": False,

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
# 8. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("07D | FINAL PROTOCOL APPROVAL SUMMARY")
print("=" * 72)

print("Registered classifiers       : 10")

print("Development training models  : 2")

print("Synthetic inference models   : 3")

print("Synthetic training pilots    : 3")

print("Deferred model configurations: 2")

print("Validation checks            :", len(CHECKS))

print("Failed validation checks     : 0")

print("\nRESEARCH STATUS")

print("Advanced protocol           : APPROVED")
print("Approval scope              : LIMITED")
print("Traditional ML training     : AUTHORIZED")
print("Transformer empirical training: NOT AUTHORIZED")
print("Synthetic transformer pilots: AUTHORIZED")
print("Held-out evaluation         : NOT AUTHORIZED")
print("Independent validation      : PENDING")
print("Research role               : EXPLORATORY")
print("Model training performed    : NO")
print("Original scientific outcomes: PRESERVED")
print("Frozen artifacts modified   : NO")

print("\nApproved protocol checksum:")

print(sha256(OUTPUT))

print("\nManifest checksum:")

print(sha256(MANIFEST))

print("\nNEXT STAGE: TRADITIONAL CLASSIFIER DEVELOPMENT")

print("=" * 72)
print("07D | PROTOCOL APPROVAL COMPLETED")
print("=" * 72)
