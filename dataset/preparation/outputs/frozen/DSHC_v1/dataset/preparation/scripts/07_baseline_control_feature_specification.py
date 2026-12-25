from pathlib import Path
from datetime import datetime
from collections import Counter

import hashlib
import json
import re

import pandas as pd
import numpy as np

# ============================================================
# DSHC RESEARCH
# PHASE 3 | DATASET PREPARATION
# 07 | BASELINE AND CONTROL FEATURE SPECIFICATION
# ============================================================

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

EXP = ROOT / "dataset/exploration/outputs"
PREP = ROOT / "dataset/preparation/outputs"

REPORT_DIR = PREP / "reports"
TABLE_DIR = PREP / "tables"
VALIDATED_DIR = PREP / "validated"
SPLIT_DIR = PREP / "splits"

SOURCE = EXP / "validated/Promise++_utf8_candidate.csv"

PROTOCOL_DIR = (
    ROOT / "documentation/experimental_protocol"
)

REPORT = []
SAVED = []


def log(message=""):
    print(message)
    REPORT.append(str(message))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):

    return pd.read_csv(
        path,
        encoding="utf-8",
        dtype=str,
        keep_default_na=False,
        na_filter=False
    )


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_csv(path, records):

    if not isinstance(records, pd.DataFrame):
        records = pd.DataFrame(records)

    records.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    SAVED.append(path)


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    SAVED.append(path)


log("=" * 80)
log("DSHC RESEARCH")
log("PHASE 3 | DATASET PREPARATION")
log("07 | BASELINE AND CONTROL FEATURE SPECIFICATION")
log("=" * 80)

log(f"Execution time: {datetime.now().isoformat()}")

# ============================================================
# 1. INHERITED ARTIFACT INTEGRITY
# ============================================================

log("\n1. INHERITED ARTIFACT INTEGRITY")
log("-" * 80)

manifest_specs = [
    (
        "00_phase3_initialization_manifest.json",
        "source_inventory"
    ),
    (
        "02_research_population_manifest.json",
        "exported_artifacts"
    ),
    (
        "03_hierarchical_target_encoding_manifest.json",
        "exported_artifacts"
    ),
    (
        "04_duplicate_conflict_handling_manifest.json",
        "exported_artifacts"
    ),
    (
        "05_leakage_controlled_partition_manifest.json",
        "exported_artifacts"
    ),
    (
        "06_nested_validation_cross_fitting_manifest.json",
        "exported_artifacts"
    )
]

source_hash = sha256(SOURCE)

verified = set()

for filename, artifact_key in manifest_specs:

    manifest = read_json(
        VALIDATED_DIR / filename
    )

    assert manifest[
        "source_dataset_sha256"
    ] == source_hash

    for artifact in manifest[artifact_key]:

        path = ROOT / artifact["path"]

        if sha256(path) != artifact["sha256"]:
            raise ValueError(
                f"Artifact integrity failure: {path}"
            )

        verified.add(str(path.relative_to(ROOT)))

nested = read_json(
    VALIDATED_DIR /
    "06_nested_validation_cross_fitting_manifest.json"
)

encoding = read_json(
    VALIDATED_DIR /
    "03_hierarchical_target_encoding_manifest.json"
)

taxonomy = read_json(
    VALIDATED_DIR /
    "03_hierarchical_taxonomy.json"
)

annotation = read_json(
    VALIDATED_DIR /
    "01_annotation_semantics_version_manifest.json"
)

assert nested["nested_partitions_validated"] is True

assert nested[
    "actual_oof_predictions_generated"
] is False

assert nested["validated_partition_designs"] == 45

assert nested[
    "primary_oof_prediction_slots"
] == 2573

log(f"Verified inherited artifacts: {len(verified)}")
log("Inherited artifact integrity: PASS")
log("Source dataset checksum: PASS")

# ============================================================
# 2. LOAD RESEARCH POPULATIONS
# ============================================================

log("\n2. RESEARCH POPULATIONS")
log("-" * 80)

source = read_csv(SOURCE)

primary = read_csv(
    VALIDATED_DIR /
    "04_primary_population_retained.csv"
)

alternative = read_csv(
    VALIDATED_DIR /
    "02_defect_population_candidate.csv"
)

pilot_inclusive = read_csv(
    VALIDATED_DIR /
    "02_pilot_inclusive_population_candidate.csv"
)

assert len(source) == 3650
assert len(primary) == 1726
assert len(alternative) == 3281
assert len(pilot_inclusive) == 1861

assert source["requirementID"].is_unique

POPULATIONS = {
    "primary": primary,
    "alternative_defect": alternative,
    "pilot_inclusive": pilot_inclusive
}

for name, data in POPULATIONS.items():

    assert data["requirementID"].is_unique

    assert set(data["requirementID"]).issubset(
        source["requirementID"]
    )

    log(
        f"{name:25s} | "
        f"Records={len(data):4d} | "
        f"Projects={data['projectID'].nunique()}"
    )

PARENT_COLUMNS = taxonomy["parent_target_columns"]
CHILD_COLUMNS = taxonomy["child_target_columns"]

TARGET_COLUMNS = PARENT_COLUMNS + CHILD_COLUMNS

assert len(PARENT_COLUMNS) == 9
assert len(CHILD_COLUMNS) == 40
assert len(TARGET_COLUMNS) == 49

log("Classification dimensions: 49")

# ============================================================
# 3. CLASSIFICATION BASELINE SPECIFICATION
# ============================================================

log("\n3. CLASSIFICATION BASELINES")
log("-" * 80)

CLASSIFICATION_BASELINES = [
    {
        "model_id": "B01",
        "model": "Training-label prevalence",
        "family": "NAIVE",
        "training_population": "primary",
        "representation": "Training-only label frequencies",
        "output": "49 marginal probabilities",
        "hierarchy_policy": "Independent",
        "hyperparameter_configurations": 0,
        "priority": "REQUIRED"
    },
    {
        "model_id": "B02",
        "model": "TF-IDF + Logistic Regression",
        "family": "TRADITIONAL_ML",
        "training_population": "primary",
        "representation": "Word unigram and bigram TF-IDF",
        "output": "49 one-vs-rest probabilities",
        "hierarchy_policy": "Independent",
        "hyperparameter_configurations": 3,
        "priority": "REQUIRED"
    },
    {
        "model_id": "B03",
        "model": "DistilBERT",
        "family": "TRANSFORMER",
        "training_population": "primary",
        "representation": "Contextual text representation",
        "output": "49 sigmoid probabilities",
        "hierarchy_policy": "Independent",
        "hyperparameter_configurations": 3,
        "priority": "REQUIRED"
    },
    {
        "model_id": "B04",
        "model": "DistilBERT + hierarchy consistency",
        "family": "HIERARCHICAL_INFERENCE",
        "training_population": "primary",
        "representation": "Reuse B03 predictions",
        "output": "Hierarchy-consistent label decisions",
        "hierarchy_policy": "Parent-child consistency",
        "hyperparameter_configurations": 0,
        "priority": "REQUIRED"
    }
]

for item in CLASSIFICATION_BASELINES:

    log(
        f"{item['model_id']} | "
        f"{item['model']:42s} | "
        f"{item['priority']}"
    )

# B04 is an inference baseline, not an independently
# trained transformer architecture.

# ============================================================
# 4. DEFECT PREDICTION BASELINES
# ============================================================

log("\n4. DEFECT PREDICTION BASELINES")
log("-" * 80)

DEFECT_BASELINES = [
    {
        "model_id": "D00",
        "model": "Training defect prevalence",
        "representation": "Training-only positive rate",
        "priority": "REQUIRED",
        "hyperparameter_configurations": 0
    },
    {
        "model_id": "D01",
        "model": "Linguistic features + Logistic Regression",
        "representation": "Fixed text-derived control features",
        "priority": "REQUIRED",
        "hyperparameter_configurations": 3
    },
    {
        "model_id": "D02",
        "model": "TF-IDF + Logistic Regression",
        "representation": "Word unigram and bigram TF-IDF",
        "priority": "REQUIRED",
        "hyperparameter_configurations": 3
    },
    {
        "model_id": "D03",
        "model": "DistilBERT",
        "representation": "Contextual text representation",
        "priority": "REQUIRED",
        "hyperparameter_configurations": 3
    }
]

DEFECT_ROLES = [
    {
        "target": "non_conformance",
        "source": "isConforming",
        "defect_value": "0",
        "role": "PRIMARY_CANDIDATE",
        "training_population": "primary"
    },
    {
        "target": "non_singularity",
        "source": "isAtomic",
        "defect_value": "0",
        "role": "SECONDARY_CONDITIONAL",
        "training_population": "primary"
    },
    {
        "target": "ambiguity_cue_present",
        "source": "isAmbiguous",
        "defect_value": "1",
        "role": "EXPLORATORY",
        "training_population": "primary"
    }
]

for item in DEFECT_BASELINES:

    log(
        f"{item['model_id']} | "
        f"{item['model']}"
    )

log(
    "\nPrimary defect training uses the same "
    "population as the classification task."
)

log(
    "The expanded 3281-record defect population "
    "is reserved for a controlled sensitivity experiment."
)

# ============================================================
# 5. PROVISIONAL MODEL CONFIGURATIONS
# ============================================================

log("\n5. PROVISIONAL MODEL CONFIGURATIONS")
log("-" * 80)

TFIDF_CONFIG = {
    "analyzer": "word",
    "ngram_range": [1, 2],
    "lowercase": True,
    "min_df": 2,
    "max_features": 20000,
    "sublinear_tf": True,
    "norm": "l2",
    "stop_words": None,
    "fit_scope": "CURRENT_TRAINING_PARTITION_ONLY"
}

LOGISTIC_CONFIG = {
    "penalty": "l2",
    "solver": "lbfgs",
    "max_iter": 2000,
    "class_weight": None,
    "C_candidates": [0.1, 1.0, 10.0],
    "random_state": 42,
    "classification_strategy": "ONE_VS_REST"
}

TRANSFORMER_CONFIG = {
    "checkpoint_candidate": "distilbert-base-uncased",
    "checkpoint_revision": "RESOLVE_BEFORE_TRAINING",
    "maximum_sequence_length": 256,
    "train_batch_size": 8,
    "gradient_accumulation_steps": 2,
    "effective_batch_size": 16,
    "evaluation_batch_size": 16,
    "epochs": 5,
    "learning_rate_candidates": [
        1e-5,
        2e-5,
        5e-5
    ],
    "weight_decay": 0.01,
    "warmup_ratio": 0.10,
    "optimizer": "AdamW",
    "scheduler": "linear",
    "classification_head": "49 sigmoid outputs",
    "classification_loss": "Masked BCEWithLogitsLoss",
    "defect_head": "One binary output per independent model",
    "defect_loss": "BCEWithLogitsLoss",
    "seed_candidates": [42, 123, 2026],
    "initial_seed": 42,
    "precision_policy": "VERIFY_HARDWARE_BEFORE_TRAINING",
    "training_duration_selection": "Fixed five epochs",
    "early_stopping": False
}

CONFIGURATION_POLICY = {
    "tfidf": TFIDF_CONFIG,
    "logistic_regression": LOGISTIC_CONFIG,
    "transformer": TRANSFORMER_CONFIG,
    "initial_classification_threshold": 0.5,
    "threshold_status": "PROVISIONAL",
    "hyperparameter_selection_scope": (
        "Prespecified nested tuning partitions"
    ),
    "calibration_used_for_base_model_selection": False,
    "outer_test_used_for_model_selection": False,
    "class_weighting_primary_baseline": "UNWEIGHTED",
    "class_weighting_extension": (
        "Training-only weights in controlled ablation"
    ),
    "configuration_finalized": False
}

log(
    "TF-IDF vocabulary limit: "
    f"{TFIDF_CONFIG['max_features']}"
)

log(
    "Logistic C candidates: "
    f"{LOGISTIC_CONFIG['C_candidates']}"
)

log(
    "Transformer checkpoint candidate: "
    f"{TRANSFORMER_CONFIG['checkpoint_candidate']}"
)

log(
    "Transformer learning rates: "
    f"{TRANSFORMER_CONFIG['learning_rate_candidates']}"
)

log(
    "Maximum sequence length: "
    f"{TRANSFORMER_CONFIG['maximum_sequence_length']}"
)

log("Configuration status: PROVISIONAL")

# ============================================================
# 6. RECONSTRUCT TEXT-ONLY CONTROL FEATURES
# ============================================================

log("\n6. TEXT-ONLY CONTROL FEATURE CONSTRUCTION")
log("-" * 80)

# Reproduce the fixed linguistic rules from
# Phase 2 Script 11.
#
# No feature selection uses labels or test outcomes.

PATTERNS = {
    "contains_shall":
        r"\bshall\b",

    "contains_must":
        r"\bmust\b",

    "contains_mandatory_modal":
        r"\b(?:shall|must)\b",

    "contains_weak_modal":
        r"\b(?:should|may|might|could)\b",

    "contains_will":
        r"\bwill\b",

    "contains_can":
        r"\bcan\b",

    "contains_and":
        r"\band\b",

    "contains_or":
        r"\bor\b",

    "contains_and_or":
        r"\band\s*/\s*or\b",

    "contains_multiple_modal_occurrences":
        r"\b(?:shall|must|should|will)\b",

    "contains_vague_word":
        r"\b(?:easy|easily|appropriate|adequate|"
        r"reasonable|efficient|fast|quickly|"
        r"flexible|sufficient|user.friendly|"
        r"intuitive|acceptable)\b",

    "contains_open_ended_phrase":
        r"\b(?:etc|as needed|as necessary|"
        r"where possible|and so on|"
        r"if required|if necessary)\b",

    "contains_tbd":
        r"\b(?:TBD|TBC|TBA)\b",

    "contains_reference_phrase":
        r"\b(?:as described|as specified|"
        r"refer to|see section|see figure|"
        r"mentioned above|below)\b",

    "contains_condition":
        r"\b(?:if|when|unless|provided that)\b",

    "contains_ability_phrase":
        r"\b(?:be able to|ability to)\b",

    "contains_numeric_value":
        r"\d",

    "contains_measurement_unit":
        r"\b(?:milliseconds?|seconds?|minutes?|"
        r"hours?|kilobytes?|megabytes?|gigabytes?|"
        r"percent|percentage|ms|mb|gb)\b|%",

    "contains_negation":
        r"\b(?:not|never|without|no)\b",

    "contains_parentheses":
        r"[()]",

    "contains_semicolon":
        r";",

    "contains_list_marker":
        r"(?:^|\s)(?:\d+[.)]|[a-zA-Z][)])\s"
}


def build_text_features(data):

    features = data[
        ["requirementID"]
    ].copy()

    text = data["requirementText"]

    features["word_count"] = (
        text.str.split().str.len()
    )

    features["character_count"] = (
        text.str.len()
    )

    for name, pattern in PATTERNS.items():

        if name == "contains_multiple_modal_occurrences":

            values = text.str.count(
                pattern,
                flags=re.IGNORECASE
            ).ge(2)

        else:

            values = text.str.contains(
                pattern,
                flags=re.IGNORECASE,
                regex=True,
                na=False
            )

        features[name] = values.astype(np.int8)

    features["missing_mandatory_modal"] = (
        1 - features["contains_mandatory_modal"]
    )

    for threshold in [10, 20, 30, 50]:

        name = f"word_count_above_{threshold}"

        features[name] = (
            features["word_count"]
            .gt(threshold)
            .astype(np.int8)
        )

    return features


features = build_text_features(source)

TEXT_FEATURES = [
    column for column in features.columns
    if column != "requirementID"
]

BINARY_TEXT_FEATURES = [
    column for column in TEXT_FEATURES
    if column not in {
        "word_count",
        "character_count"
    }
]

assert len(TEXT_FEATURES) == 29
assert len(BINARY_TEXT_FEATURES) == 27

assert features["requirementID"].is_unique

assert features[BINARY_TEXT_FEATURES].isin(
    [0, 1]
).all().all()

assert not features[TEXT_FEATURES].isna().any().any()

assert np.isfinite(
    features[TEXT_FEATURES].to_numpy(dtype=float)
).all()

log(f"Source records: {len(features)}")
log(f"Binary linguistic features: {len(BINARY_TEXT_FEATURES)}")
log("Numerical length features: 2")
log(f"Total linguistic controls: {len(TEXT_FEATURES)}")

# ============================================================
# 7. VERIFY PHASE 2 FEATURE EQUIVALENCE
# ============================================================

log("\n7. PHASE 2 FEATURE RECONCILIATION")
log("-" * 80)

historical = read_csv(
    EXP / "tables/11_requirement_shortcut_profile.csv"
)

assert len(historical) == 3479

assert historical["requirementID"].is_unique

aligned = features.set_index(
    "requirementID"
).loc[
    historical["requirementID"]
]

feature_checks = []

for column in TEXT_FEATURES:

    assert column in historical.columns

    if column in BINARY_TEXT_FEATURES:

        values = historical[column].str.lower()

        assert values.isin(
            ["true", "false", "0", "1"]
        ).all()

        expected = values.isin(
            ["true", "1"]
        ).astype(int).to_numpy()

    else:

        expected = pd.to_numeric(
            historical[column],
            errors="raise"
        ).to_numpy()

    actual = aligned[column].to_numpy()

    mismatches = int(
        np.sum(actual != expected)
    )

    feature_checks.append({
        "feature": column,
        "records_checked": len(expected),
        "mismatches": mismatches,
        "status": (
            "PASS" if mismatches == 0 else "FAIL"
        )
    })

    if mismatches:

        raise ValueError(
            f"Feature mismatch: {column}: "
            f"{mismatches} records"
        )

log(
    "Phase 2 feature reconciliation: "
    f"{len(feature_checks)}/29 PASS"
)

log("Historical records checked: 3479")

# ============================================================
# 8. EXPORT TEXT-ONLY FEATURES
# ============================================================

log("\n8. EXPORT TEXT-ONLY FEATURES")
log("-" * 80)

feature_exports = []

ALL_FEATURE_POPULATIONS = {
    "full_corpus": source,
    **POPULATIONS
}

for name, data in ALL_FEATURE_POPULATIONS.items():

    exported_features = features.set_index(
        "requirementID"
    ).loc[
        data["requirementID"]
    ].reset_index()

    path = (
        VALIDATED_DIR /
        f"07_{name}_text_control_features.csv"
    )

    save_csv(path, exported_features)

    reconstructed = read_csv(path)

    pd.testing.assert_frame_equal(
        exported_features.astype(str),
        reconstructed,
        check_dtype=False
    )

    feature_exports.append({
        "population": name,
        "records": len(exported_features),
        "features": len(TEXT_FEATURES),
        "file": path.name,
        "sha256": sha256(path),
        "roundtrip_status": "PASS"
    })

    log(
        f"{name:25s} | "
        f"Records={len(exported_features):4d} | "
        "Features=29 | PASS"
    )

# ============================================================
# 9. TRAINING-ONLY CLASS SUPPORT POLICY
# ============================================================

log("\n9. TRAINING-ONLY CLASS SUPPORT POLICY")
log("-" * 80)

support = read_csv(
    TABLE_DIR /
    "06_training_only_class_support.csv"
)

support = support.loc[
    support["population"].eq("primary")
].copy()

for column in [
    "positive_records",
    "negative_records"
]:

    support[column] = pd.to_numeric(
        support[column],
        errors="raise"
    )

support["target_status"] = np.select(
    [
        support["positive_records"].eq(0)
        & support["negative_records"].eq(0),

        support["positive_records"].eq(0),

        support["negative_records"].eq(0)
    ],
    [
        "NO_TRAINING_RECORDS",
        "NO_TRAINING_POSITIVES",
        "NO_TRAINING_NEGATIVES"
    ],
    default="BOTH_CLASSES_AVAILABLE"
)

support["supervised_loss_enabled"] = (
    support["target_status"].eq(
        "BOTH_CLASSES_AVAILABLE"
    )
)

support["fallback_probability"] = np.select(
    [
        support["target_status"].eq(
            "NO_TRAINING_POSITIVES"
        ),

        support["target_status"].eq(
            "NO_TRAINING_NEGATIVES"
        )
    ],
    [
        0.0,
        1.0
    ],
    default=np.nan
)

assert not support[
    "target_status"
].eq("NO_TRAINING_RECORDS").any()

support_summary = (
    support.groupby([
        "stage",
        "target_status"
    ])
    .size()
    .reset_index(name="events")
)

log(support_summary.to_string(index=False))

log(
    "\nTraining-absent labels receive a fixed "
    "zero prediction probability."
)

log(
    "Training-constant positive labels receive "
    "a fixed probability of one."
)

log(
    "Only targets with both classes contribute "
    "to supervised classification loss."
)

log(
    "All gold test annotations remain "
    "in the evaluation population."
)

# ============================================================
# 10. UNCERTAINTY FEATURE SPECIFICATION
# ============================================================

log("\n10. UNCERTAINTY FEATURE SPECIFICATION")
log("-" * 80)

UNCERTAINTY_FEATURES = []

for level in ["parent", "child"]:

    definitions = {
        "maximum_probability":
            "Maximum probability across target dimensions",

        "mean_confidence":
            "Mean max(p, 1-p) over trainable dimensions",

        "minimum_confidence":
            "Minimum max(p, 1-p) over trainable dimensions",

        "mean_binary_entropy":
            "Mean binary entropy over trainable dimensions",

        "maximum_binary_entropy":
            "Maximum binary entropy over trainable dimensions",

        "mean_boundary_distance":
            "Mean absolute distance from 0.5 over trainable dimensions",

        "minimum_boundary_distance":
            "Minimum absolute distance from 0.5 over trainable dimensions",

        "top_two_margin":
            "Largest minus second-largest probability",

        "trainable_label_fraction":
            "Fraction of dimensions having both training classes"
    }

    for name, definition in definitions.items():

        UNCERTAINTY_FEATURES.append({
            "feature": f"{level}_{name}",
            "level": level,
            "definition": definition,
            "source": (
                "Current fitted classifier and "
                "training-only class support"
            ),
            "role": "UNCERTAINTY_CONTROL"
        })

UNCERTAINTY_COLUMNS = [
    item["feature"]
    for item in UNCERTAINTY_FEATURES
]

PROBABILITY_COLUMNS = [
    f"prob__{column}"
    for column in TARGET_COLUMNS
]

TRAINABLE_MASK_COLUMNS = [
    f"trainable__{column}"
    for column in TARGET_COLUMNS
]

PREDICTION_CONTROLS = []

for level in ["parent", "child"]:

    definitions = {
        "predicted_cardinality":
            "Number of predicted positive labels",

        "empty_prediction":
            "Indicator that no positive label was predicted",

        "minimum_predicted_label_frequency":
            "Minimum training prevalence of predicted labels",

        "mean_predicted_label_frequency":
            "Mean training prevalence of predicted labels",

        "maximum_predicted_label_frequency":
            "Maximum training prevalence of predicted labels"
    }

    for name, definition in definitions.items():

        PREDICTION_CONTROLS.append({
            "feature": f"{level}_{name}",
            "level": level,
            "definition": definition,
            "source": (
                "Current model predictions and "
                "training-only label frequencies"
            ),
            "role": "CLASSIFICATION_CONTROL"
        })

PREDICTION_CONTROL_COLUMNS = [
    item["feature"]
    for item in PREDICTION_CONTROLS
]

log(
    f"Raw classification probability features: "
    f"{len(PROBABILITY_COLUMNS)}"
)

log(
    f"Training support mask features: "
    f"{len(TRAINABLE_MASK_COLUMNS)}"
)

log(
    f"Uncertainty summary features: "
    f"{len(UNCERTAINTY_COLUMNS)}"
)

log(
    f"Prediction structure controls: "
    f"{len(PREDICTION_CONTROL_COLUMNS)}"
)

FEATURE_NUMERICAL_POLICY = {
    "entropy_log_base": 2,
    "entropy_range": [0.0, 1.0],
    "entropy_at_zero_or_one": 0.0,

    "no_trainable_dimensions": (
        "Use zero for aggregate uncertainty and "
        "retain the trainable-label fraction"
    ),

    "empty_prediction_frequency_value": 0.0,

    "empty_prediction_indicator_required": True,

    "label_frequency_definition": (
        "Positive training records divided "
        "by applicable training records"
    ),

    "frequency_scope_oof": (
        "Corresponding crossfit-fit population"
    ),

    "frequency_scope_calibration_test": (
        "Complete outer development population"
    ),

    "missing_model_probability_policy": (
        "Raise validation error; do not silently impute"
    ),

    "all_features_finite_required": True
}

# ============================================================
# 11. DEFECT-INFORMED FEATURE COMBINATIONS
# ============================================================

log("\n11. ERROR-ESTIMATOR FEATURE COMBINATIONS")
log("-" * 80)

# Include raw probabilities and support masks so
# the conventional uncertainty baseline is strong.

E01 = (
    PROBABILITY_COLUMNS
    + TRAINABLE_MASK_COLUMNS
    + UNCERTAINTY_COLUMNS
)

E02 = E01 + PREDICTION_CONTROL_COLUMNS

E03 = E02 + TEXT_FEATURES

E04 = E03 + [
    "predicted_non_conformance_probability"
]

E05 = E04 + [
    "predicted_non_singularity_probability"
]

E06 = E05 + [
    "predicted_ambiguity_cue_probability"
]

E07 = E03 + [
    "gold_non_conformance"
]

FEATURE_SETS = {
    "E00": [
        "child_mean_binary_entropy"
    ],
    "E01": E01,
    "E02": E02,
    "E03": E03,
    "E04": E04,
    "E05": E05,
    "E06": E06,
    "E07": E07,

    # Additional diagnostic comparators.

    "E08": TEXT_FEATURES,

    "E09": [
        "predicted_non_conformance_probability"
    ]
}

ESTIMATOR_ROLES = {
    "E00": "UNTRAINED_UNCERTAINTY_SCORE",
    "E01": "CONVENTIONAL_UNCERTAINTY_BASELINE",
    "E02": "CLASSIFICATION_CONTROL_BASELINE",
    "E03": "FULL_NONDEFECT_CONTROL",
    "E04": "PRIMARY_DEFECT_EXTENSION",
    "E05": "SECONDARY_DEFECT_EXTENSION",
    "E06": "EXPLORATORY_DEFECT_EXTENSION",
    "E07": "GOLD_DEFECT_ORACLE",
    "E08": "TEXT_ONLY_DIAGNOSTIC",
    "E09": "DEFECT_ONLY_DIAGNOSTIC"
}

estimator_register = []

for model_id, columns in FEATURE_SETS.items():

    assert len(columns) == len(set(columns))

    estimator_register.append({
        "estimator_id": model_id,
        "role": ESTIMATOR_ROLES[model_id],
        "feature_count": len(columns),
        "operational_model": model_id != "E07",
        "estimator": (
            "Direct uncertainty score"
            if model_id == "E00"
            else "Logistic Regression"
        ),
        "feature_columns": "; ".join(columns)
    })

    log(
        f"{model_id} | "
        f"Features={len(columns):3d} | "
        f"{ESTIMATOR_ROLES[model_id]}"
    )

assert set(E03).issubset(E04)

assert set(E04) - set(E03) == {
    "predicted_non_conformance_probability"
}

assert set(E05) - set(E04) == {
    "predicted_non_singularity_probability"
}

assert set(E06) - set(E05) == {
    "predicted_ambiguity_cue_probability"
}

log("\nIncremental feature comparison validation: PASS")

# ============================================================
# 12. ERROR-ESTIMATOR CONFIGURATION
# ============================================================

log("\n12. ERROR-ESTIMATOR CONFIGURATION")
log("-" * 80)

META_CONFIG = {
    "model": "LogisticRegression",
    "penalty": "l2",
    "C": 1.0,
    "solver": "lbfgs",
    "max_iter": 2000,
    "class_weight": None,
    "random_state": 42,

    "scaling": "StandardScaler",

    "scaler_fit_scope": (
        "Current outer development OOF features"
    ),

    "training_scope": (
        "Current outer development OOF features "
        "and prespecified classification error outcomes"
    ),

    "hyperparameter_search": False,

    "training_error_target": "DEFINE_IN_SCRIPT_08",

    "single_class_error_target_policy": (
        "Mark estimator infeasible; report event counts "
        "and use descriptive uncertainty-only evaluation"
    ),

    "primary_comparison": ["E03", "E04"],

    "matched_comparison_requirements": [
        "Same classifier predictions",
        "Same requirement identifiers",
        "Same error targets",
        "Same outer folds",
        "Same estimator configuration",
        "Same calibration protocol",
        "Only the prespecified feature set changes"
    ],

    "gold_defect_oracle_separate": True,
    "in_sample_performance_reportable": False,
    "configuration_finalized": False
}

log("Estimator: Logistic Regression")
log("Regularization: L2")
log("Regularization C: 1.0")
log("Scaling: StandardScaler")
log("Meta-model hyperparameter search: NO")
log("Primary comparison: E03 vs E04")

# ============================================================
# 13. FEATURE AVAILABILITY AND LEAKAGE POLICY
# ============================================================

log("\n13. FEATURE AVAILABILITY AND LEAKAGE POLICY")
log("-" * 80)

feature_register = []

for column in TEXT_FEATURES:

    feature_register.append({
        "feature": column,
        "source": "Raw requirement text",
        "operational_input": True,
        "role": "TEXT_CONTROL"
    })

for column in PROBABILITY_COLUMNS:

    feature_register.append({
        "feature": column,
        "source": "Permitted classifier predictions",
        "operational_input": True,
        "role": "CLASSIFICATION_PROBABILITY"
    })

for column in TRAINABLE_MASK_COLUMNS:

    feature_register.append({
        "feature": column,
        "source": "Current training partition only",
        "operational_input": True,
        "role": "TRAINING_SUPPORT_CONTROL"
    })

for item in (
    UNCERTAINTY_FEATURES
    + PREDICTION_CONTROLS
):

    feature_register.append({
        "feature": item["feature"],
        "source": item["source"],
        "operational_input": True,
        "role": item["role"]
    })

for target in [
    "non_conformance",
    "non_singularity",
    "ambiguity_cue"
]:

    feature_register.append({
        "feature": f"predicted_{target}_probability",
        "source": "Permitted defect model predictions",
        "operational_input": True,
        "role": "PREDICTED_DEFECT"
    })

feature_register.append({
    "feature": "gold_non_conformance",
    "source": "Released quality annotation",
    "operational_input": False,
    "role": "ORACLE_ONLY"
})

register_df = pd.DataFrame(
    feature_register
)

assert register_df["feature"].is_unique

allowed_operational_features = set(
    register_df.loc[
        register_df["operational_input"],
        "feature"
    ]
)

for model_id, columns in FEATURE_SETS.items():

    if model_id != "E07":

        assert set(columns).issubset(
            allowed_operational_features
        )

FORBIDDEN_RAW_FEATURES = [
    "requirementID",
    "projectID",
    "leakage_group",
    "_OriginalClass_",
    "pilotFlag",
    "requirementType",
    "constraintCategory",
    "isConforming",
    "isAtomic",
    "isAmbiguous",
    "hasQualityProperty",
    "characteristic",
    "subCharacteristic",
    "parent_cardinality",
    "child_cardinality",
    "historical_text_changed",
    "original_rater_disagreement",
    "original_consensus_revision",
    "duplicate_group",
    "gold_label_frequency",
    "gold_classification_error"
]

for model_id, columns in FEATURE_SETS.items():

    assert not set(columns) & set(
        FORBIDDEN_RAW_FEATURES
    )

log(
    f"Registered estimator features: "
    f"{len(register_df)}"
)

log("Operational feature allowlist: PASS")
log("Forbidden raw feature exclusion: PASS")
log("Gold-defect oracle isolation: PASS")

# ============================================================
# 14. HIERARCHICAL BASELINE POLICY
# ============================================================

log("\n14. HIERARCHICAL BASELINE POLICY")
log("-" * 80)

HIERARCHY_POLICY = {
    "B03": {
        "parent_decision": (
            "Threshold parent probabilities independently"
        ),
        "child_decision": (
            "Threshold child probabilities independently"
        ),
        "consistency_enforced": False
    },

    "B04": {
        "prediction_source": "B03",
        "parent_decision": (
            "Union of thresholded parent predictions "
            "and ancestors of thresholded child predictions"
        ),
        "child_decision": (
            "Reuse B03 thresholded child predictions"
        ),
        "consistency_enforced": True,
        "gold_parent_labels_used": False,
        "retraining_required": False
    },

    "probability_policy": (
        "Parent closure changes label decisions only; "
        "do not claim probability calibration or "
        "probability consistency after closure"
    ),

    "root_prediction_allowed": False,

    "selective_backoff": (
        "Define separate omission-aware hierarchical "
        "decision policy in Script 08"
    )
}

log("Independent hierarchical prediction: B03")
log("Ancestor-closure comparison: B04")
log("Additional transformer training for B04: NO")
log("Gold parent input: PROHIBITED")

# ============================================================
# 15. COMPUTATIONAL BUDGET ESTIMATION
# ============================================================

log("\n15. COMPUTATIONAL BUDGET ESTIMATION")
log("-" * 80)

nested_tuning_designs = int(
    nested["nested_tuning_designs"]
)

final_tuning_designs = int(
    nested["final_refit_tuning_designs"]
)

crossfit_refits = int(
    nested["crossfit_designs"]
)

outer_refits = int(
    nested["outer_folds"]
)

total_tuning_designs = (
    nested_tuning_designs
    + final_tuning_designs
)

total_refits = (
    crossfit_refits
    + outer_refits
)

assert total_tuning_designs == 36
assert total_refits == 12

budget_results = []

for model_id, task_count, configurations in [
    ("B01", 1, 0),
    ("B02", 1, 3),
    ("B03", 1, 3),
    ("B04", 0, 0),

    ("D00", 3, 0),
    ("D01", 3, 3),
    ("D02", 3, 3),
    ("D03", 3, 3)
]:

    tuning_jobs = (
        task_count
        * configurations
        * total_tuning_designs
    )

    refit_jobs = (
        task_count
        * total_refits
    )

    budget_results.append({
        "model_id": model_id,
        "independent_tasks": task_count,
        "configurations": configurations,
        "tuning_jobs": tuning_jobs,
        "refit_jobs": refit_jobs,
        "total_jobs_single_seed": (
            tuning_jobs + refit_jobs
        )
    })

budget_df = pd.DataFrame(
    budget_results
)

log(budget_df.to_string(index=False))

transformer_jobs = int(
    budget_df.loc[
        budget_df["model_id"].isin([
            "B03", "D03"
        ]),
        "total_jobs_single_seed"
    ].sum()
)

total_jobs = int(
    budget_df[
        "total_jobs_single_seed"
    ].sum()
)

log(
    f"\nTransformer jobs at one seed: "
    f"{transformer_jobs}"
)

log(
    f"Total base-model jobs at one seed: "
    f"{total_jobs}"
)

log(
    "Transformer jobs at three full seeds: "
    f"{transformer_jobs * 3}"
)

log(
    "\nBudget counts are model-pipeline invocations, "
    "not individual optimizer steps or runtime estimates."
)

log(
    "One-vs-rest pipelines may fit several "
    "individual binary classifiers per invocation."
)

log(
    "The full experimental budget requires "
    "hardware and pilot runtime verification."
)

# ============================================================
# 16. PRIORITIZED EXECUTION PLAN
# ============================================================

log("\n16. PRIORITIZED EXECUTION PLAN")
log("-" * 80)

execution_plan = [
    {
        "stage": 1,
        "models": "B01, B02, D00, D01, D02",
        "objective": (
            "Validate complete traditional baseline pipeline"
        ),
        "status": "PLANNED"
    },
    {
        "stage": 2,
        "models": "B03, B04",
        "objective": (
            "Evaluate contextual and hierarchy-consistent "
            "classification"
        ),
        "status": "PLANNED"
    },
    {
        "stage": 3,
        "models": "D03",
        "objective": (
            "Evaluate semantic defect prediction; "
            "begin with non-conformance"
        ),
        "status": "CONDITIONAL"
    },
    {
        "stage": 4,
        "models": "E00-E04, E08, E09",
        "objective": (
            "Evaluate incremental error-detection value"
        ),
        "status": "CONDITIONAL"
    },
    {
        "stage": 5,
        "models": "E05-E07",
        "objective": (
            "Secondary defect and oracle comparisons"
        ),
        "status": "CONDITIONAL"
    },
    {
        "stage": 6,
        "models": "DSHC selective decision policy",
        "objective": (
            "Risk, coverage and hierarchical specificity"
        ),
        "status": "CONDITIONAL"
    }
]

for item in execution_plan:

    log(
        f"{item['stage']} | "
        f"{item['models']:32s} | "
        f"{item['status']}"
    )

# ============================================================
# 17. SAVE SPECIFICATION ARTIFACTS
# ============================================================

log("\n17. SAVE SPECIFICATION ARTIFACTS")
log("-" * 80)

tables = {
    "07_classification_baseline_register.csv":
        CLASSIFICATION_BASELINES,

    "07_defect_baseline_register.csv":
        DEFECT_BASELINES,

    "07_defect_research_roles.csv":
        DEFECT_ROLES,

    "07_text_feature_reconciliation.csv":
        feature_checks,

    "07_text_feature_export_validation.csv":
        feature_exports,

    "07_training_only_target_policy.csv":
        support,

    "07_training_support_summary.csv":
        support_summary,

    "07_uncertainty_feature_specification.csv":
        UNCERTAINTY_FEATURES,

    "07_prediction_control_specification.csv":
        PREDICTION_CONTROLS,

    "07_error_estimator_register.csv":
        estimator_register,

    "07_feature_availability_register.csv":
        register_df,

    "07_computational_budget.csv":
        budget_df,

    "07_prioritized_execution_plan.csv":
        execution_plan
}

for filename, records in tables.items():

    save_csv(
        TABLE_DIR / filename,
        records
    )

save_json(
    VALIDATED_DIR /
    "07_base_model_configurations.json",
    CONFIGURATION_POLICY
)

save_json(
    VALIDATED_DIR /
    "07_error_estimator_feature_sets.json",
    FEATURE_SETS
)

save_json(
    VALIDATED_DIR /
    "07_error_estimator_configuration.json",
    META_CONFIG
)

save_json(
    VALIDATED_DIR /
    "07_hierarchical_baseline_policy.json",
    HIERARCHY_POLICY
)

save_json(
    VALIDATED_DIR /
    "07_feature_numerical_policy.json",
    FEATURE_NUMERICAL_POLICY
)

save_json(
    VALIDATED_DIR /
    "07_text_feature_definition.json",
    {
        "feature_columns": TEXT_FEATURES,
        "binary_features": BINARY_TEXT_FEATURES,
        "patterns": PATTERNS,
        "regex_case_insensitive": True,
        "multiple_modal_minimum": 2,
        "word_count_thresholds": [10, 20, 30, 50],
        "learned_transformations_applied": False
    }
)

# ============================================================
# 18. SAVE EXPERIMENTAL PROTOCOL DOCUMENT
# ============================================================

protocol_path = (
    PROTOCOL_DIR /
    "07_baseline_and_control_specification.md"
)

protocol_text = """# DSHC Research
## Baseline and Control Feature Specification

Status: Provisional

### Classification baselines

- B01: Training-label prevalence.
- B02: TF-IDF with Logistic Regression.
- B03: DistilBERT with independent parent and child outputs.
- B04: B03 predictions with ancestor closure.

### Specification defect baselines

- D00: Training defect prevalence.
- D01: Linguistic controls with Logistic Regression.
- D02: TF-IDF with Logistic Regression.
- D03: Independent DistilBERT binary prediction.

Non-conformance is the primary defect candidate.
Non-singularity requires annotation-version sensitivity.
Ambiguity cue prediction remains exploratory.

### Primary incremental-value comparison

E03: Classification uncertainty, training support,
predicted multiplicity, label frequency and linguistic controls.

E04: E03 plus predicted non-conformance probability.

All other experimental conditions must remain matched.

### Operational restrictions

- No gold defect annotations in operational estimators.
- No gold parent labels supplied to child classifiers.
- Learned transformations use permitted training data.
- Crossfit holdout groups remain excluded from model tuning.
- Calibration and outer test groups remain excluded from fitting.
- Meta-model hyperparameters are prespecified.
- Training-absent labels remain in evaluation targets.
- Source-version and annotation uncertainty must be reported.

### Computational policy

Traditional ML baselines precede transformer experiments.
The transformer checkpoint and execution budget require
verification before training begins.

### Approval

Model configurations remain provisional.
Evaluation metrics and hierarchical loss are pending.
Binary annotation polarity approval remains pending.
No model training has been performed.
"""

protocol_path.write_text(
    protocol_text,
    encoding="utf-8"
)

SAVED.append(protocol_path)

assert sha256(SOURCE) == source_hash

log("Source dataset preservation: PASS")

# ============================================================
# 19. SAVE BASELINE SPECIFICATION MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",
    "phase": 3,
    "script": "07",

    "created_at": datetime.now().isoformat(),

    "source_dataset_sha256": source_hash,

    "classification_baseline_count": len(
        CLASSIFICATION_BASELINES
    ),

    "defect_baseline_count": len(
        DEFECT_BASELINES
    ),

    "error_estimator_variant_count": len(
        FEATURE_SETS
    ),

    "text_control_feature_count": len(
        TEXT_FEATURES
    ),

    "binary_linguistic_feature_count": len(
        BINARY_TEXT_FEATURES
    ),

    "historical_feature_reconciliation": True,

    "classification_target_dimensions": len(
        TARGET_COLUMNS
    ),

    "primary_defect_candidate": "non_conformance",

    "primary_incremental_comparison": [
        "E03",
        "E04"
    ],

    "primary_defect_training_population": "primary",

    "expanded_defect_population_status": (
        "SENSITIVITY_ONLY_CANDIDATE"
    ),

    "base_model_configurations": (
        CONFIGURATION_POLICY
    ),

    "error_estimator_configuration": META_CONFIG,

    "single_seed_transformer_job_budget": (
        transformer_jobs
    ),

    "single_seed_total_pipeline_job_budget": (
        total_jobs
    ),

    "baseline_specification_constructed": True,
    "control_features_constructed": True,
    "operational_feature_allowlist_validated": True,

    "model_configurations_finalized": False,
    "hardware_feasibility_verified": False,
    "checkpoint_revision_verified": False,

    "evaluation_metrics_finalized": False,
    "hierarchical_loss_finalized": False,
    "calibration_policy_finalized": False,

    "binary_polarities_approved": annotation[
        "all_binary_polarities_approved"
    ],

    "annotation_version_policy_finalized": annotation[
        "annotation_version_policy_finalized"
    ],

    "actual_oof_predictions_generated": False,
    "experimental_protocol_finalized": False,
    "dataset_frozen": False,

    "models_downloaded": False,
    "model_training_performed": False,
    "modeling_approved": False,

    "source_records_removed": 0,
    "labels_modified": 0,

    "exported_artifacts": [
        {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]
}

manifest_path = (
    VALIDATED_DIR /
    "07_baseline_control_feature_manifest.json"
)

save_json(
    manifest_path,
    manifest
)

# ============================================================
# 20. FINAL SUMMARY
# ============================================================

log("\n" + "=" * 80)
log("07 | FINAL BASELINE AND CONTROL FEATURE SUMMARY")
log("=" * 80)

log(
    f"Classification baselines : "
    f"{len(CLASSIFICATION_BASELINES)}"
)

log(
    f"Defect baselines         : "
    f"{len(DEFECT_BASELINES)}"
)

log(
    f"Error estimator variants : "
    f"{len(FEATURE_SETS)}"
)

log(
    f"Text control features    : "
    f"{len(TEXT_FEATURES)}"
)

log(
    f"Feature reconciliation   : "
    f"{len(feature_checks)}/29 PASS"
)

log(f"Primary defect           : Non-conformance")
log(f"Primary comparison       : E03 vs E04")
log(f"Transformer job budget   : {transformer_jobs}")
log(f"Total pipeline jobs      : {total_jobs}")

log("\nERROR ESTIMATOR FEATURE DIMENSIONS")

log(
    pd.DataFrame(estimator_register)[
        [
            "estimator_id",
            "role",
            "feature_count",
            "operational_model"
        ]
    ].to_string(index=False)
)

log("\nRESEARCH STATUS")

log("Baseline specification       : COMPLETED")
log("Text control construction    : COMPLETED")
log("Feature reconciliation       : PASS")
log("Operational feature allowlist: PASS")
log("Gold annotation isolation    : PASS")
log("Model configuration approval : PENDING")
log("Hardware feasibility         : PENDING")
log("Evaluation metrics           : PENDING")
log("Hierarchical loss            : PENDING")
log("Binary polarity approval     : PENDING")
log("Dataset freeze               : PENDING")
log("Modeling approval            : PENDING")
log("Model downloads              : NO")
log("Model training               : NO")
log("Records removed              : 0")
log("Labels modified              : 0")

log("\nMETHODOLOGICAL RESTRICTIONS")

log(
    "Fixed linguistic features are not "
    "independent evidence of defect correctness."
)

log(
    "The selected feature sets remain provisional "
    "because Phase 2 examined the complete dataset."
)

log(
    "The primary population defines a conditional "
    "product-quality classification task."
)

log(
    "No configuration may be selected using "
    "outer test performance."
)

log(
    "The transformer budget is an upper planning "
    "scenario, not an approved execution commitment."
)

log("\nSAVED OUTPUTS")
log("-" * 80)

for path in SAVED:

    log(str(path.relative_to(ROOT)))

report_path = (
    REPORT_DIR /
    "07_baseline_control_feature_specification_report.txt"
)

log(str(report_path.relative_to(ROOT)))

log("\n" + "=" * 80)
log("07 | BASELINE AND CONTROL SPECIFICATION COMPLETED")
log("=" * 80)

report_path.write_text(
    "\n".join(REPORT) + "\n",
    encoding="utf-8"
)
