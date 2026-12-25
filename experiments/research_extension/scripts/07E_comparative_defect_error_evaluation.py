from pathlib import Path
from datetime import datetime, timezone

import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
import joblib

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path.cwd()

WORK = ROOT / "experiments/research_extension"

BASE = ROOT / "experiments/baselines"

ERROR = ROOT / "experiments/error_prediction"

INDEPENDENT = ROOT / "experiments/independent_evaluation"

FROZEN = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

V = WORK / "outputs/validated"

TABLES = WORK / "outputs/tables"

FIGURES = WORK / "outputs/figures"

PREDICTIONS = (
    WORK / "outputs/predictions/downstream/contextual"
)

TRADITIONAL = [
    "B02",
    "R-B01",
    "R-B02",
    "R-B03"
]

CONTEXTUAL = [
    "X06_U05",
    "X06_B05",
    "X06_UT",
    "X06_BT"
]

CONFIGURATIONS = TRADITIONAL + CONTEXTUAL

ESTIMATORS = ["E03", "E04"]

FOLDS = [1, 2, 3]

EXPECTED_TEST = {
    1: 562,
    2: 507,
    3: 657
}

META = [
    "requirementID",
    "projectID",
    "leakage_group",
    "outer_fold"
]

OUTCOME = "child_exact_set_error"

DEFECT = "predicted_non_conformance_probability"

N_BOOTSTRAP = 10000

SEED = 2026

MIN_VALID = 0.95

TOLERANCE = 1e-12

CHECKS = []

SOURCES = {}

SAVED = []

START = time.perf_counter()


# ============================================================
# 2. CHECKSUM ANCHORS
# ============================================================

ANCHORS = {

    V / "07D_contextual_error_estimator_training_lock.json":

        "a39b7a59bab883191ab3f6d0dc3f0c04"
        "fb784a4ab324d27aa2d5b3297403b74d",

    V / "07D_contextual_error_estimator_training_manifest.json":

        "47c445e2d8980089c9a65d50711280e"
        "372c4c640ea8831eac4e44088d4de87f2",

    V / "07C_contextual_operational_features_manifest.json":

        "c3acfca1a929a27d36448ce139e2ac13"
        "5b1a65a59e40d1e0b8f577f7b86c2e80",

    V / "06D_contextual_prediction_lock.json":

        "d5f200cc7930fd40deebf6f87914460b"
        "5cde909880380c320d1391c33dec71de",

    V / "06D_heldout_contextual_inference_manifest.json":

        "d2f08b7484f063eb9e84e169b22abee24"
        "5ee2902a7dfacce1f5adfc55a9cbeb5",

    V / "07A_traditional_error_prediction_lock.json":

        "6e60c5c269a8f27012391bf105ad3f35"
        "d5a03cef3c7071cf9edc9f24c910e6e8",

    V / "07A_traditional_downstream_manifest.json":

        "07cf8ad2850cf93109aefbaf22143b18"
        "45c0387dcf5032b921e50b3f330605c9",

    V / "06E_comparative_classification_manifest.json":

        "68498f6f3a384c77b580dd7981da3189e"
        "9648fb751202eb0347795867f71b4ce",

    INDEPENDENT / "outputs/validated/"
    "phase10_outer_test_outcome_manifest.json":

        "8d3c22852df6bc20e9a4c7aa4f54bd84"
        "c3a67024c0df1364170f166d4a557f61"
}


# ============================================================
# 3. UTILITIES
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


def register(path):

    path = Path(path).resolve()

    check(
        f"Source exists: {relative(path)}",

        path.is_file()
    )

    SOURCES[relative(path)] = sha256(path)

    return path


def read_json(path):

    return json.loads(
        Path(path).read_text()
    )


def read_csv(path, **kwargs):

    return pd.read_csv(

        path,

        dtype={

            "requirementID": str,

            "projectID": str,

            "leakage_group": str
        },

        **kwargs
    )


def inventory_from(document):

    inventory = {}

    def add(path, digest):

        path = Path(path).resolve()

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

    path = Path(path).resolve()

    digests = {

        inventory[path]

        for inventory in inventories

        if path in inventory
    }

    check(
        f"Unique registered checksum: {relative(path)}",

        len(digests) == 1
    )

    register(path)

    check(
        f"Artifact integrity: {relative(path)}",

        SOURCES[relative(path)] == next(iter(digests))
    )

    return path


def save_csv(path, frame):

    frame.to_csv(

        path,

        index=False,

        mode="x"
    )

    SAVED.append(path)


def save_json(path, document):

    with path.open("x") as handle:

        json.dump(document, handle, indent=2)

        handle.write("\n")

    SAVED.append(path)


def save_figure(fig, name):

    for extension in ["png", "pdf"]:

        path = FIGURES / f"{name}.{extension}"

        with path.open("xb") as handle:

            fig.savefig(

                handle,

                format=extension,

                dpi=300,

                bbox_inches="tight"
            )

        SAVED.append(path)

    plt.close(fig)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("07E | COMPARATIVE DEFECT-INFORMED ERROR EVALUATION")
print("=" * 72)


# ============================================================
# 4. OUTPUT PROTECTION AND PROVENANCE
# ============================================================

for directory in [

    V,

    TABLES,

    FIGURES,

    PREDICTIONS
]:

    directory.mkdir(

        parents=True,

        exist_ok=True
    )

    check(
        f"No previous 07E outputs: {directory.name}",

        not any(directory.rglob("07E_*"))
    )

documents = {}

inventories = {}

for path, expected in ANCHORS.items():

    register(path)

    check(
        f"Original manifest checksum: {path.name}",

        SOURCES[relative(path)] == expected
    )

    document = read_json(path)

    documents[path.name] = document

    inventories[path.name] = inventory_from(document)

training_lock = documents[
    "07D_contextual_error_estimator_training_lock.json"
]

check(
    "Contextual error estimators locked",

    training_lock["status"]

    == "CONTEXTUAL_ERROR_ESTIMATORS_LOCKED"
)

check(
    "24 contextual downstream models",

    training_lock["serialized_models"] == 24
)

check(
    "Development-only downstream model training",

    training_lock["training_scope"]

    == "DEVELOPMENT_OOF_ONLY"

    and training_lock["outer_test_used_for_training"]

    is False
)

model_inventory = inventories[
    "07D_contextual_error_estimator_training_lock.json"
]

model_manifest = inventories[
    "07D_contextual_error_estimator_training_manifest.json"
]

contextual_inventory = inventories[
    "06D_contextual_prediction_lock.json"
]

traditional_inventory = inventories[
    "07A_traditional_downstream_manifest.json"
]

outcome_inventory = inventories[
    "phase10_outer_test_outcome_manifest.json"
]

all_inventories = list(
    inventories.values()
)

print("\nContextual error model lock: PASS")
print("Contextual classification prediction lock: PASS")
print("Traditional downstream provenance: PASS")


# ============================================================
# 5. ORIGINAL OPERATIONAL UTILITIES
# ============================================================

historical_utilities = {

    (
        BASE / "scripts/dshc_operational_features.py"
    ).resolve():

        "64c8197e8f7ece7c2db6944dac588720"
        "f0710dbefffb2237916333bb4a8dd116",

    (
        BASE / "scripts/dshc_canonical_features.py"
    ).resolve():

        "2d3b6af67cafe9540a77534bf2e5f08"
        "f443b40c382c75580b28fd376f496f10d",

    (
        ERROR / "scripts/dshc_error_estimator.py"
    ).resolve():

        "aae193a91d3b2dcaa3be79b2a9865fec"
        "758e57af7a288d76139cb9b2dc70fd4d"
}

for path in historical_utilities:

    verified_source(

        path,

        all_inventories + [historical_utilities]
    )

sys.path.insert(
    0,
    str(BASE / "scripts")
)

sys.path.insert(
    0,
    str(ERROR / "scripts")
)

import dshc_operational_features as operational

from dshc_canonical_features import canonicalize

from dshc_error_estimator import ErrorEstimator


# ============================================================
# 6. FROZEN TAXONOMY AND LINGUISTIC INPUTS
# ============================================================

def frozen_file(name):

    matches = list(

        FROZEN.rglob(name)
    )

    check(
        f"Unique frozen artifact: {name}",

        len(matches) == 1
    )

    return verified_source(

        matches[0],

        all_inventories
    )


taxonomy = read_json(

    frozen_file(
        "03_hierarchical_taxonomy.json"
    )
)

TARGETS = (

    taxonomy["parent_target_columns"]

    + taxonomy["child_target_columns"]
)

definition = read_json(

    frozen_file(
        "07_text_feature_definition.json"
    )
)

LINGUISTIC = definition[
    "feature_columns"
]

check(
    "Original operational input dimensions",

    len(TARGETS) == 49

    and len(LINGUISTIC) == 29
)

linguistic = read_csv(

    frozen_file(
        "07_primary_text_control_features.csv"
    ),

    usecols=[

        "requirementID",

        *LINGUISTIC
    ]
)

check(
    "Original linguistic IDs unique",

    linguistic["requirementID"].is_unique
)

linguistic = linguistic.set_index(
    "requirementID"
)

PROB = [

    f"prob__{label}"

    for label in TARGETS
]

PRED = [

    f"pred__{label}"

    for label in TARGETS
]

TRAINABLE = [

    f"trainable__{label}"

    for label in TARGETS
]

PREVALENCE = [

    f"prevalence__{label}"

    for label in TARGETS
]

GOLD = [

    f"gold__{label}"

    for label in TARGETS
]


# ============================================================
# 7. LOAD AND VERIFY CONTEXTUAL ESTIMATORS
# ============================================================

model_registry = read_csv(

    verified_source(

        TABLES / "07D_contextual_error_model_register.csv",

        [

            model_inventory,

            model_manifest
        ]
    )
)

check(
    "24 registered contextual error models",

    len(model_registry) == 24
)


def load_model(configuration, fold, estimator):

    row = model_registry.loc[

        model_registry["configuration"].eq(configuration)

        & model_registry["outer_fold"].eq(fold)

        & model_registry["estimator"].eq(estimator)
    ]

    check(
        "Unique contextual error model registration",

        len(row) == 1
    )

    row = row.iloc[0]

    path = verified_source(

        row["model_path"],

        [

            model_inventory,

            model_manifest
        ]
    )

    check(
        "Registered model checksum",

        sha256(path) == row["model_sha256"]
    )

    model = joblib.load(path)

    check(
        "Original error estimator interface",

        isinstance(model, ErrorEstimator)

        and model.estimator_id == estimator

        and model.outer_fold == fold

        and model.fitted

        and not model.oracle_only
    )

    check(
        "Expected error estimator feature count",

        len(model.feature_columns)

        == (155 if estimator == "E03" else 156)
    )

    check(
        "Binary error class ordering",

        list(model.model.classes_) == [0, 1]
    )

    return model


def reconstruct(frame, language, defects, models):

    thresholds = frame[
        "classification_threshold"
    ].unique()

    check(
        "One locked classification threshold",

        len(thresholds) == 1
    )

    threshold = float(thresholds[0])

    probability = frame[PROB].to_numpy(dtype=float)

    prediction = frame[PRED].to_numpy(dtype=int)

    trainable = frame[TRAINABLE].to_numpy(dtype=bool)

    prevalence = frame[PREVALENCE].to_numpy(dtype=float)

    check(
        "Locked classification prediction reproduction",

        np.array_equal(

            prediction,

            (probability >= threshold).astype(int)
        )
    )

    previous_threshold = operational.THRESHOLD

    try:

        operational.THRESHOLD = threshold

        raw = operational.build_features(

            probabilities=probability,

            trainable=trainable,

            prevalence=prevalence,

            linguistic=language,

            defect_probability=defects,

            target_names=TARGETS,

            linguistic_names=LINGUISTIC,

            parent_count=9
        )

    finally:

        operational.THRESHOLD = previous_threshold

    features = {

        estimator: canonicalize(

            raw[estimator],

            models[estimator].feature_columns
        )

        for estimator in ESTIMATORS
    }

    check(
        "Matched conventional features",

        features["E03"].equals(

            features["E04"][
                models["E03"].feature_columns
            ]
        )
    )

    check(
        "Defect feature reproduced",

        np.allclose(

            features["E04"][DEFECT].to_numpy(),

            defects,

            atol=TOLERANCE,

            rtol=0
        )
    )

    return features


def infer(model, features, fold):

    check(
        "Estimator inference fold verified",

        model.outer_fold == fold
    )

    check(
        "Canonical feature order",

        list(features.columns)

        == model.feature_columns
    )

    x = features.to_numpy(dtype=float)

    check(
        "Finite operational input matrix",

        np.isfinite(x).all()
    )

    # Original fitted components are reused without
    # altering the ErrorEstimator role restrictions.

    z = model.scaler.transform(x)

    probability = model.model.predict_proba(z)[:, 1]

    check(
        "Valid contextual error probabilities",

        np.isfinite(probability).all()

        and (
            (probability >= 0)

            & (probability <= 1)
        ).all()
    )

    return probability


# ============================================================
# 8. HELD-OUT CONTEXTUAL DOWNSTREAM INFERENCE
# ============================================================

inference_profiles = []

prediction_files = []

classifier_files = {}

models_reused = 0

for fold in FOLDS:

    original = read_csv(

        verified_source(

            INDEPENDENT / "outputs/predictions/locked"

            / f"test_outer_{fold:02d}_predictions.csv",

            [traditional_inventory]
        ),

        usecols=META + [

            "role",

            "D02_probability"
        ]
    ).sort_values(

        "requirementID"

    ).reset_index(drop=True)

    check(
        "Original held-out fold identities",

        len(original) == EXPECTED_TEST[fold]

        and original["requirementID"].is_unique

        and original["role"].eq("test").all()

        and original["outer_fold"].eq(fold).all()
    )

    classifier_path = verified_source(

        WORK / "outputs/predictions/contextual"

        / f"06D_contextual_predictions_outer_{fold:02d}.csv",

        [contextual_inventory]
    )

    classifier_files[fold] = classifier_path

    predictions = read_csv(classifier_path)

    check(
        "Four complete contextual configurations",

        len(predictions) == EXPECTED_TEST[fold] * 4

        and set(predictions["configuration"])

        == set(CONTEXTUAL)
    )

    check(
        "No gold columns in contextual prediction artifact",

        not any(

            name.startswith("gold__")

            for name in predictions.columns
        )
    )

    language = linguistic.loc[

        original["requirementID"].tolist(),

        LINGUISTIC

    ].to_numpy(dtype=float)

    defects = original[

        "D02_probability"

    ].to_numpy(dtype=float)

    fold_frames = []

    for configuration in CONTEXTUAL:

        frame = predictions.loc[

            predictions["configuration"].eq(
                configuration
            )

        ].sort_values(

            "requirementID"

        ).reset_index(drop=True)

        check(
            "Exact contextual prediction identities",

            frame[META].equals(original[META])

            and frame["role"].eq("test").all()
        )

        models = {

            estimator: load_model(

                configuration,

                fold,

                estimator
            )

            for estimator in ESTIMATORS
        }

        models_reused += 2

        check(
            "Matched E03/E04 schemas",

            models["E03"].feature_columns

            == models["E04"].feature_columns[:-1]

            and models["E04"].feature_columns[-1]

            == DEFECT
        )

        for attribute in [

            "mean_",

            "scale_",

            "var_"
        ]:

            check(
                f"Matched scaling: {attribute}",

                np.allclose(

                    getattr(
                        models["E03"].scaler,
                        attribute
                    ),

                    getattr(
                        models["E04"].scaler,
                        attribute
                    )[:-1],

                    atol=TOLERANCE,

                    rtol=0
                )
            )

        features = reconstruct(

            frame,

            language,

            defects,

            models
        )

        output = frame[META].copy()

        output["role"] = "test"

        output["configuration"] = configuration

        output["classification_threshold"] = frame[
            "classification_threshold"
        ]

        output["D02_probability"] = defects

        output["empty_child_prediction"] = (

            frame[PRED].to_numpy(dtype=int)[:, 9:]

            .sum(axis=1) == 0
        )

        output["analysis_role"] = "EXPLORATORY"

        for estimator in ESTIMATORS:

            p = infer(

                models[estimator],

                features[estimator],

                fold
            )

            output[
                f"{estimator}_probability"
            ] = p

            inference_profiles.append({

                "configuration": configuration,

                "outer_fold": fold,

                "estimator": estimator,

                "records": len(output),

                "features": features[estimator].shape[1],

                "mean_error_probability": float(p.mean())
            })

        fold_frames.append(output)

        print(

            f"Fold {fold} / {configuration} | "

            f"Records={len(output)} | PASS"
        )

    combined = pd.concat(

        fold_frames,

        ignore_index=True
    )

    check(
        "Complete fold downstream predictions",

        len(combined) == EXPECTED_TEST[fold] * 4
    )

    path = PREDICTIONS / (

        f"07E_contextual_error_predictions_outer_{fold:02d}.csv"
    )

    save_csv(path, combined)

    prediction_files.append(path)

check(
    "24 contextual estimators reused",

    models_reused == 24
)


# ============================================================
# 9. LOCK CONTEXTUAL ERROR SCORES
# ============================================================

prediction_artifacts = [

    {

        "path": relative(path),

        "sha256": sha256(path)
    }

    for path in prediction_files
]

lock_path = (

    V / "07E_contextual_error_prediction_lock.json"
)

save_json(

    lock_path,

    {

        "research_name": "DSHC",

        "phase": 11,

        "script": "07E",

        "status": "CONTEXTUAL_ERROR_PREDICTIONS_LOCKED",

        "analysis_role": "EXPLORATORY",

        "heldout_requirements": 1726,

        "contextual_configurations": 4,

        "models_reused": 24,

        "prediction_records": 6904,

        "error_probability_scores": 13808,

        "gold_outcomes_loaded": False,

        "additional_model_training": False,

        "exported_artifacts": prediction_artifacts
    }
)

lock_hash = sha256(lock_path)

print("\nContextual error predictions: LOCKED")
print("Gold outcomes loaded before lock: NO")


# ============================================================
# 10. HELD-OUT OUTCOME ALIGNMENT
# ============================================================

evaluated_contextual = []

for fold, item in zip(FOLDS, prediction_artifacts):

    path = Path(item["path"])

    check(
        "Persistent contextual error score integrity",

        sha256(path) == item["sha256"]
    )

    scores = read_csv(path)

    original_gold = read_csv(

        verified_source(

            INDEPENDENT / "outputs/validated/outer_test"

            / f"test_outer_{fold:02d}_evaluation_supervision.csv",

            [

                outcome_inventory,

                traditional_inventory
            ]
        ),

        usecols=META + GOLD
    )

    classifier_predictions = read_csv(

        classifier_files[fold],

        usecols=META + [

            "configuration"

        ] + PRED
    )

    for configuration in CONTEXTUAL:

        frame = scores.loc[

            scores["configuration"].eq(configuration)

        ].reset_index(drop=True)

        ids = frame[
            "requirementID"
        ].tolist()

        gold = original_gold.set_index(

            "requirementID"

        ).loc[ids].reset_index()

        classified = classifier_predictions.loc[

            classifier_predictions[
                "configuration"
            ].eq(configuration)

        ].set_index(

            "requirementID"

        ).loc[ids].reset_index()

        check(
            "Gold and classification identities aligned",

            frame[META].equals(gold[META])

            and frame[META].equals(classified[META])
        )

        y = gold[GOLD].to_numpy(dtype=int)[:, 9:]

        prediction = classified[PRED].to_numpy(dtype=int)[:, 9:]

        frame[OUTCOME] = (

            prediction != y

        ).any(axis=1).astype(int)

        check(
            "Empty prediction status reproduced",

            np.array_equal(

                frame["empty_child_prediction"].to_numpy(
                    dtype=bool
                ),

                prediction.sum(axis=1) == 0
            )
        )

        evaluated_contextual.append(frame)

contextual = pd.concat(

    evaluated_contextual,

    ignore_index=True
)

traditional = read_csv(

    verified_source(

        V / "07A_evaluated_error_predictions.csv",

        [traditional_inventory]
    )
)

check(
    "Original traditional evaluation records",

    len(traditional) == 6904
)

check(
    "Contextual evaluation records",

    len(contextual) == 6904
)

evaluated = pd.concat(

    [

        traditional,

        contextual
    ],

    ignore_index=True
)

check(
    "Complete comparative evaluation population",

    len(evaluated) == 13808

    and set(evaluated["configuration"])

    == set(CONFIGURATIONS)
)

reference_ids = evaluated.loc[

    evaluated["configuration"].eq("B02"),

    META

].sort_values(

    ["outer_fold", "requirementID"]

).reset_index(drop=True)

for configuration in CONFIGURATIONS:

    own = evaluated.loc[

        evaluated["configuration"].eq(configuration),

        META

    ].sort_values(

        ["outer_fold", "requirementID"]

    ).reset_index(drop=True)

    check(
        "All configurations evaluated on identical records",

        own.equals(reference_ids)
    )

print("\nEight-configuration outcome alignment: PASS")


# ============================================================
# 11. ERROR DETECTION METRICS
# ============================================================

def error_metrics(y, p):

    y = np.asarray(y, dtype=int)

    p = np.asarray(p, dtype=float)

    estimable = len(np.unique(y)) == 2

    return {

        "records": len(y),

        "error_records": int(y.sum()),

        "error_prevalence":

            float(y.mean()) if len(y) else np.nan,

        "average_precision":

            float(average_precision_score(y, p))

            if estimable else np.nan,

        "auroc":

            float(roc_auc_score(y, p))

            if estimable else np.nan,

        "brier_score":

            float(brier_score_loss(y, p))

            if len(y) else np.nan,

        "log_loss":

            float(log_loss(y, p, labels=[0, 1]))

            if len(y) else np.nan,

        "estimable": estimable
    }


performance = []

comparisons = []

scoped_data = {}

for configuration in CONFIGURATIONS:

    own = evaluated.loc[

        evaluated["configuration"].eq(configuration)
    ]

    scopes = {

        "POOLED": own,

        "NONEMPTY": own.loc[
            ~own["empty_child_prediction"]
        ],

        "EMPTY": own.loc[
            own["empty_child_prediction"]
        ]
    }

    for fold in FOLDS:

        scopes[f"FOLD_{fold}"] = own.loc[

            own["outer_fold"].eq(fold)
        ]

    for scope, subset in scopes.items():

        scoped_data[
            (configuration, scope)
        ] = subset

        pair = {}

        for estimator in ESTIMATORS:

            result = error_metrics(

                subset[OUTCOME],

                subset[f"{estimator}_probability"]
            )

            pair[estimator] = result

            performance.append({

                "configuration": configuration,

                "scope": scope,

                "estimator": estimator,

                **result
            })

        comparisons.append({

            "configuration": configuration,

            "scope": scope,

            "records": len(subset),

            "error_prevalence": pair["E03"][
                "error_prevalence"
            ],

            "E03_AP": pair["E03"]["average_precision"],

            "E04_AP": pair["E04"]["average_precision"],

            "AP_gain": (

                pair["E04"]["average_precision"]

                - pair["E03"]["average_precision"]
            ),

            "AUROC_gain": (

                pair["E04"]["auroc"]

                - pair["E03"]["auroc"]
            ),

            "Brier_reduction": (

                pair["E03"]["brier_score"]

                - pair["E04"]["brier_score"]
            ),

            "log_loss_reduction": (

                pair["E03"]["log_loss"]

                - pair["E04"]["log_loss"]
            ),

            "mean_absolute_score_change": float(

                np.abs(

                    subset["E03_probability"]

                    - subset["E04_probability"]

                ).mean()
            )
        })

performance = pd.DataFrame(performance)

comparisons = pd.DataFrame(comparisons)


# ============================================================
# 12. TRADITIONAL RESULT REPRODUCTION
# ============================================================

historical = read_csv(

    verified_source(

        TABLES / "07A_matched_error_comparisons.csv",

        [traditional_inventory]
    )
)

current = comparisons.loc[

    comparisons["configuration"].isin(TRADITIONAL)
]

merged = historical.merge(

    current,

    on=["configuration", "scope"],

    suffixes=("_original", "_current"),

    validate="one_to_one"
)

check(
    "All 24 traditional comparison profiles reproduced",

    len(merged) == 24
)

for metric in [

    "E03_AP",

    "E04_AP",

    "AP_gain",

    "AUROC_gain",

    "Brier_reduction"
]:

    check(
        f"Traditional metric reproduction: {metric}",

        np.allclose(

            merged[f"{metric}_original"],

            merged[f"{metric}_current"],

            atol=TOLERANCE,

            rtol=0,

            equal_nan=True
        )
    )

print("Traditional downstream performance reproduction: PASS")


# ============================================================
# 13. PAIRED CLUSTER BOOTSTRAP
# ============================================================

clusters = reference_ids[[

    "outer_fold",

    "leakage_group"

]].drop_duplicates().sort_values([

    "outer_fold",

    "leakage_group"

]).reset_index(drop=True)

check(
    "Original leakage component count",

    len(clusters) == 75
)

cluster_lookup = {

    (int(row.outer_fold), row.leakage_group): i

    for i, row in enumerate(

        clusters.itertuples(index=False)
    )
}

rng = np.random.default_rng(SEED)

weights = np.zeros(

    (N_BOOTSTRAP, len(clusters)),

    dtype=np.int16
)

for fold in FOLDS:

    indices = np.flatnonzero(

        clusters["outer_fold"].to_numpy() == fold
    )

    weights[:, indices] = rng.multinomial(

        len(indices),

        np.full(

            len(indices),

            1.0 / len(indices)
        ),

        size=N_BOOTSTRAP
    )


def bootstrap_ap(y, probability, groups):

    y = np.asarray(y, dtype=float)

    probability = np.asarray(
        probability,
        dtype=float
    )

    groups = np.asarray(groups, dtype=int)

    if len(y) == 0:

        return np.full(
            N_BOOTSTRAP,
            np.nan
        )

    order = np.argsort(

        -probability,

        kind="stable"
    )

    y = y[order]

    probability = probability[order]

    groups = groups[order]

    endpoints = np.r_[

        np.flatnonzero(

            probability[:-1] != probability[1:]
        ),

        len(probability) - 1
    ]

    result = np.full(

        N_BOOTSTRAP,

        np.nan
    )

    for start in range(

        0,

        N_BOOTSTRAP,

        200
    ):

        stop = min(

            start + 200,

            N_BOOTSTRAP
        )

        w = weights[
            start:stop
        ][:, groups].astype(float)

        positive = w * y[None, :]

        total_positive = positive.sum(axis=1)

        total_weight = w.sum(axis=1)

        tp = np.cumsum(

            positive,

            axis=1

        )[:, endpoints]

        retained = np.cumsum(

            w,

            axis=1

        )[:, endpoints]

        precision = np.divide(

            tp,

            retained,

            out=np.zeros_like(tp),

            where=retained > 0
        )

        increments = np.diff(

            tp,

            axis=1,

            prepend=0
        )

        numerator = (

            increments * precision

        ).sum(axis=1)

        valid = (

            (total_positive > 0)

            & (total_weight > total_positive)
        )

        chunk = np.full(

            stop - start,

            np.nan
        )

        chunk[valid] = (

            numerator[valid]

            / total_positive[valid]
        )

        result[start:stop] = chunk

    return result


bootstrap_profiles = []

bootstrap_cache = {}


def interval_profile(distribution):

    valid = distribution[

        np.isfinite(distribution)
    ]

    fraction = len(valid) / N_BOOTSTRAP

    if fraction >= MIN_VALID:

        lower, upper = np.quantile(

            valid,

            [0.025, 0.975]
        )

    else:

        lower = upper = np.nan

    return {

        "ci95_lower": float(lower),

        "ci95_upper": float(upper),

        "requested_replicates": N_BOOTSTRAP,

        "valid_replicates": len(valid),

        "undefined_replicates":

            N_BOOTSTRAP - len(valid),

        "valid_fraction": fraction,

        "interval_available": fraction >= MIN_VALID
    }


print("\nRunning paired exploratory cluster bootstrap")

for configuration in CONFIGURATIONS:

    for scope in ["POOLED", "NONEMPTY"]:

        subset = scoped_data[
            (configuration, scope)
        ]

        groups = np.asarray([

            cluster_lookup[(int(fold), group)]

            for fold, group in zip(

                subset["outer_fold"],

                subset["leakage_group"]
            )
        ])

        y = subset[OUTCOME].to_numpy(dtype=int)

        distribution = (

            bootstrap_ap(

                y,

                subset["E04_probability"].to_numpy(),

                groups
            )

            - bootstrap_ap(

                y,

                subset["E03_probability"].to_numpy(),

                groups
            )
        )

        bootstrap_cache[
            (configuration, scope)
        ] = distribution

        point = comparisons.loc[

            comparisons["configuration"].eq(configuration)

            & comparisons["scope"].eq(scope),

            "AP_gain"

        ].iloc[0]

        profile = {

            "configuration": configuration,

            "scope": scope,

            "point_estimate": float(point),

            **interval_profile(distribution),

            "analysis_role": "EXPLORATORY"
        }

        bootstrap_profiles.append(profile)

        print(

            f"{configuration} | {scope} | "

            f"Valid replicates={profile['valid_replicates']}"
        )

bootstrap_profiles = pd.DataFrame(

    bootstrap_profiles
)


# ============================================================
# 14. MATCHED REPRESENTATION DEFECT-INCREMENT COMPARISON
# ============================================================

representation_pairs = [

    ("B02", "X06_U05"),

    ("R-B01", "X06_B05"),

    ("R-B02", "X06_UT"),

    ("R-B03", "X06_BT")
]

representation_profiles = []

# Pooled population only, because nonempty subsets
# differ between classifier configurations.

for reference, comparison in representation_pairs:

    first = comparisons.loc[

        comparisons["configuration"].eq(reference)

        & comparisons["scope"].eq("POOLED")

    ].iloc[0]

    second = comparisons.loc[

        comparisons["configuration"].eq(comparison)

        & comparisons["scope"].eq("POOLED")

    ].iloc[0]

    distribution = (

        bootstrap_cache[(comparison, "POOLED")]

        - bootstrap_cache[(reference, "POOLED")]
    )

    representation_profiles.append({

        "traditional_configuration": reference,

        "contextual_configuration": comparison,

        "traditional_AP_gain": float(first["AP_gain"]),

        "contextual_AP_gain": float(second["AP_gain"]),

        "defect_increment_difference": float(

            second["AP_gain"] - first["AP_gain"]
        ),

        **interval_profile(distribution),

        "scope": "POOLED",

        "analysis_role": "EXPLORATORY"
    })

representation_profiles = pd.DataFrame(

    representation_profiles
)


# ============================================================
# 15. PUBLICATION FIGURES
# ============================================================

plt.rcParams.update({

    "font.family": "DejaVu Sans",

    "font.size": 10,

    "axes.spines.top": False,

    "axes.spines.right": False
})

fig, axes = plt.subplots(

    1, 2,

    figsize=(15, 6),

    sharey=True
)

x = np.arange(len(CONFIGURATIONS))

for axis, scope in zip(

    axes,

    ["POOLED", "NONEMPTY"]
):

    frame = comparisons.loc[

        comparisons["scope"].eq(scope)

    ].set_index("configuration").loc[CONFIGURATIONS]

    axis.barh(

        x - 0.18,

        frame["E03_AP"],

        height=0.36,

        color="#58738A",

        label="E03 control"
    )

    axis.barh(

        x + 0.18,

        frame["E04_AP"],

        height=0.36,

        color="#138A82",

        label="E04 defect-informed"
    )

    axis.scatter(

        frame["error_prevalence"],

        x,

        marker="|",

        color="#222222",

        s=100,

        label="Error prevalence"
    )

    axis.set_yticks(

        x,

        CONFIGURATIONS
    )

    axis.set_xlim(0, 1.05)

    axis.set_xlabel("Average precision")

    axis.set_title(scope)

    axis.grid(

        axis="x",

        alpha=0.2
    )

axes[0].invert_yaxis()

axes[1].legend(frameon=False)

fig.tight_layout()

save_figure(

    fig,

    "07E_01_comparative_error_detection"
)

fig, axes = plt.subplots(

    1, 2,

    figsize=(14, 6),

    sharey=True
)

for axis, scope in zip(

    axes,

    ["POOLED", "NONEMPTY"]
):

    frame = bootstrap_profiles.loc[

        bootstrap_profiles["scope"].eq(scope)

    ].set_index("configuration").loc[CONFIGURATIONS]

    for i, (configuration, row) in enumerate(

        frame.iterrows()
    ):

        color = (

            "#58738A"

            if configuration in TRADITIONAL

            else "#138A82"
        )

        if row["interval_available"]:

            axis.hlines(

                i,

                row["ci95_lower"],

                row["ci95_upper"],

                color=color,

                linewidth=2
            )

            axis.scatter(

                row["point_estimate"],

                i,

                color=color,

                s=45,

                zorder=3
            )

    axis.axvline(

        0,

        color="#777777",

        linestyle="--"
    )

    axis.set_yticks(

        x,

        CONFIGURATIONS
    )

    axis.set_title(scope)

    axis.set_xlabel("E04 minus E03 AP")

    axis.grid(

        axis="x",

        alpha=0.2
    )

axes[0].invert_yaxis()

fig.tight_layout()

save_figure(

    fig,

    "07E_02_defect_increment_forest"
)


# ============================================================
# 16. EXPORT RESULTS
# ============================================================

exports = {

    TABLES / "07E_contextual_error_inference_profiles.csv":

        pd.DataFrame(inference_profiles),

    TABLES / "07E_comparative_error_performance.csv":

        performance,

    TABLES / "07E_matched_error_comparisons.csv":

        comparisons,

    TABLES / "07E_paired_defect_bootstrap.csv":

        bootstrap_profiles,

    TABLES / "07E_representation_defect_increment.csv":

        representation_profiles,

    V / "07E_evaluated_contextual_error_predictions.csv":

        contextual,

    V / "07E_evaluated_comparative_error_predictions.csv":

        evaluated
}

for path, frame in exports.items():

    save_csv(path, frame)

check(
    "Prediction lock preserved after evaluation",

    sha256(lock_path) == lock_hash
)

for name, digest in SOURCES.items():

    check(
        f"Original source preserved: {name}",

        sha256(Path(name).resolve()) == digest
    )

check(
    "96 comparative performance profiles",

    len(performance) == 96
)

check(
    "48 matched comparison profiles",

    len(comparisons) == 48
)

check(
    "16 paired defect bootstrap profiles",

    len(bootstrap_profiles) == 16
)

save_csv(

    V / "07E_validation_checks.csv",

    pd.DataFrame(CHECKS)
)

manifest_path = (

    V / "07E_comparative_defect_error_manifest.json"
)

manifest = {

    "research_name": "DSHC",

    "phase": 11,

    "script": "07E",

    "created_at": datetime.now(

        timezone.utc

    ).isoformat(),

    "analysis_role": "EXPLORATORY",

    "heldout_requirements": 1726,

    "classifier_configurations": 8,

    "traditional_error_models_reused_from_07A": 24,

    "contextual_error_models_executed": models_reused,

    "evaluated_prediction_records": len(evaluated),

    "total_error_probability_scores": len(evaluated) * 2,

    "performance_profiles": len(performance),

    "matched_comparison_profiles": len(comparisons),

    "bootstrap_profiles": len(bootstrap_profiles),

    "representation_comparison_profiles":

        len(representation_profiles),

    "bootstrap_replicates": N_BOOTSTRAP,

    "bootstrap_seed": SEED,

    "bootstrap_multiplicity_adjusted": False,

    "bootstrap_conditional_on_fitted_models": True,

    "prediction_lock_sha256": lock_hash,

    "traditional_results_reproduced": True,

    "gold_operational_inputs": False,

    "additional_model_training": False,

    "primary_classifier_changed": False,

    "primary_hypotheses_revised": False,

    "original_phase10_preserved": True,

    "frozen_artifacts_modified": False,

    "validation_checks": len(CHECKS),

    "failed_validation_checks": 0,

    "execution_seconds": time.perf_counter() - START,

    "source_artifacts": SOURCES,

    "exported_artifacts": [

        {

            "path": relative(path),

            "sha256": sha256(path)
        }

        for path in SAVED
    ]
}

save_json(manifest_path, manifest)


# ============================================================
# 17. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("07E | FINAL COMPARATIVE DEFECT ERROR SUMMARY")
print("=" * 72)

print("Classifier configurations       : 8")
print("Held-out requirements           : 1726")
print("Traditional models reused       : 24")
print("Contextual models executed      : 24")
print(f"Evaluated prediction records   : {len(evaluated)}")
print(f"Error probability scores       : {len(evaluated) * 2}")
print(f"Performance profiles           : {len(performance)}")
print(f"Matched comparison profiles    : {len(comparisons)}")
print(f"Bootstrap profiles             : {len(bootstrap_profiles)}")
print(f"Bootstrap replicates           : {N_BOOTSTRAP}")
print("Publication figures             : 2")
print(f"Validation checks              : {len(CHECKS)}")
print("Failed validation checks        : 0")

print("\nPOOLED ERROR DETECTION")

print(

    comparisons.loc[

        comparisons["scope"].eq("POOLED")

    ].to_string(index=False)
)

print("\nNONEMPTY ERROR DETECTION")

print(

    comparisons.loc[

        comparisons["scope"].eq("NONEMPTY")

    ].to_string(index=False)
)

print("\nPAIRED EXPLORATORY DEFECT INCREMENTS")

print(

    bootstrap_profiles[[

        "configuration",

        "scope",

        "point_estimate",

        "ci95_lower",

        "ci95_upper",

        "valid_replicates"

    ]].to_string(index=False)
)

print("\nMATCHED REPRESENTATION DEFECT INCREMENTS")

print(

    representation_profiles.to_string(index=False)
)

print("\nRESEARCH STATUS")
print("Traditional error results        : REPRODUCED")
print("Contextual error inference       : COMPLETED")
print("Comparative defect evaluation    : COMPLETED")
print("Additional model training        : NO")
print("Selective hierarchical extension : PENDING")
print("Original Phase 10 conclusions    : PRESERVED")
print("Research role                    : EXPLORATORY")
print("Frozen artifacts modified        : NO")

print("\nPREDICTION LOCK CHECKSUM")

print(sha256(lock_path))

print("\nMANIFEST CHECKSUM")

print(sha256(manifest_path))

print("\n" + "=" * 72)
print("07E | COMPARATIVE DEFECT ERROR EVALUATION COMPLETED")
print("=" * 72)
