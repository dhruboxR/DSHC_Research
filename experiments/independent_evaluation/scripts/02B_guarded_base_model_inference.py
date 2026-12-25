import hashlib
import json
import sys

from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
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

CHECKS = []
SOURCES = {}
SAVED = []

EXPECTED_COUNTS = {
    1: 860,
    2: 934,
    3: 779
}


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
            lambda: handle.read(1048576), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def relative(path):
    return str(path.relative_to(ROOT))


def register(path):

    check(
        f"Source available: {path.name}",
        path.is_file()
    )

    SOURCES[relative(path)] = sha256(path)


def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=2) + "\n"
    )

    SAVED.append(path)


def save_csv(path, data):

    pd.DataFrame(data).to_csv(
        path, index=False
    )

    SAVED.append(path)


def rejected(function):

    try:
        function()

    except PermissionError:
        return True

    return False


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
print("02B | GUARDED BASE MODEL INFERENCE")
print("=" * 72)


# ----------------------------------------------------------
# 1. Frozen artifact and inherited contract verification
# ----------------------------------------------------------

release_path = (
    FROZEN / "DSHC_v1_release_manifest.json"
)

check(
    "Frozen release manifest unchanged",
    sha256(release_path) ==
    "a109f60d8e1aec0cf51440acf0724379"
    "ab0724a81796bf8dbb37790d8d81511b"
)

release = json.loads(release_path.read_text())

check(
    "Frozen artifact count",
    len(release["artifacts"]) == 422
)

frozen_hashes = {}

for item in release["artifacts"]:

    path = FROZEN / item["path"]

    check(
        f"Frozen checksum: {item['path']}",
        path.is_file()
        and sha256(path) == item["sha256"]
    )

    frozen_hashes[path] = item["sha256"]


contract_path = (
    CONFIG /
    "02A_reconciled_final_base_model_contract.json"
)

manifest_path = (
    VALIDATED /
    "02A_final_base_model_reconciliation_manifest.json"
)

register(contract_path)
register(manifest_path)

previous_manifest = json.loads(
    manifest_path.read_text()
)

registered_contracts = [
    item for item in previous_manifest["artifacts"]
    if item["path"] == relative(contract_path)
]

check(
    "Reconciled contract checksum verified",
    len(registered_contracts) == 1
    and registered_contracts[0]["sha256"]
    == sha256(contract_path)
)

contract = json.loads(contract_path.read_text())

check(
    "All six model artifacts verified",
    contract["verified_final_model_artifacts"] == 6
    and contract["final_model_provenance_verified"]
)

for key in [
    "additional_training_authorized",
    "independent_prediction_authorized",
    "reserved_calibration_access_authorized",
    "outer_test_access_authorized"
]:

    check(
        f"Protected authorization: {key}",
        contract[key] is False
    )


# ----------------------------------------------------------
# 2. Recover original model utilities
# ----------------------------------------------------------

for name in [
    "dshc_logistic_baseline.py",
    "dshc_defect_baselines.py",
    "dshc_training_preprocessing.py"
]:

    register(BASE / "scripts" / name)

sys.path.insert(
    0, str(BASE / "scripts")
)

from dshc_logistic_baseline import (
    LogisticClassificationBaseline
)

from dshc_defect_baselines import (
    DefectBaseline
)

from dshc_training_preprocessing import (
    restore_full_probabilities,
    threshold_probabilities,
    batch_context
)


# ----------------------------------------------------------
# 3. Recover hierarchical target ordering
# ----------------------------------------------------------

matches = list(
    FROZEN.rglob("03_hierarchical_taxonomy.json")
)

check(
    "Unique frozen taxonomy",
    len(matches) == 1
)

taxonomy = json.loads(matches[0].read_text())

target_columns = (
    taxonomy["parent_target_columns"]
    + taxonomy["child_target_columns"]
)

check(
    "Nine parent categories",
    len(taxonomy["parent_target_columns"]) == 9
)

check(
    "Forty child categories",
    len(taxonomy["child_target_columns"]) == 40
)

check(
    "Unique hierarchical target dimensions",
    len(target_columns) == 49
    and len(set(target_columns)) == 49
)


# ----------------------------------------------------------
# 4. Fixed synthetic requirements
# ----------------------------------------------------------

SYNTHETIC_TEXTS = (
    "The application shall display the user account.",
    "The system shall encrypt stored information.",
    "The service should respond within two seconds.",
    "The application shall generate and export a report."
)

N = len(SYNTHETIC_TEXTS)

metadata = pd.DataFrame({
    "requirementID": [
        f"synthetic_requirement_{i}"
        for i in range(N)
    ],
    "projectID": [
        f"synthetic_project_{i}"
        for i in range(N)
    ],
    "leakage_group": [
        f"synthetic_component_{i}"
        for i in range(N)
    ]
})


def synthetic_batch(fold, task, columns, role):

    return SimpleNamespace(
        metadata=metadata.copy(),
        text=pd.Series(SYNTHETIC_TEXTS),
        targets=pd.DataFrame(
            index=range(N),
            columns=columns
        ),
        linguistic_features=pd.DataFrame(
            index=range(N)
        ),
        population="primary",
        task=task,
        stage="outer",
        role=role,
        outer_fold=fold,
        crossfit_fold=None,
        tuning_fold=None,
        size=N
    )


# ----------------------------------------------------------
# 5. Synthetic-only numerical inference
# ----------------------------------------------------------

def synthetic_inference(model, model_id, role):

    if role != "synthetic":

        raise PermissionError(
            "Only fixed synthetic inference authorized."
        )

    if not model._fitted:
        raise RuntimeError("Model not fitted.")

    # No caller-supplied text or empirical data is accepted.

    if model_id == "B02":

        x = model.transformer.estimator.transform(
            list(SYNTHETIC_TEXTS)
        )

        active = np.flatnonzero(model.trainable)

        probabilities = np.empty(
            (N, len(active)),
            dtype=float
        )

        for column, j in enumerate(active):

            probabilities[:, column] = (
                model.models[int(j)]
                .predict_proba(x)[:, 1]
            )

        return restore_full_probabilities(
            probabilities,
            model.profile,
            N
        )

    if model_id == "D02":

        if model.estimator is None:

            return np.full(
                N,
                model.prevalence,
                dtype=float
            )

        x = model.transformer.estimator.transform(
            list(SYNTHETIC_TEXTS)
        )

        return model.estimator.predict_proba(x)[:, 1]

    raise ValueError("Unknown model identity.")


# ----------------------------------------------------------
# 6. Load only verified final models
# ----------------------------------------------------------

registry = contract["registered_models"]

check(
    "Exact final model register",
    len(registry) == 6
    and {
        (row["model_id"], int(row["outer_fold"]))
        for row in registry
    } == {
        (model_id, fold)
        for model_id in ["B02", "D02"]
        for fold in [1, 2, 3]
    }
)

profiles = []
guard_checks = []
fit_population_checks = []

for row in registry:

    model_id = row["model_id"]
    fold = int(row["outer_fold"])

    prefix = f"{model_id}/Fold {fold}"

    path = (ROOT / row["model_path"]).resolve()

    check(
        f"{prefix}: model path protected",
        path.is_relative_to(BASE.resolve())
    )

    check(
        f"{prefix}: verified model identity",
        row["status"] == "VERIFIED"
    )

    register(path)

    check(
        f"{prefix}: serialized checksum",
        sha256(path) == row["model_sha256"]
    )

    model = joblib.load(path)

    check(
        f"{prefix}: fitted model recovered",
        model._fitted
    )

    check(
        f"{prefix}: selected C",
        float(model.C) == float(row["selected_C"])
    )

    task = (
        "classification"
        if model_id == "B02"
        else "defect"
    )

    columns = (
        target_columns
        if model_id == "B02"
        else [
            "non_conformance",
            "non_singularity",
            "ambiguity_cue_present"
        ]
    )

    batch = synthetic_batch(
        fold, task, columns, "train"
    )

    check(
        f"{prefix}: final development context",
        model.context == batch_context(batch)
    )

    if model_id == "B02":

        check(
            f"{prefix}: original model class",
            isinstance(
                model,
                LogisticClassificationBaseline
            )
        )

        check(
            f"{prefix}: original target ordering",
            model.target_columns == target_columns
        )

        check(
            f"{prefix}: original threshold",
            model.threshold == 0.5
        )

        check(
            f"{prefix}: target profile",
            len(model.profile) == 49
            and model.profile["target"].tolist()
            == target_columns
        )

        check(
            f"{prefix}: target mask alignment",
            np.array_equal(
                model.trainable,
                model.profile["trainable"].to_numpy(
                    dtype=bool
                )
            )
        )

        check(
            f"{prefix}: trainable estimators",
            set(model.models)
            == set(np.flatnonzero(model.trainable))
        )

        check(
            f"{prefix}: final training size",
            len(model.transformer._fit_ids)
            == EXPECTED_COUNTS[fold]
        )

        estimators = list(model.models.values())

    else:

        check(
            f"{prefix}: original model class",
            isinstance(model, DefectBaseline)
        )

        check(
            f"{prefix}: defect target",
            model.model_id == "D02"
            and model.target == "non_conformance"
        )

        check(
            f"{prefix}: final training size",
            len(model.fit_metadata["requirementID"])
            == EXPECTED_COUNTS[fold]
        )

        check(
            f"{prefix}: fitted binary estimator",
            model.trainable and model.estimator is not None
        )

        check(
            f"{prefix}: original fit role",
            model.fit_role == "train"
        )

        estimators = [model.estimator]

    fit_population_checks.append({
        "model_id": model_id,
        "outer_fold": fold,
        "expected_training_records":
            EXPECTED_COUNTS[fold],
        "status": "VERIFIED"
    })

    transformer = model.transformer

    check(
        f"{prefix}: original TF-IDF fitted",
        transformer._fitted
        and transformer.representation == "tfidf"
        and transformer._fit_role == "train"
    )

    vectorizer = transformer.estimator

    params = vectorizer.get_params()

    expected_params = {
        "analyzer": "word",
        "ngram_range": (1, 2),
        "min_df": 2,
        "max_features": 20000,
        "sublinear_tf": True,
        "norm": "l2",
        "lowercase": True,
        "stop_words": None
    }

    for key, expected in expected_params.items():

        check(
            f"{prefix}: TF-IDF parameter {key}",
            params[key] == expected
        )

    for estimator in estimators:

        check(
            f"{prefix}: binary class ordering",
            estimator.classes_.tolist() == [0, 1]
        )

        check(
            f"{prefix}: estimator configuration",
            estimator.C == row["selected_C"]
            and estimator.solver == "lbfgs"
            and estimator.max_iter == 2000
            and estimator.class_weight is None
            and estimator.random_state == 42
        )

        check(
            f"{prefix}: fitted feature dimensions",
            estimator.n_features_in_
            == len(vectorizer.vocabulary_)
        )


    # ------------------------------------------------------
    # 7. Verify original and synthetic interface guards
    # ------------------------------------------------------

    for role in [
        "synthetic",
        "calibration",
        "test"
    ]:

        unauthorized = synthetic_batch(
            fold, task, columns, role
        )

        blocked = rejected(
            lambda: model.predict_proba(
                unauthorized
            )
        )

        check(
            f"{prefix}: original guard rejects {role}",
            blocked
        )

        guard_checks.append({
            "model_id": model_id,
            "outer_fold": fold,
            "interface": "original_model",
            "role": role,
            "status": "REJECTED"
        })

    for role in [
        "development_oof",
        "calibration",
        "test",
        "outer_test"
    ]:

        blocked = rejected(
            lambda: synthetic_inference(
                model, model_id, role
            )
        )

        check(
            f"{prefix}: synthetic guard rejects {role}",
            blocked
        )

        guard_checks.append({
            "model_id": model_id,
            "outer_fold": fold,
            "interface": "synthetic_only",
            "role": role,
            "status": "REJECTED"
        })


    # ------------------------------------------------------
    # 8. Probability and reproducibility checks
    # ------------------------------------------------------

    p1 = synthetic_inference(
        model, model_id, "synthetic"
    )

    p2 = synthetic_inference(
        model, model_id, "synthetic"
    )

    expected_shape = (
        (N, 49)
        if model_id == "B02"
        else (N,)
    )

    check(
        f"{prefix}: probability dimensions",
        p1.shape == expected_shape
    )

    check(
        f"{prefix}: finite probabilities",
        np.isfinite(p1).all()
    )

    check(
        f"{prefix}: probability range",
        ((p1 >= 0) & (p1 <= 1)).all()
    )

    difference = float(
        np.max(np.abs(p1 - p2))
    )

    check(
        f"{prefix}: deterministic inference",
        np.array_equal(p1, p2)
    )

    if model_id == "B02":

        constant_mask = ~model.trainable

        prevalence = model.profile[
            "training_prevalence"
        ].to_numpy(dtype=float)

        check(
            f"{prefix}: constant-target restoration",
            np.array_equal(
                p1[:, constant_mask],
                np.tile(
                    prevalence[constant_mask],
                    (N, 1)
                )
            )
        )

        predictions = threshold_probabilities(
            p1, 0.5
        )

    else:

        predictions = (p1 >= 0.5).astype(int)

    check(
        f"{prefix}: valid binary predictions",
        np.isin(predictions, [0, 1]).all()
    )

    profiles.append({
        "model_id": model_id,
        "outer_fold": fold,
        "selected_C": float(model.C),
        "training_records": EXPECTED_COUNTS[fold],
        "synthetic_records": N,
        "output_dimensions": (
            49 if model_id == "B02" else 1
        ),
        "trainable_estimators": len(estimators),
        "vocabulary_size": len(vectorizer.vocabulary_),
        "maximum_repeat_difference": difference,
        "status": "VALIDATED"
    })

    print(
        f"{prefix} | Loaded=PASS | "
        f"Synthetic=PASS | "
        f"Repeat difference={difference:.2e}"
    )


# ----------------------------------------------------------
# 9. Preserve inherited and frozen artifacts
# ----------------------------------------------------------

for path, expected in frozen_hashes.items():

    check(
        f"Frozen artifact preserved: {path.name}",
        sha256(path) == expected
    )

for source, expected in SOURCES.items():

    check(
        f"Source preserved: {source}",
        sha256(ROOT / source) == expected
    )


# ----------------------------------------------------------
# 10. Save integration evidence
# ----------------------------------------------------------

save_csv(
    TABLES / "02B_synthetic_inference_profiles.csv",
    profiles
)

save_csv(
    TABLES / "02B_inference_guard_checks.csv",
    guard_checks
)

save_csv(
    TABLES / "02B_final_training_population_checks.csv",
    fit_population_checks
)

save_csv(
    TABLES / "02B_validation_checks.csv",
    CHECKS
)

save_json(
    CONFIG / "02B_base_model_inference_contract.json",
    {
        "research_name": "DSHC",
        "primary_classifier": "B02",
        "primary_defect_predictor": "D02",
        "primary_defect": "non_conformance",
        "verified_models": 6,
        "synthetic_records_per_model": N,
        "classification_dimensions": 49,
        "classification_threshold": 0.5,
        "model_deserialization_validated": True,
        "synthetic_component_inference_validated": True,
        "original_prediction_guards_preserved": True,
        "arbitrary_text_inference_authorized": False,
        "independent_inference_adapter_finalized": False,
        "additional_training_authorized": False,
        "independent_prediction_authorized": False,
        "reserved_calibration_access_authorized": False,
        "outer_test_access_authorized": False,
        "hypotheses_tested": False,
        "source_artifacts": SOURCES
    }
)

save_json(
    VALIDATED /
    "02B_guarded_base_model_inference_manifest.json",
    {
        "status": "COMPLETED",
        "frozen_artifacts_verified": 422,
        "models_loaded": len(profiles),
        "synthetic_model_record_pairs": len(profiles) * N,
        "prediction_guard_checks": len(guard_checks),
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
        "reserved_data_loaded": False
    }
)


# ----------------------------------------------------------
# 11. Compact terminal summary
# ----------------------------------------------------------

print("\n" + "=" * 72)
print("02B | FINAL GUARDED BASE MODEL INFERENCE SUMMARY")
print("=" * 72)

print("Frozen artifacts verified    : 422")
print(f"Final models deserialized    : {len(profiles)}/6")
print(f"Synthetic requirements       : {N}")
print(f"Synthetic model-record pairs : {len(profiles) * N}")
print(f"Prediction guards validated  : {len(guard_checks)}")
print("Hierarchical output dimensions: 49")
print(f"Validation checks            : {len(CHECKS)}")
print("Failed validation checks     : 0")

print("\nRESEARCH STATUS")
print("Original B02 models          : REUSED")
print("Original D02 models          : REUSED")
print("Model deserialization        : VALIDATED")
print("Synthetic component inference: VALIDATED")
print("Constant-target restoration  : VALIDATED")
print("Original prediction guards   : PRESERVED")
print("Additional model training    : NO")
print("Independent inference adapter: PENDING")
print("Independent prediction       : BLOCKED")
print("Reserved calibration access  : BLOCKED")
print("Outer test access            : BLOCKED")
print("Primary hypotheses H1/H2/H3   : UNTESTED")
print("Frozen artifacts modified    : NO")

print("\n" + "=" * 72)
print("02B | GUARDED BASE MODEL INFERENCE COMPLETED")
print("=" * 72)
