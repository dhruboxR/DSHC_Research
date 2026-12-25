import hashlib
import importlib.util
import json
import sys

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path.cwd()

BASE = ROOT / "experiments/baselines"
ERROR = ROOT / "experiments/error_prediction"
WORK = ROOT / "experiments/independent_evaluation"

FROZEN = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

CONFIG = WORK / "configs"
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"

sys.path.insert(0, str(BASE / "scripts"))
sys.path.insert(0, str(ERROR / "scripts"))

from dshc_operational_features import (
    build_features,
    THRESHOLD
)

from dshc_canonical_features import canonicalize

DEFECT_FEATURE = (
    "predicted_non_conformance_probability"
)

CHECKS = []
SOURCES = {}
SAVED = []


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


# ----------------------------------------------------------
# Reusable matched feature constructor
# ----------------------------------------------------------

def reconstruct_features(
    probabilities,
    trainable,
    prevalence,
    linguistic,
    defect_probability,
    target_names,
    linguistic_names,
    e03_columns,
    e04_columns
):

    raw = build_features(
        probabilities=probabilities,
        trainable=trainable,
        prevalence=prevalence,
        linguistic=linguistic,
        defect_probability=defect_probability,
        target_names=target_names,
        linguistic_names=linguistic_names,
        parent_count=9
    )

    return {
        "E03": canonicalize(
            raw["E03"], e03_columns
        ),
        "E04": canonicalize(
            raw["E04"], e04_columns
        )
    }


def main():

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
    print("03A | OPERATIONAL FEATURE RECONSTRUCTION")
    print("=" * 72)

    # ------------------------------------------------------
    # 1. Frozen integrity
    # ------------------------------------------------------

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

    # ------------------------------------------------------
    # 2. Recover previous model contracts
    # ------------------------------------------------------

    base_contract_path = (
        CONFIG /
        "02A_reconciled_final_base_model_contract.json"
    )

    adapter_contract_path = (
        CONFIG /
        "02C_partition_bound_inference_contract.json"
    )

    error_contract_path = (
        CONFIG /
        "03_error_estimator_inference_contract.json"
    )

    previous_manifest_path = (
        VALIDATED /
        "03_independent_error_estimator_manifest.json"
    )

    for path in [
        base_contract_path,
        adapter_contract_path,
        error_contract_path,
        previous_manifest_path
    ]:

        register(path)

    base_contract = json.loads(
        base_contract_path.read_text()
    )

    adapter_contract = json.loads(
        adapter_contract_path.read_text()
    )

    error_contract = json.loads(
        error_contract_path.read_text()
    )

    previous_manifest = json.loads(
        previous_manifest_path.read_text()
    )

    matches = [
        item for item in previous_manifest["artifacts"]
        if item["path"] == relative(error_contract_path)
    ]

    check(
        "Error estimator contract checksum",
        len(matches) == 1
        and matches[0]["sha256"]
        == sha256(error_contract_path)
    )

    check(
        "Base adapter validated",
        adapter_contract[
            "target_free_synthetic_adapter_validated"
        ]
    )

    check(
        "Error estimators validated",
        error_contract[
            "synthetic_numerical_inference_validated"
        ]
    )

    for contract in [
        base_contract,
        adapter_contract,
        error_contract
    ]:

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

    # ------------------------------------------------------
    # 3. Verify original feature utilities
    # ------------------------------------------------------

    for name in [
        "dshc_operational_features.py",
        "dshc_canonical_features.py"
    ]:

        path = BASE / "scripts" / name

        register(path)

        check(
            f"Original utility unchanged: {name}",
            error_contract["source_artifacts"][
                relative(path)
            ] == sha256(path)
        )

    check(
        "Classification threshold unchanged",
        THRESHOLD == 0.5
    )

    # ------------------------------------------------------
    # 4. Import validated synthetic base adapter
    # ------------------------------------------------------

    adapter_path = (
        WORK / "scripts/"
        "02C_partition_bound_inference_adapter.py"
    )

    register(adapter_path)

    spec = importlib.util.spec_from_file_location(
        "dshc_phase9_base_adapter",
        adapter_path
    )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    adapter = module.PartitionBoundAdapter({})

    n = len(module.SYNTHETIC_TEXTS)

    check(
        "Four synthetic requirements available",
        n == 4
    )

    # ------------------------------------------------------
    # 5. Recover frozen target and linguistic schemas
    # ------------------------------------------------------

    taxonomy_path, = FROZEN.rglob(
        "03_hierarchical_taxonomy.json"
    )

    feature_definition_path, = FROZEN.rglob(
        "07_text_feature_definition.json"
    )

    register(taxonomy_path)
    register(feature_definition_path)

    taxonomy = json.loads(
        taxonomy_path.read_text()
    )

    feature_definition = json.loads(
        feature_definition_path.read_text()
    )

    target_names = (
        taxonomy["parent_target_columns"]
        + taxonomy["child_target_columns"]
    )

    linguistic_names = feature_definition[
        "feature_columns"
    ]

    check(
        "Frozen target schema",
        len(target_names) == 49
        and len(set(target_names)) == 49
    )

    check(
        "Frozen linguistic schema",
        len(linguistic_names) == 29
        and len(set(linguistic_names)) == 29
    )

    # Numerical linguistic fixtures only.
    # No empirical linguistic rows are loaded.

    linguistic = np.tile(
        np.arange(n, dtype=float).reshape(-1, 1),
        (1, 29)
    )

    # ------------------------------------------------------
    # 6. Recover verified final models
    # ------------------------------------------------------

    def load_verified(row):

        path = (ROOT / row["model_path"]).resolve()

        check(
            "Model stored in authorized workspace",
            path.is_relative_to(BASE.resolve())
            or path.is_relative_to(ERROR.resolve())
        )

        register(path)

        check(
            f"Model checksum: {path.name}",
            sha256(path) == row["model_sha256"]
        )

        return joblib.load(path)

    base_rows = {
        (row["model_id"], int(row["outer_fold"])): row
        for row in base_contract["registered_models"]
    }

    error_rows = {
        (row["estimator"], int(row["outer_fold"])): row
        for row in error_contract["registered_models"]
    }

    profiles = []
    component_checks = []
    synthetic_predictions = []

    for fold in [1, 2, 3]:

        b02 = load_verified(
            base_rows[("B02", fold)]
        )

        d02 = load_verified(
            base_rows[("D02", fold)]
        )

        e03 = load_verified(
            error_rows[("E03", fold)]
        )

        e04 = load_verified(
            error_rows[("E04", fold)]
        )

        check(
            f"Fold {fold}: classifier target ordering",
            b02.target_columns == target_names
        )

        # --------------------------------------------------
        # 7. Actual fitted base model synthetic probabilities
        # --------------------------------------------------

        p, predicted = adapter.predict_synthetic(
            b02, "B02"
        )

        d, _ = adapter.predict_synthetic(
            d02, "D02"
        )

        trainable = np.tile(
            b02.trainable,
            (n, 1)
        )

        prevalence = np.tile(
            b02.profile[
                "training_prevalence"
            ].to_numpy(dtype=float),
            (n, 1)
        )

        check(
            f"Fold {fold}: constant-target probabilities",
            np.allclose(
                p[~trainable],
                prevalence[~trainable]
            )
        )

        check(
            f"Fold {fold}: predicted binary categories",
            np.array_equal(
                predicted,
                (p >= 0.5).astype(int)
            )
        )

        # --------------------------------------------------
        # 8. Reconstruct canonical operational features
        # --------------------------------------------------

        matrices = reconstruct_features(
            probabilities=p,
            trainable=trainable,
            prevalence=prevalence,
            linguistic=linguistic,
            defect_probability=d,
            target_names=target_names,
            linguistic_names=linguistic_names,
            e03_columns=e03.feature_columns,
            e04_columns=e04.feature_columns
        )

        x03 = matrices["E03"]
        x04 = matrices["E04"]

        check(
            f"Fold {fold}: E03 dimensions",
            x03.shape == (n, 155)
        )

        check(
            f"Fold {fold}: E04 dimensions",
            x04.shape == (n, 156)
        )

        check(
            f"Fold {fold}: matched conventional features",
            x03.equals(
                x04[x03.columns]
            )
        )

        check(
            f"Fold {fold}: single defect feature addition",
            [
                column for column in x04.columns
                if column not in x03.columns
            ] == [DEFECT_FEATURE]
        )

        check(
            f"Fold {fold}: D02 probability preserved",
            np.array_equal(
                x04[DEFECT_FEATURE].to_numpy(),
                d
            )
        )

        check(
            f"Fold {fold}: raw probabilities preserved",
            np.array_equal(
                x03[[
                    f"prob__{name}"
                    for name in target_names
                ]].to_numpy(),
                p
            )
        )

        check(
            f"Fold {fold}: support masks preserved",
            np.array_equal(
                x03[[
                    f"trainable__{name}"
                    for name in target_names
                ]].to_numpy(dtype=bool),
                trainable
            )
        )

        check(
            f"Fold {fold}: linguistic controls preserved",
            np.array_equal(
                x03[linguistic_names].to_numpy(),
                linguistic
            )
        )

        # --------------------------------------------------
        # 9. Defect feature intervention
        # --------------------------------------------------

        modified = reconstruct_features(
            probabilities=p,
            trainable=trainable,
            prevalence=prevalence,
            linguistic=linguistic,
            defect_probability=1 - d,
            target_names=target_names,
            linguistic_names=linguistic_names,
            e03_columns=e03.feature_columns,
            e04_columns=e04.feature_columns
        )

        check(
            f"Fold {fold}: E03 defect independence",
            modified["E03"].equals(x03)
        )

        check(
            f"Fold {fold}: E04 shared features unchanged",
            modified["E04"][x03.columns].equals(x03)
        )

        check(
            f"Fold {fold}: defect intervention isolated",
            np.array_equal(
                modified["E04"][
                    DEFECT_FEATURE
                ].to_numpy(),
                1 - d
            )
        )

        # --------------------------------------------------
        # 10. Integrated error prediction
        # --------------------------------------------------

        pe03 = e03.predict_proba(
            x03,
            role="synthetic",
            outer_fold=fold
        )

        pe04 = e04.predict_proba(
            x04,
            role="synthetic",
            outer_fold=fold
        )

        pe03_modified = e03.predict_proba(
            modified["E03"],
            role="synthetic",
            outer_fold=fold
        )

        check(
            f"Fold {fold}: conventional score independence",
            np.array_equal(pe03, pe03_modified)
        )

        for estimator_id, features, risk in [
            ("E03", x03, pe03),
            ("E04", x04, pe04)
        ]:

            check(
                f"Fold {fold}/{estimator_id}: finite features",
                np.isfinite(
                    features.to_numpy(dtype=float)
                ).all()
            )

            check(
                f"Fold {fold}/{estimator_id}: valid risk",
                risk.shape == (n,)
                and np.isfinite(risk).all()
                and ((risk >= 0) & (risk <= 1)).all()
            )

            profiles.append({
                "outer_fold": fold,
                "estimator": estimator_id,
                "synthetic_records": n,
                "features": features.shape[1],
                "missing_values": int(
                    features.isna().sum().sum()
                ),
                "status": "VALIDATED"
            })

            output = features.copy()

            output.insert(
                0,
                "syntheticID",
                [f"synthetic_{i}" for i in range(n)]
            )

            path = (
                VALIDATED /
                f"03A_{estimator_id}_fold_{fold}_synthetic_features.csv"
            )

            save_csv(path, output)

        component_checks.append({
            "outer_fold": fold,
            "classifier_dimensions": 49,
            "linguistic_dimensions": 29,
            "E03_dimensions": 155,
            "E04_dimensions": 156,
            "defect_intervention": "PASS",
            "shared_features": "IDENTICAL"
        })

        for i in range(n):

            synthetic_predictions.append({
                "outer_fold": fold,
                "syntheticID": f"synthetic_{i}",
                "D02_probability": float(d[i]),
                "E03_probability": float(pe03[i]),
                "E04_probability": float(pe04[i]),
                "evaluation_role": "SYNTHETIC_ONLY"
            })

        print(
            f"Fold {fold} | Feature reconstruction=PASS "
            "| Error inference=PASS"
        )

    # ------------------------------------------------------
    # 11. Artifact preservation
    # ------------------------------------------------------

    for path, expected in frozen_hashes.items():

        check(
            f"Frozen preservation: {path.name}",
            sha256(path) == expected
        )

    for source, expected in SOURCES.items():

        check(
            f"Inherited preservation: {source}",
            sha256(ROOT / source) == expected
        )

    # ------------------------------------------------------
    # 12. Save outputs
    # ------------------------------------------------------

    save_csv(
        TABLES / "03A_operational_feature_profiles.csv",
        profiles
    )

    save_csv(
        TABLES / "03A_feature_component_checks.csv",
        component_checks
    )

    save_csv(
        VALIDATED / "03A_synthetic_error_predictions.csv",
        synthetic_predictions
    )

    save_csv(
        TABLES / "03A_validation_checks.csv",
        CHECKS
    )

    save_json(
        CONFIG / "03A_operational_feature_contract.json",
        {
            "research_name": "DSHC",
            "primary_classifier": "B02",
            "primary_defect_predictor": "D02",
            "primary_error_comparison": ["E03", "E04"],
            "classification_threshold": 0.5,
            "target_names": target_names,
            "linguistic_names": linguistic_names,
            "E03_features": 155,
            "E04_features": 156,
            "additional_defect_feature": DEFECT_FEATURE,
            "original_feature_utilities_reused": True,
            "synthetic_feature_reconstruction_validated": True,
            "synthetic_linguistic_fixtures_used": True,
            "empirical_linguistic_features_loaded": False,
            "gold_operational_inputs": False,
            "defect_intervention_validated": True,
            "independent_prediction_authorized": False,
            "additional_training_authorized": False,
            "reserved_calibration_access_authorized": False,
            "outer_test_access_authorized": False,
            "hypotheses_tested": False,
            "source_artifacts": SOURCES
        }
    )

    save_json(
        VALIDATED /
        "03A_operational_feature_reconstruction_manifest.json",
        {
            "status": "COMPLETED",
            "frozen_artifacts_verified": 422,
            "feature_matrices": len(profiles),
            "matched_fold_profiles": len(component_checks),
            "synthetic_model_record_pairs": len(profiles) * n,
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

    # ------------------------------------------------------
    # 13. Compact final summary
    # ------------------------------------------------------

    print("\n" + "=" * 72)
    print("03A | FINAL OPERATIONAL FEATURE SUMMARY")
    print("=" * 72)

    print("Frozen artifacts verified    : 422")
    print(f"Feature matrices reconstructed: {len(profiles)}")
    print(f"Matched fold profiles        : {len(component_checks)}")
    print(f"Synthetic model-record pairs : {len(profiles) * n}")
    print("Conventional feature dimensions: 155")
    print("Defect-informed dimensions   : 156")
    print(f"Validation checks            : {len(CHECKS)}")
    print("Failed validation checks     : 0")

    print("\nRESEARCH STATUS")
    print("Original feature utilities   : REUSED")
    print("Canonical feature schemas    : REPRODUCED")
    print("E03/E04 shared features      : IDENTICAL")
    print("Defect intervention          : VALIDATED")
    print("Synthetic error inference    : COMPLETED")
    print("Empirical linguistic inputs  : NOT LOADED")
    print("Additional model training    : NO")
    print("Independent prediction       : BLOCKED")
    print("Primary hypothesis H2        : UNTESTED")
    print("Reserved calibration access  : BLOCKED")
    print("Outer test access            : BLOCKED")
    print("Frozen artifacts modified    : NO")

    print("\n" + "=" * 72)
    print("03A | OPERATIONAL FEATURE RECONSTRUCTION COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
