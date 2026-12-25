import hashlib
import json

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path.cwd()

SELECTIVE = ROOT / "experiments/selective_classification"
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

MODEL_CONFIG = {
    "AR01": ("FINE", "E03", 155),
    "AR02": ("PARENT", "E03", 155),
    "AR03": ("FINE", "E04", 156),
    "AR04": ("PARENT", "E04", 156)
}

EXPECTED_SUPPORT = {
    1: {"FINE": 259, "PARENT": 396},
    2: {"FINE": 192, "PARENT": 370},
    3: {"FINE": 101, "PARENT": 210}
}

# Fixed synthetic eligibility cases:
# fine+parent, parent-only, fine+parent, review-only.

SYNTHETIC_ELIGIBILITY = {
    "FINE": np.array([True, False, True, False]),
    "PARENT": np.array([True, True, True, False])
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


def extract_hashes(value, aliases):

    results = []

    if isinstance(value, dict):

        for name in [
            value.get("path"),
            value.get("model_path"),
            value.get("relative_path")
        ]:

            if isinstance(name, str) and name in aliases:

                for key in ["sha256", "model_sha256"]:

                    digest = value.get(key)

                    if isinstance(digest, str):
                        results.append(digest)

        for key, item in value.items():

            if key in aliases and isinstance(item, str):

                if len(item) == 64:
                    results.append(item)

            results.extend(
                extract_hashes(item, aliases)
            )

    elif isinstance(value, list):

        for item in value:

            results.extend(
                extract_hashes(item, aliases)
            )

    return results


# ----------------------------------------------------------
# Synthetic-only action-risk adapter
# ----------------------------------------------------------

def predict_synthetic_action_risk(
    bundle,
    features,
    eligibility,
    outer_fold,
    role
):

    if role != "synthetic":

        raise PermissionError(
            "Independent risk prediction prohibited."
        )

    if bundle["outer_fold"] != outer_fold:

        raise PermissionError(
            "Outer-fold mismatch."
        )

    if features.columns.tolist() != bundle[
        "feature_columns"
    ]:

        raise ValueError("Feature schema mismatch.")

    x = features.to_numpy(dtype=float)

    if not np.isfinite(x).all():
        raise ValueError("Nonfinite feature values.")

    mask = np.asarray(eligibility)

    if mask.shape != (len(x),):
        raise ValueError("Invalid eligibility shape.")

    if mask.dtype != bool:
        raise ValueError("Boolean eligibility required.")

    raw = np.full(len(x), np.nan)

    if mask.any():

        if bundle["constant_risk"] is not None:

            raw[mask] = bundle["constant_risk"]

        else:

            z = bundle["scaler"].transform(
                x[mask]
            )

            raw[mask] = bundle["model"].predict(z)

    if not np.isfinite(raw[mask]).all():
        raise RuntimeError("Invalid eligible risk.")

    clipped = raw.copy()

    clipped[mask] = np.clip(
        raw[mask], 0.0, 1.0
    )

    return raw, clipped


def main():

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
    print("04 | INDEPENDENT ACTION-RISK INTEGRATION")
    print("=" * 72)

    # ------------------------------------------------------
    # 1. Frozen artifact verification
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
    # 2. Recover previous feature contract
    # ------------------------------------------------------

    contract_path = (
        CONFIG / "03A_operational_feature_contract.json"
    )

    manifest_path = (
        VALIDATED /
        "03A_operational_feature_reconstruction_manifest.json"
    )

    register(contract_path)
    register(manifest_path)

    contract = json.loads(contract_path.read_text())

    manifest = json.loads(manifest_path.read_text())

    previous_artifacts = {
        item["path"]: item["sha256"]
        for item in manifest["artifacts"]
    }

    check(
        "Previous feature contract checksum",
        previous_artifacts[relative(contract_path)]
        == sha256(contract_path)
    )

    check(
        "Synthetic operational feature reconstruction",
        contract["synthetic_feature_reconstruction_validated"]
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

    # ------------------------------------------------------
    # 3. Recover frozen action-risk specification
    # ------------------------------------------------------

    specification_path, = FROZEN.rglob(
        "11C_final_experimental_specification.json"
    )

    register(specification_path)

    specification = json.loads(
        specification_path.read_text()
    )

    risk_config = specification[
        "action_risk_configuration"
    ]

    check(
        "Frozen Ridge estimator",
        risk_config["estimator"] == "Ridge regression"
    )

    check(
        "Frozen Ridge alpha",
        risk_config["regularization_alpha"] == 1.0
    )

    check(
        "Frozen eligible training support",
        risk_config["minimum_eligible_training_records"] == 50
        and risk_config["minimum_eligible_training_components"]
        == 10
    )

    check(
        "Frozen prediction clipping",
        risk_config["prediction_clipping"] is True
        and risk_config["prediction_range"] == [0.0, 1.0]
    )

    check(
        "No primary action-risk recalibration",
        risk_config["primary_action_score_recalibration"]
        is False
    )

    # ------------------------------------------------------
    # 4. Recover Phase 7 checksum manifests
    # ------------------------------------------------------

    historical_manifests = []

    for path in sorted(
        (SELECTIVE / "outputs/validated")
        .rglob("*manifest*.json")
    ):

        register(path)

        historical_manifests.append((
            path,
            json.loads(path.read_text())
        ))

    check(
        "Historical model manifests available",
        len(historical_manifests) > 0
    )

    registry = []
    profiles = []
    scores = []
    guards = []
    comparisons = []
    provenance = []

    for fold in [1, 2, 3]:

        feature_matrices = {}

        # --------------------------------------------------
        # 5. Load verified synthetic feature matrices only
        # --------------------------------------------------

        for estimator in ["E03", "E04"]:

            path = (
                VALIDATED /
                f"03A_{estimator}_fold_{fold}_synthetic_features.csv"
            )

            register(path)

            check(
                f"Fold {fold}/{estimator}: synthetic checksum",
                previous_artifacts[relative(path)]
                == sha256(path)
            )

            frame = pd.read_csv(path)

            check(
                f"Fold {fold}/{estimator}: synthetic identities",
                frame["syntheticID"].tolist() ==
                [f"synthetic_{i}" for i in range(4)]
            )

            feature_matrices[estimator] = (
                frame.drop(columns="syntheticID")
            )

        x03 = feature_matrices["E03"]
        x04 = feature_matrices["E04"]

        check(
            f"Fold {fold}: matched feature dimensions",
            x03.shape == (4, 155)
            and x04.shape == (4, 156)
        )

        check(
            f"Fold {fold}: shared features identical",
            x03.equals(x04[x03.columns])
        )

        bundles = {}
        fold_scores = {}

        # --------------------------------------------------
        # 6. Deserialize original action-risk models
        # --------------------------------------------------

        for model_id, configuration in MODEL_CONFIG.items():

            action, estimator, dimensions = configuration

            prefix = f"{model_id}/Fold {fold}"

            script_number = (
                "05"
                if model_id in ["AR01", "AR02"]
                else "06"
            )

            path = (
                SELECTIVE / "models" / model_id /
                f"{script_number}_{model_id}_outer_{fold:02d}.joblib"
            )

            register(path)

            aliases = {
                relative(path),
                str(path),
                str(path.relative_to(SELECTIVE))
            }

            evidence = []

            for source, data in historical_manifests:

                for digest in extract_hashes(data, aliases):

                    evidence.append({
                        "source": relative(source),
                        "sha256": digest
                    })

            actual_hash = sha256(path)

            check(
                f"{prefix}: historical checksum evidence",
                len(evidence) > 0
            )

            check(
                f"{prefix}: original model checksum",
                all(
                    item["sha256"] == actual_hash
                    for item in evidence
                )
            )

            for item in evidence:

                provenance.append({
                    "model_id": model_id,
                    "outer_fold": fold,
                    **item
                })

            bundle = joblib.load(path)

            check(
                f"{prefix}: serialized model bundle",
                isinstance(bundle, dict)
            )

            check(
                f"{prefix}: original fold",
                bundle["outer_fold"] == fold
            )

            if "model_id" in bundle:

                check(
                    f"{prefix}: original model identity",
                    bundle["model_id"] == model_id
                )

            x = feature_matrices[estimator]

            check(
                f"{prefix}: canonical features",
                x.columns.tolist()
                == bundle["feature_columns"]
                and x.shape[1] == dimensions
            )

            check(
                f"{prefix}: original Ridge model",
                bundle["constant_risk"] is None
                and bundle["model"] is not None
            )

            ridge = bundle["model"]
            scaler = bundle["scaler"]

            params = ridge.get_params()

            check(
                f"{prefix}: frozen Ridge configuration",
                params["alpha"] == 1.0
                and params["fit_intercept"] is True
                and params["solver"] == "auto"
            )

            check(
                f"{prefix}: fitted feature dimensions",
                ridge.n_features_in_ == dimensions
                and scaler.n_features_in_ == dimensions
            )

            n_seen = np.asarray(
                scaler.n_samples_seen_
            )

            check(
                f"{prefix}: eligible-only scaler support",
                np.all(
                    n_seen == EXPECTED_SUPPORT[fold][action]
                )
            )

            check(
                f"{prefix}: finite model coefficients",
                np.isfinite(ridge.coef_).all()
                and np.isfinite(ridge.intercept_)
            )

            bundles[model_id] = bundle

            # ----------------------------------------------
            # 7. Synthetic action-risk prediction
            # ----------------------------------------------

            eligibility = SYNTHETIC_ELIGIBILITY[action]

            raw, risk = predict_synthetic_action_risk(
                bundle,
                x,
                eligibility,
                fold,
                "synthetic"
            )

            raw_repeat, risk_repeat = (
                predict_synthetic_action_risk(
                    bundle,
                    x,
                    eligibility,
                    fold,
                    "synthetic"
                )
            )

            check(
                f"{prefix}: eligible risk range",
                np.isfinite(risk[eligibility]).all()
                and (
                    (risk[eligibility] >= 0)
                    & (risk[eligibility] <= 1)
                ).all()
            )

            check(
                f"{prefix}: ineligible NaN handling",
                np.isnan(raw[~eligibility]).all()
                and np.isnan(risk[~eligibility]).all()
            )

            check(
                f"{prefix}: deterministic prediction",
                np.array_equal(
                    raw, raw_repeat,
                    equal_nan=True
                )
                and np.array_equal(
                    risk, risk_repeat,
                    equal_nan=True
                )
            )

            # All-unavailable action must stay unavailable.

            _, unavailable = predict_synthetic_action_risk(
                bundle,
                x,
                np.zeros(len(x), dtype=bool),
                fold,
                "synthetic"
            )

            check(
                f"{prefix}: all-unavailable handling",
                np.isnan(unavailable).all()
            )

            for role in [
                "calibration",
                "test",
                "outer_test",
                "development_fit_diagnostic"
            ]:

                check(
                    f"{prefix}: reject role {role}",
                    rejected(
                        lambda: predict_synthetic_action_risk(
                            bundle, x, eligibility, fold, role
                        )
                    )
                )

                guards.append({
                    "model_id": model_id,
                    "outer_fold": fold,
                    "role": role,
                    "status": "REJECTED"
                })

            check(
                f"{prefix}: reject wrong fold",
                rejected(
                    lambda: predict_synthetic_action_risk(
                        bundle,
                        x,
                        eligibility,
                        fold % 3 + 1,
                        "synthetic"
                    )
                )
            )

            guards.append({
                "model_id": model_id,
                "outer_fold": fold,
                "role": "synthetic_wrong_fold",
                "status": "REJECTED"
            })

            fold_scores[model_id] = risk

            registry.append({
                "model_id": model_id,
                "outer_fold": fold,
                "action": action,
                "estimator": estimator,
                "features": dimensions,
                "training_records":
                    EXPECTED_SUPPORT[fold][action],
                "model_path": relative(path),
                "model_sha256": actual_hash
            })

            profiles.append({
                "model_id": model_id,
                "outer_fold": fold,
                "action": action,
                "features": dimensions,
                "training_records":
                    EXPECTED_SUPPORT[fold][action],
                "synthetic_eligible": int(eligibility.sum()),
                "synthetic_ineligible":
                    int((~eligibility).sum()),
                "clipped_records": int(
                    (
                        (raw[eligibility] < 0)
                        | (raw[eligibility] > 1)
                    ).sum()
                ),
                "status": "VALIDATED"
            })

            for i in range(4):

                scores.append({
                    "outer_fold": fold,
                    "syntheticID": f"synthetic_{i}",
                    "model_id": model_id,
                    "action": action,
                    "eligible": bool(eligibility[i]),
                    "raw_risk": raw[i],
                    "clipped_risk": risk[i],
                    "evaluation_role": "SYNTHETIC_ONLY"
                })

        # --------------------------------------------------
        # 8. Matched action-risk feature and scaling checks
        # --------------------------------------------------

        for conventional, informed, action in [
            ("AR01", "AR03", "FINE"),
            ("AR02", "AR04", "PARENT")
        ]:

            left = bundles[conventional]
            right = bundles[informed]

            shared = left["feature_columns"]

            additional = [
                column
                for column in right["feature_columns"]
                if column not in shared
            ]

            check(
                f"Fold {fold}/{action}: one defect addition",
                additional ==
                ["predicted_non_conformance_probability"]
            )

            positions = [
                right["feature_columns"].index(column)
                for column in shared
            ]

            for attribute in [
                "mean_", "scale_", "var_"
            ]:

                check(
                    f"Fold {fold}/{action}: shared {attribute}",
                    np.array_equal(
                        getattr(left["scaler"], attribute),
                        getattr(right["scaler"], attribute)[
                            positions
                        ]
                    )
                )

            check(
                f"Fold {fold}/{action}: matched availability",
                np.array_equal(
                    np.isnan(fold_scores[conventional]),
                    np.isnan(fold_scores[informed])
                )
            )

            comparisons.append({
                "outer_fold": fold,
                "action": action,
                "conventional_model": conventional,
                "defect_informed_model": informed,
                "shared_features": 155,
                "additional_features": 1,
                "shared_scaling": "IDENTICAL",
                "matched_availability": True
            })

        print(
            f"Fold {fold} | Four action-risk models=PASS"
        )

    # ------------------------------------------------------
    # 9. Artifact preservation
    # ------------------------------------------------------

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

    # ------------------------------------------------------
    # 10. Save outputs
    # ------------------------------------------------------

    save_csv(
        TABLES / "04_action_risk_estimator_profiles.csv",
        profiles
    )

    save_csv(
        TABLES / "04_matched_action_risk_comparisons.csv",
        comparisons
    )

    save_csv(
        TABLES / "04_action_risk_guard_checks.csv",
        guards
    )

    save_csv(
        TABLES / "04_action_risk_model_provenance.csv",
        provenance
    )

    save_csv(
        VALIDATED / "04_synthetic_action_risk_scores.csv",
        scores
    )

    save_csv(
        TABLES / "04_validation_checks.csv",
        CHECKS
    )

    save_json(
        CONFIG / "04_action_risk_inference_contract.json",
        {
            "research_name": "DSHC",
            "primary_comparison": ["S04", "S05"],
            "primary_coverage": 0.8,
            "registered_models": registry,
            "frozen_ridge_configuration_preserved": True,
            "synthetic_action_risk_inference_validated": True,
            "synthetic_eligibility_fixtures_used": True,
            "candidate_derived_eligibility_integrated": False,
            "matched_action_availability_validated": True,
            "primary_action_risk_recalibration": False,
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
        "04_independent_action_risk_manifest.json",
        {
            "status": "COMPLETED",
            "frozen_artifacts_verified": 422,
            "registered_models": len(registry),
            "matched_comparisons": len(comparisons),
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
    # 11. Compact summary
    # ------------------------------------------------------

    print("\n" + "=" * 72)
    print("04 | FINAL ACTION-RISK INTEGRATION SUMMARY")
    print("=" * 72)

    print("Frozen artifacts verified    : 422")
    print(f"Action-risk models recovered : {len(registry)}/12")
    print(f"Matched action comparisons   : {len(comparisons)}")
    print(f"Synthetic risk slots          : {len(scores)}")
    print(
        "Eligible synthetic scores    :",
        sum(row["eligible"] for row in scores)
    )
    print(
        "Ineligible synthetic slots   :",
        sum(not row["eligible"] for row in scores)
    )
    print(f"Prediction guard checks      : {len(guards)}")
    print(f"Validation checks            : {len(CHECKS)}")
    print("Failed validation checks     : 0")

    print("\nRESEARCH STATUS")
    print("Original AR01-AR04 models    : REUSED")
    print("Frozen Ridge configuration   : PRESERVED")
    print("Eligible-only scaling        : VALIDATED")
    print("Matched action availability  : VALIDATED")
    print("Synthetic risk inference     : COMPLETED")
    print("Candidate-derived eligibility: PENDING")
    print("Primary comparison           : S04 VS S05")
    print("Primary coverage target      : 80% PRESERVED")
    print("Additional model training     : NO")
    print("Independent evaluation       : BLOCKED")
    print("Primary hypothesis H3         : UNTESTED")
    print("Reserved calibration access  : BLOCKED")
    print("Outer test access             : BLOCKED")
    print("Frozen artifacts modified    : NO")

    print("\n" + "=" * 72)
    print("04 | ACTION-RISK INTEGRATION COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
