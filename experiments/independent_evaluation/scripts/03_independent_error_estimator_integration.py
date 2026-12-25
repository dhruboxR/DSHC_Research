import ast
import hashlib
import json
import sys

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path.cwd()

ERROR = ROOT / "experiments/error_prediction"
BASE = ROOT / "experiments/baselines"
WORK = ROOT / "experiments/independent_evaluation"

FROZEN = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

CONFIG = WORK / "configs"
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"

sys.path.insert(0, str(ERROR / "scripts"))

CHECKS = []
SOURCES = {}
SAVED = []

EXPECTED = {
    1: 860,
    2: 934,
    3: 779
}

DEFECT_FEATURE = "predicted_non_conformance_probability"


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
        f"Artifact available: {path.name}",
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


def extract_hashes(value, path, aliases):

    matches = []

    if isinstance(value, dict):

        names = [
            value.get("path"),
            value.get("model_path"),
            value.get("relative_path")
        ]

        for name in names:

            if isinstance(name, str) and name in aliases:

                for key in ["sha256", "model_sha256"]:

                    digest = value.get(key)

                    if isinstance(digest, str):

                        matches.append({
                            "source": relative(path),
                            "sha256": digest
                        })

        for key, item in value.items():

            if key in aliases and isinstance(item, str):

                if len(item) == 64:

                    matches.append({
                        "source": relative(path),
                        "sha256": item
                    })

            matches.extend(
                extract_hashes(item, path, aliases)
            )

    elif isinstance(value, list):

        for item in value:

            matches.extend(
                extract_hashes(item, path, aliases)
            )

    return matches


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
print("03 | INDEPENDENT ERROR ESTIMATOR INTEGRATION")
print("=" * 72)


# ----------------------------------------------------------
# 1. Frozen artifact integrity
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


# ----------------------------------------------------------
# 2. Previous integration contract
# ----------------------------------------------------------

contract_path = (
    CONFIG / "02C_partition_bound_inference_contract.json"
)

manifest_path = (
    VALIDATED /
    "02C_partition_bound_inference_manifest.json"
)

register(contract_path)
register(manifest_path)

contract = json.loads(contract_path.read_text())

manifest = json.loads(manifest_path.read_text())

matches = [
    item for item in manifest["artifacts"]
    if item["path"] == relative(contract_path)
]

check(
    "Previous integration contract checksum",
    len(matches) == 1
    and matches[0]["sha256"] == sha256(contract_path)
)

check(
    "Base model training identities verified",
    contract["exact_training_identities_verified"]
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
# 3. Recover feature and estimator utilities
# ----------------------------------------------------------

utility_paths = [
    ERROR / "scripts/dshc_error_estimator.py",
    BASE / "scripts/dshc_operational_features.py",
    BASE / "scripts/dshc_canonical_features.py"
]

interfaces = []

for path in utility_paths:

    register(path)

    tree = ast.parse(path.read_text())

    for node in tree.body:

        if isinstance(node, ast.FunctionDef):

            interfaces.append({
                "source": relative(path),
                "function": node.name,
                "signature": ast.unparse(node.args)
            })

from dshc_error_estimator import ErrorEstimator


# ----------------------------------------------------------
# 4. Recover original model checksum evidence
# ----------------------------------------------------------

historical_manifests = []

for path in sorted(
    (ERROR / "outputs/validated").rglob("*manifest*.json")
):

    register(path)

    historical_manifests.append((
        path,
        json.loads(path.read_text())
    ))

check(
    "Historical estimator manifests recovered",
    len(historical_manifests) > 0
)

model_profiles = []
feature_profiles = []
guard_profiles = []
model_registry = []
provenance = []

for fold in [1, 2, 3]:

    models = {}

    for estimator_id, dimensions in [
        ("E03", 155),
        ("E04", 156)
    ]:

        prefix = f"{estimator_id}/Fold {fold}"

        model_path = (
            ERROR / "models" / estimator_id /
            f"04_{estimator_id}_outer_{fold:02d}.joblib"
        )

        register(model_path)

        aliases = {
            relative(model_path),
            str(model_path),
            str(model_path.relative_to(ERROR))
        }

        evidence = []

        for path, data in historical_manifests:

            evidence.extend(
                extract_hashes(data, path, aliases)
            )

        actual_hash = sha256(model_path)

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
                "estimator": estimator_id,
                "outer_fold": fold,
                **item
            })

        estimator = joblib.load(model_path)

        check(
            f"{prefix}: original estimator class",
            isinstance(estimator, ErrorEstimator)
        )

        check(
            f"{prefix}: fitted identity",
            estimator.fitted
            and estimator.estimator_id == estimator_id
            and estimator.outer_fold == fold
            and not estimator.oracle_only
        )

        check(
            f"{prefix}: original training size",
            estimator.profile["records"] == EXPECTED[fold]
        )

        check(
            f"{prefix}: frozen feature dimensions",
            len(estimator.feature_columns) == dimensions
            and estimator.profile["features"] == dimensions
        )

        check(
            f"{prefix}: gold inputs excluded",
            not any(
                name.startswith("gold_")
                for name in estimator.feature_columns
            )
        )

        canonical_path = (
            BASE / "outputs/canonical_features" /
            f"fold_{fold}" /
            f"13A_{estimator_id}_features.csv"
        )

        register(canonical_path)

        # Read only the canonical column header.

        header = pd.read_csv(
            canonical_path,
            nrows=0
        ).columns.tolist()

        expected_features = [
            name for name in header
            if name in estimator.feature_columns
        ]

        check(
            f"{prefix}: canonical feature ordering",
            expected_features == estimator.feature_columns
        )

        params = estimator.model.get_params()

        check(
            f"{prefix}: original logistic configuration",
            params["C"] == 1.0
            and params["solver"] == "lbfgs"
            and params["max_iter"] == 2000
            and params["class_weight"] is None
            and params["random_state"] == 42
        )

        check(
            f"{prefix}: scaler dimension",
            estimator.scaler.n_features_in_ == dimensions
        )

        models[estimator_id] = estimator

        model_registry.append({
            "estimator": estimator_id,
            "outer_fold": fold,
            "features": dimensions,
            "training_records": EXPECTED[fold],
            "model_path": relative(model_path),
            "model_sha256": actual_hash,
            "feature_columns": estimator.feature_columns
        })


    # ------------------------------------------------------
    # 5. Matched E03/E04 feature and scaling contract
    # ------------------------------------------------------

    conventional = models["E03"]
    informed = models["E04"]

    shared = conventional.feature_columns

    additional = [
        name for name in informed.feature_columns
        if name not in shared
    ]

    check(
        f"Fold {fold}: only registered defect addition",
        additional == [DEFECT_FEATURE]
    )

    check(
        f"Fold {fold}: shared feature ordering",
        [
            name for name in informed.feature_columns
            if name != DEFECT_FEATURE
        ] == shared
    )

    positions = [
        informed.feature_columns.index(name)
        for name in shared
    ]

    for attribute in [
        "mean_",
        "scale_",
        "var_"
    ]:

        check(
            f"Fold {fold}: matched scaler {attribute}",
            np.array_equal(
                getattr(conventional.scaler, attribute),
                getattr(informed.scaler, attribute)[
                    positions
                ]
            )
        )

    feature_profiles.append({
        "outer_fold": fold,
        "shared_features": len(shared),
        "additional_features": len(additional),
        "additional_feature": DEFECT_FEATURE,
        "shared_scaling": "IDENTICAL"
    })


    # ------------------------------------------------------
    # 6. Generate target-free synthetic feature fixtures
    # ------------------------------------------------------

    # Numerical fixtures based on fitted scaler statistics.
    # These are not empirical requirement feature records.

    centre = conventional.scaler.mean_
    scale = conventional.scaler.scale_

    synthetic = np.vstack([
        centre,
        centre + 0.10 * scale,
        centre - 0.10 * scale,
        centre + 0.25 * scale
    ])

    x03 = pd.DataFrame(
        synthetic,
        columns=shared
    )

    x04 = x03.assign(
        **{
            DEFECT_FEATURE: [
                0.10, 0.35, 0.65, 0.90
            ]
        }
    )

    x04 = x04.loc[
        :, informed.feature_columns
    ]

    check(
        f"Fold {fold}: identical shared synthetic features",
        np.array_equal(
            x03.to_numpy(),
            x04[shared].to_numpy()
        )
    )

    matrices = {
        "E03": x03,
        "E04": x04
    }


    # ------------------------------------------------------
    # 7. Synthetic inference and role guards
    # ------------------------------------------------------

    for estimator_id, estimator in models.items():

        prefix = f"{estimator_id}/Fold {fold}"

        x = matrices[estimator_id]

        p1 = estimator.predict_proba(
            x,
            role="synthetic",
            outer_fold=fold
        )

        p2 = estimator.predict_proba(
            x,
            role="synthetic",
            outer_fold=fold
        )

        check(
            f"{prefix}: valid synthetic probabilities",
            p1.shape == (4,)
            and np.isfinite(p1).all()
            and ((p1 >= 0) & (p1 <= 1)).all()
        )

        check(
            f"{prefix}: deterministic probabilities",
            np.array_equal(p1, p2)
        )

        direct = estimator.model.predict_proba(
            estimator.scaler.transform(
                x.to_numpy(dtype=float)
            )
        )[:, 1]

        check(
            f"{prefix}: direct numerical reproduction",
            np.array_equal(p1, direct)
        )

        for role in [
            "calibration",
            "test",
            "outer_test",
            "development_oof"
        ]:

            check(
                f"{prefix}: unauthorized role {role}",
                rejected(
                    lambda: estimator.predict_proba(
                        x,
                        role=role,
                        outer_fold=fold
                    )
                )
            )

            guard_profiles.append({
                "estimator": estimator_id,
                "outer_fold": fold,
                "role": role,
                "status": "REJECTED"
            })

        check(
            f"{prefix}: wrong outer fold rejected",
            rejected(
                lambda: estimator.predict_proba(
                    x,
                    role="synthetic",
                    outer_fold=fold % 3 + 1
                )
            )
        )

        guard_profiles.append({
            "estimator": estimator_id,
            "outer_fold": fold,
            "role": "synthetic_wrong_fold",
            "status": "REJECTED"
        })

        model_profiles.append({
            "estimator": estimator_id,
            "outer_fold": fold,
            "features": len(estimator.feature_columns),
            "training_records": EXPECTED[fold],
            "synthetic_records": len(x),
            "maximum_repeat_difference": float(
                np.max(np.abs(p1 - p2))
            ),
            "status": "VALIDATED"
        })

        print(f"{prefix} | Loaded=PASS | Synthetic=PASS")


# ----------------------------------------------------------
# 8. Artifact preservation
# ----------------------------------------------------------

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


# ----------------------------------------------------------
# 9. Save integration evidence
# ----------------------------------------------------------

save_csv(
    TABLES / "03_error_estimator_profiles.csv",
    model_profiles
)

save_csv(
    TABLES / "03_matched_feature_contract.csv",
    feature_profiles
)

save_csv(
    TABLES / "03_error_prediction_guard_checks.csv",
    guard_profiles
)

save_csv(
    TABLES / "03_model_provenance_evidence.csv",
    provenance
)

save_csv(
    TABLES / "03_feature_utility_interfaces.csv",
    interfaces
)

save_csv(
    TABLES / "03_validation_checks.csv",
    CHECKS
)

save_json(
    CONFIG / "03_error_estimator_inference_contract.json",
    {
        "research_name": "DSHC",
        "primary_comparison": ["E03", "E04"],
        "primary_metric": "average_precision",
        "primary_error_target": "child_exact_set_error",
        "additional_defect_feature": DEFECT_FEATURE,
        "registered_models": model_registry,
        "synthetic_numerical_inference_validated": True,
        "shared_feature_scaling_verified": True,
        "operational_feature_reconstruction_completed": False,
        "oracle_inputs_allowed": False,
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
    "03_independent_error_estimator_manifest.json",
    {
        "status": "COMPLETED",
        "frozen_artifacts_verified": 422,
        "models_loaded": len(model_profiles),
        "matched_feature_profiles": len(feature_profiles),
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
# 10. Compact summary
# ----------------------------------------------------------

print("\n" + "=" * 72)
print("03 | FINAL ERROR ESTIMATOR INTEGRATION SUMMARY")
print("=" * 72)

print("Frozen artifacts verified    : 422")
print(f"Error estimators deserialized : {len(model_profiles)}/6")
print(f"Matched feature profiles     : {len(feature_profiles)}")
print(f"Synthetic model-record pairs : {len(model_profiles) * 4}")
print(f"Prediction guard checks      : {len(guard_profiles)}")
print(f"Feature utility interfaces   : {len(interfaces)}")
print(f"Validation checks            : {len(CHECKS)}")
print("Failed validation checks     : 0")

print("\nRESEARCH STATUS")
print("Original E03/E04 models      : REUSED")
print("Model provenance            : VERIFIED")
print("Canonical feature schemas   : VALIDATED")
print("Matched scaling             : IDENTICAL")
print("Synthetic numerical inference: VALIDATED")
print("Operational feature adapter  : PENDING")
print("Additional model training    : NO")
print("Primary hypothesis H2        : UNTESTED")
print("Independent prediction       : BLOCKED")
print("Reserved calibration access  : BLOCKED")
print("Outer test access            : BLOCKED")
print("Frozen artifacts modified    : NO")

print("\n" + "=" * 72)
print("03 | ERROR ESTIMATOR INTEGRATION COMPLETED")
print("=" * 72)
