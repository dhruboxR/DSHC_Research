import hashlib
import json
import sys

from pathlib import Path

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

sys.path.insert(0, str(BASE / "scripts"))

from dshc_training_preprocessing import (
    restore_full_probabilities,
    threshold_probabilities
)


KEYS = [
    "requirementID",
    "projectID",
    "leakage_group"
]

EXPECTED = {
    1: {"train": 860, "calibration": 304, "test": 562},
    2: {"train": 934, "calibration": 285, "test": 507},
    3: {"train": 779, "calibration": 290, "test": 657}
}

SYNTHETIC_TEXTS = (
    "The system shall display the account.",
    "The application shall encrypt stored records.",
    "The service should respond within two seconds.",
    "The system shall export a report."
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


def rejected(function):

    try:
        function()

    except (PermissionError, ValueError):
        return True

    return False


# ----------------------------------------------------------
# Reusable partition-validation interface
# ----------------------------------------------------------

class PartitionBoundAdapter:

    def __init__(self, partitions):

        self.partitions = partitions

    def validate_metadata(self, fold, role, metadata):

        if fold not in [1, 2, 3]:
            raise ValueError("Invalid outer fold.")

        if role not in ["train", "calibration", "test"]:
            raise PermissionError("Invalid partition role.")

        if metadata.columns.tolist() != KEYS:
            raise ValueError("Metadata schema mismatch.")

        if metadata.isna().any().any():
            raise ValueError("Missing partition metadata.")

        if metadata.duplicated("requirementID").any():
            raise PermissionError("Duplicate requirements.")

        expected = self.partitions[(fold, role)]

        actual = (
            metadata.astype(str)
            .sort_values("requirementID")
            .reset_index(drop=True)
        )

        if not actual.equals(expected):

            raise PermissionError(
                "Partition membership or alignment mismatch."
            )

        return True

    def predict_independent(self, *args, **kwargs):

        # Empirical execution requires a separate authorized
        # loader and prediction implementation.

        raise PermissionError(
            "Independent prediction is not authorized."
        )

    def predict_synthetic(
        self, model, model_id, role="synthetic"
    ):

        if role != "synthetic":
            raise PermissionError(
                "Only fixed synthetic inference permitted."
            )

        if not model._fitted:
            raise RuntimeError("Model not fitted.")

        texts = list(SYNTHETIC_TEXTS)

        n = len(texts)

        if model_id == "B02":

            x = model.transformer.estimator.transform(
                texts
            )

            active = np.flatnonzero(model.trainable)

            p = np.empty(
                (n, len(active)),
                dtype=float
            )

            for column, j in enumerate(active):

                p[:, column] = (
                    model.models[int(j)]
                    .predict_proba(x)[:, 1]
                )

            probabilities = restore_full_probabilities(
                p,
                model.profile,
                n
            )

            predictions = threshold_probabilities(
                probabilities, 0.5
            )

            return probabilities, predictions

        if model_id == "D02":

            if model.estimator is None:

                probabilities = np.full(
                    n,
                    model.prevalence
                )

            else:

                x = model.transformer.estimator.transform(
                    texts
                )

                probabilities = (
                    model.estimator.predict_proba(x)[:, 1]
                )

            predictions = (
                probabilities >= 0.5
            ).astype(int)

            return probabilities, predictions

        raise ValueError("Unknown model identity.")


def main():

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
    print("02C | PARTITION-BOUND INFERENCE ADAPTER")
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
        "Frozen inventory count",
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
    # 2. Previous integration contracts
    # ------------------------------------------------------

    contract_path = (
        CONFIG /
        "02A_reconciled_final_base_model_contract.json"
    )

    inference_path = (
        CONFIG /
        "02B_base_model_inference_contract.json"
    )

    previous_manifest_path = (
        VALIDATED /
        "02B_guarded_base_model_inference_manifest.json"
    )

    for path in [
        contract_path,
        inference_path,
        previous_manifest_path
    ]:
        register(path)

    contract = json.loads(contract_path.read_text())

    inference = json.loads(inference_path.read_text())

    manifest = json.loads(
        previous_manifest_path.read_text()
    )

    matches = [
        item for item in manifest["artifacts"]
        if item["path"] == relative(inference_path)
    ]

    check(
        "Previous inference contract checksum",
        len(matches) == 1
        and matches[0]["sha256"] == sha256(inference_path)
    )

    check(
        "Previous synthetic validation completed",
        inference["synthetic_component_inference_validated"]
        is True
    )

    check(
        "Six verified models available",
        contract["verified_final_model_artifacts"] == 6
    )

    for previous in [contract, inference]:

        for key in [
            "additional_training_authorized",
            "independent_prediction_authorized",
            "reserved_calibration_access_authorized",
            "outer_test_access_authorized"
        ]:

            check(
                f"Protected authorization: {key}",
                previous[key] is False
            )

    for name in [
        "dshc_logistic_baseline.py",
        "dshc_defect_baselines.py",
        "dshc_training_preprocessing.py"
    ]:

        path = BASE / "scripts" / name

        register(path)

        check(
            f"Original utility unchanged: {name}",
            inference["source_artifacts"][
                relative(path)
            ] == sha256(path)
        )

    # ------------------------------------------------------
    # 3. Metadata-only partition recovery
    # ------------------------------------------------------

    partition_path, = FROZEN.rglob(
        "05_outer_partition_assignments.csv"
    )

    primary_path, = FROZEN.rglob(
        "04_primary_population_retained.csv"
    )

    register(partition_path)
    register(primary_path)

    primary = pd.read_csv(
        primary_path,
        usecols=["requirementID", "projectID"],
        dtype=str,
        keep_default_na=False
    )

    check(
        "Primary population identities",
        len(primary) == 1726
        and primary["requirementID"].is_unique
    )

    outer = pd.read_csv(
        partition_path,
        usecols=[
            "fold",
            "partition",
            *KEYS
        ],
        dtype=str,
        keep_default_na=False
    )

    outer = outer.loc[
        outer["requirementID"].isin(
            primary["requirementID"]
        )
    ].copy()

    primary_projects = primary.set_index(
        "requirementID"
    )["projectID"]

    check(
        "Primary project alignment",
        outer["projectID"].eq(
            outer["requirementID"].map(primary_projects)
        ).all()
    )

    partitions = {}
    partition_profiles = []

    for fold in [1, 2, 3]:

        for role in ["train", "calibration", "test"]:

            subset = (
                outer.loc[
                    outer["fold"].eq(str(fold))
                    & outer["partition"].eq(role),
                    KEYS
                ]
                .sort_values("requirementID")
                .reset_index(drop=True)
            )

            check(
                f"Fold {fold}/{role}: partition size",
                len(subset) == EXPECTED[fold][role]
            )

            check(
                f"Fold {fold}/{role}: unique requirements",
                subset["requirementID"].is_unique
            )

            partitions[(fold, role)] = subset

            partition_profiles.append({
                "outer_fold": fold,
                "role": role,
                "records": len(subset),
                "projects": subset["projectID"].nunique(),
                "components": subset["leakage_group"].nunique()
            })

        pairs = [
            ("train", "calibration"),
            ("train", "test"),
            ("calibration", "test")
        ]

        for left, right in pairs:

            for column in KEYS:

                check(
                    f"Fold {fold}/{left}/{right}/{column}: isolation",
                    set(
                        partitions[(fold, left)][column]
                    ).isdisjoint(
                        partitions[(fold, right)][column]
                    )
                )

    adapter = PartitionBoundAdapter(partitions)

    # ------------------------------------------------------
    # 4. Partition guard validation
    # ------------------------------------------------------

    guards = []

    for (fold, role), metadata in partitions.items():

        check(
            f"{fold}/{role}: valid metadata accepted",
            adapter.validate_metadata(
                fold, role, metadata
            )
        )

        duplicate = pd.concat([
            metadata, metadata.iloc[[0]]
        ], ignore_index=True)

        missing = metadata.iloc[1:].copy()

        altered = metadata.copy()

        altered.loc[
            altered.index[0], "requirementID"
        ] = "invalid_synthetic_id"

        invalid_cases = [
            ("duplicate_identity", duplicate),
            ("missing_identity", missing),
            ("altered_identity", altered),
            (
                "unexpected_column",
                metadata.assign(gold_outcome=0)
            )
        ]

        for name, invalid in invalid_cases:

            check(
                f"{fold}/{role}: reject {name}",
                rejected(
                    lambda: adapter.validate_metadata(
                        fold, role, invalid
                    )
                )
            )

            guards.append({
                "outer_fold": fold,
                "role": role,
                "test": name,
                "status": "REJECTED"
            })

        wrong_role = (
            "test" if role != "test"
            else "train"
        )

        check(
            f"{fold}/{role}: wrong partition rejected",
            rejected(
                lambda: adapter.validate_metadata(
                    fold, wrong_role, metadata
                )
            )
        )

        guards.append({
            "outer_fold": fold,
            "role": role,
            "test": "wrong_partition",
            "status": "REJECTED"
        })

    # ------------------------------------------------------
    # 5. Exact model training identity validation
    # ------------------------------------------------------

    model_profiles = []
    registry = contract["registered_models"]

    check(
        "Unique final model identities",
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

    for row in registry:

        model_id = row["model_id"]
        fold = int(row["outer_fold"])

        prefix = f"{model_id}/Fold {fold}"

        path = (ROOT / row["model_path"]).resolve()

        check(
            f"{prefix}: verified model path",
            path.is_relative_to(BASE.resolve())
            and row["status"] == "VERIFIED"
        )

        register(path)

        check(
            f"{prefix}: model checksum",
            sha256(path) == row["model_sha256"]
        )

        model = joblib.load(path)

        training = partitions[(fold, "train")]

        transformer = model.transformer

        fitted_metadata = {
            "requirementID": transformer._fit_ids,
            "projectID": transformer._fit_projects,
            "leakage_group": transformer._fit_groups
        }

        for column in KEYS:

            check(
                f"{prefix}: exact training {column}",
                set(map(str, fitted_metadata[column]))
                == set(training[column])
            )

            if model_id == "D02":

                check(
                    f"{prefix}: defect training {column}",
                    set(
                        map(str, model.fit_metadata[column])
                    ) == set(training[column])
                )

        check(
            f"{prefix}: exact fitted requirement order",
            tuple(map(str, transformer._fit_order))
            == tuple(training["requirementID"])
        )

        # Target-free synthetic inference through adapter.

        p, predictions = adapter.predict_synthetic(
            model, model_id
        )

        expected_shape = (
            (len(SYNTHETIC_TEXTS), 49)
            if model_id == "B02"
            else (len(SYNTHETIC_TEXTS),)
        )

        check(
            f"{prefix}: synthetic output dimensions",
            p.shape == expected_shape
        )

        check(
            f"{prefix}: probability validity",
            np.isfinite(p).all()
            and ((p >= 0) & (p <= 1)).all()
        )

        check(
            f"{prefix}: binary predictions",
            predictions.shape == expected_shape
            and np.isin(predictions, [0, 1]).all()
        )

        for role in ["calibration", "test"]:

            check(
                f"{prefix}: independent execution blocked",
                rejected(
                    lambda: adapter.predict_independent(
                        model, fold, role
                    )
                )
            )

            check(
                f"{prefix}: synthetic role guard",
                rejected(
                    lambda: adapter.predict_synthetic(
                        model, model_id, role
                    )
                )
            )

            guards.append({
                "outer_fold": fold,
                "model_id": model_id,
                "role": role,
                "test": "independent_execution",
                "status": "REJECTED"
            })

            guards.append({
                "outer_fold": fold,
                "model_id": model_id,
                "role": role,
                "test": "synthetic_role_guard",
                "status": "REJECTED"
            })

        model_profiles.append({
            "model_id": model_id,
            "outer_fold": fold,
            "training_records": len(training),
            "exact_training_identity": True,
            "exact_project_identity": True,
            "exact_component_identity": True,
            "exact_training_order": True,
            "synthetic_records": len(SYNTHETIC_TEXTS),
            "output_dimensions": (
                49 if model_id == "B02" else 1
            ),
            "status": "VALIDATED"
        })

        print(
            f"{prefix} | Training identities=PASS "
            "| Adapter=PASS"
        )

    # ------------------------------------------------------
    # 6. Artifact preservation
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
    # 7. Save validated outputs
    # ------------------------------------------------------

    save_csv(
        TABLES / "02C_partition_profiles.csv",
        partition_profiles
    )

    save_csv(
        TABLES / "02C_exact_model_training_identities.csv",
        model_profiles
    )

    save_csv(
        TABLES / "02C_partition_guard_checks.csv",
        guards
    )

    save_csv(
        TABLES / "02C_validation_checks.csv",
        CHECKS
    )

    save_json(
        CONFIG / "02C_partition_bound_inference_contract.json",
        {
            "research_name": "DSHC",
            "primary_classifier": "B02",
            "primary_defect_predictor": "D02",
            "primary_defect": "non_conformance",
            "verified_models": 6,
            "verified_partition_populations": 9,
            "exact_training_identities_verified": True,
            "target_free_synthetic_adapter_validated": True,
            "metadata_partition_guards_validated": True,
            "original_model_guards_modified": False,
            "reserved_requirement_text_loaded": False,
            "gold_outcomes_loaded": False,
            "additional_training_authorized": False,
            "independent_prediction_authorized": False,
            "reserved_calibration_access_authorized": False,
            "outer_test_access_authorized": False,
            "authorized_empirical_loader_implemented": False,
            "hypotheses_tested": False,
            "source_artifacts": SOURCES
        }
    )

    save_json(
        VALIDATED /
        "02C_partition_bound_inference_manifest.json",
        {
            "status": "COMPLETED",
            "frozen_artifacts_verified": 422,
            "models_verified": len(model_profiles),
            "partition_populations": len(partitions),
            "guard_checks": len(guards),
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
            "reserved_requirement_text_loaded": False,
            "gold_outcomes_loaded": False
        }
    )

    # ------------------------------------------------------
    # 8. Compact summary
    # ------------------------------------------------------

    print("\n" + "=" * 72)
    print("02C | FINAL PARTITION-BOUND INFERENCE SUMMARY")
    print("=" * 72)

    print("Frozen artifacts verified    : 422")
    print(f"Partition populations        : {len(partitions)}")
    print(f"Exact model training matches : {len(model_profiles)}/6")
    print(f"Partition guard checks       : {len(guards)}")
    print(f"Validation checks            : {len(CHECKS)}")
    print("Failed validation checks     : 0")

    print("\nRESEARCH STATUS")
    print("Base model provenance        : VALIDATED")
    print("Exact training identities    : VALIDATED")
    print("Partition metadata guards    : VALIDATED")
    print("Target-free synthetic adapter: VALIDATED")
    print("Empirical inference loader   : PENDING")
    print("Original model guards        : PRESERVED")
    print("Additional model training    : NO")
    print("Reserved requirement text    : NOT LOADED")
    print("Gold outcomes                : NOT LOADED")
    print("Independent prediction       : BLOCKED")
    print("Reserved calibration access  : BLOCKED")
    print("Outer test access            : BLOCKED")
    print("Frozen artifacts modified    : NO")

    print("\n" + "=" * 72)
    print("02C | PARTITION-BOUND INFERENCE COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
