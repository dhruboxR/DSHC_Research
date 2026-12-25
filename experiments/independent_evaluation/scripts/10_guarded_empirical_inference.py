from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path.cwd()

WORK = ROOT / "experiments/independent_evaluation"

CONFIG = WORK / "configs"
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

RELEASE_HASH = (
    "a109f60d8e1aec0cf51440acf0724379"
    "ab0724a81796bf8dbb37790d8d81511b"
)

KEYS = [
    "requirementID",
    "projectID",
    "leakage_group"
]

CHECKS = []
SAVED = []


# ----------------------------------------------------------
# 1. General utilities
# ----------------------------------------------------------

def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        Path(path).read_text()
    )


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed
    })

    if not passed:

        raise RuntimeError(name)


def rejected(callback):

    try:

        callback()

    except (
        PermissionError,
        ValueError
    ):

        return True

    return False


def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=2)
        + "\n"
    )

    SAVED.append(path)


def save_csv(path, frame):

    frame.to_csv(path, index=False)

    SAVED.append(path)


def normalize_metadata(frame):

    if frame.columns.tolist() != KEYS:

        raise ValueError("Invalid metadata schema")

    if (
        frame.isna().any().any()
        or frame.astype(str).eq("").any().any()
    ):

        raise ValueError("Missing metadata")

    if frame["requirementID"].duplicated().any():

        raise PermissionError("Duplicate requirements")

    return (
        frame.astype(str)
        .sort_values("requirementID")
        .reset_index(drop=True)
    )


# ----------------------------------------------------------
# 2. Frozen integrity
# ----------------------------------------------------------

def verify_frozen():

    release_path = (
        FREEZE / "DSHC_v1_release_manifest.json"
    )

    check(
        "Frozen release manifest",
        sha256(release_path) == RELEASE_HASH
    )

    inventory = read_json(
        release_path
    )["artifacts"]

    check(
        "Frozen artifact count",
        len(inventory) == 422
    )

    for item in inventory:

        path = FREEZE / item["path"]

        check(
            f"Frozen checksum: {item['path']}",
            path.is_file()
            and sha256(path) == item["sha256"]
        )

    return inventory


def locate_frozen(filename, inventory):

    matches = [
        item
        for item in inventory
        if Path(item["path"]).name == filename
    ]

    check(
        f"Registered source: {filename}",
        len(matches) == 1
    )

    item = matches[0]

    return {
        "path": str(
            FREEZE / item["path"]
        ),
        "sha256": item["sha256"]
    }


# ----------------------------------------------------------
# 3. Partition-bound empirical loader
# ----------------------------------------------------------

class GuardedEmpiricalLoader:

    def __init__(
        self,
        registry,
        partitions,
        classification_columns,
        linguistic_columns,
        authorization_path,
        authorization_sha256,
        guard_contract_path,
        prediction_root,
        mode="EMPIRICAL",
        calibration_lock_path=None
    ):

        if mode not in [
            "EMPIRICAL",
            "SYNTHETIC"
        ]:

            raise ValueError("Invalid loader mode")

        self.registry = registry

        self.partitions = {
            key: normalize_metadata(value)
            for key, value in partitions.items()
        }

        self.classification_columns = list(
            classification_columns
        )

        self.linguistic_columns = list(
            linguistic_columns
        )

        self.authorization_path = Path(
            authorization_path
        )

        self.authorization_sha256 = (
            authorization_sha256
        )

        self.guard_contract_path = (
            Path(guard_contract_path)
            if guard_contract_path is not None
            else None
        )

        self.prediction_root = Path(
            prediction_root
        ).resolve()

        self.mode = mode

        self.calibration_lock_path = (
            Path(calibration_lock_path)
            if calibration_lock_path is not None
            else None
        )

        self.prediction_locks = {}

        self.content_reads = 0


    # ------------------------------------------------------
    # Authorization checks
    # ------------------------------------------------------

    def authorize(self, fold, role, operation):

        if fold not in [1, 2, 3]:

            raise ValueError("Invalid outer fold")

        if role not in ["calibration", "test"]:

            raise PermissionError(
                "Unauthorized partition role"
            )

        if (fold, role) not in self.partitions:

            raise PermissionError(
                "Partition not registered"
            )

        if operation not in [
            "operational_inputs",
            "evaluation_targets"
        ]:

            raise PermissionError(
                "Unknown evaluation operation"
            )

        if not self.authorization_sha256:

            raise PermissionError(
                "No approved authorization checksum"
            )

        if not self.authorization_path.is_file():

            raise PermissionError(
                "Execution authorization unavailable"
            )

        if (
            sha256(self.authorization_path)
            != self.authorization_sha256
        ):

            raise PermissionError(
                "Authorization checksum mismatch"
            )

        auth = read_json(
            self.authorization_path
        )

        expected_kind = (
            "CALIBRATION_ONLY"
            if role == "calibration"
            else "OUTER_TEST_ONLY"
        )

        if not (
            auth.get("research_name") == "DSHC"
            and auth.get("mode") == self.mode
            and auth.get("access_kind") == expected_kind
            and auth.get("researcher_explicit_approval") is True
            and auth.get("independent_prediction_authorized") is True
            and auth.get("additional_model_training_authorized") is False
            and auth.get("permitted_roles") == [role]
            and fold in auth.get("permitted_outer_folds", [])
            and auth.get("operations", {}).get(operation) is True
        ):

            raise PermissionError(
                "Execution scope not authorized"
            )

        if self.guard_contract_path is None:

            raise PermissionError(
                "Missing loader contract"
            )

        if (
            auth.get("guard_contract_sha256")
            != sha256(self.guard_contract_path)
        ):

            raise PermissionError(
                "Loader contract checksum mismatch"
            )

        if self.mode == "EMPIRICAL":

            guard = read_json(
                self.guard_contract_path
            )

            if (
                guard.get("loader_source_sha256")
                != sha256(Path(__file__))
            ):

                raise PermissionError(
                    "Guard implementation changed"
                )

            if (
                auth.get("frozen_release_sha256")
                != RELEASE_HASH
            ):

                raise PermissionError(
                    "Frozen release authorization mismatch"
                )

        if role == "test":

            self.verify_calibration_lock(auth)

        return True


    # ------------------------------------------------------
    # Require completed and locked calibration
    # ------------------------------------------------------

    def verify_calibration_lock(self, auth):

        path = self.calibration_lock_path

        if path is None or not path.is_file():

            raise PermissionError(
                "Calibration completion lock unavailable"
            )

        if (
            sha256(path)
            != auth.get("calibration_completion_sha256")
        ):

            raise PermissionError(
                "Calibration completion checksum mismatch"
            )

        manifest = read_json(path)

        if (
            manifest.get("status") != "CALIBRATION_LOCKED"
            or manifest.get("completed_outer_folds")
            != [1, 2, 3]
            or manifest.get("outer_test_outcomes_loaded")
            is not False
        ):

            raise PermissionError(
                "Calibration completion not established"
            )

        artifacts = manifest.get(
            "exported_artifacts", []
        )

        if not artifacts:

            raise PermissionError(
                "Empty calibration artifact register"
            )

        for item in artifacts:

            artifact = Path(item["path"])

            if not artifact.is_absolute():

                artifact = ROOT / artifact

            if (
                not artifact.is_file()
                or sha256(artifact) != item["sha256"]
            ):

                raise PermissionError(
                    "Calibration artifact checksum mismatch"
                )


    # ------------------------------------------------------
    # Exact partition metadata validation
    # ------------------------------------------------------

    def validate_metadata(
        self,
        fold,
        role,
        metadata
    ):

        if (fold, role) not in self.partitions:

            raise PermissionError(
                "Unknown partition"
            )

        actual = normalize_metadata(metadata)

        expected = self.partitions[(fold, role)]

        if not actual.equals(expected):

            raise PermissionError(
                "Partition membership mismatch"
            )

        return True


    # ------------------------------------------------------
    # Internal restricted source reading
    # ------------------------------------------------------

    def _read_selected(
        self,
        source,
        metadata,
        columns
    ):

        record = self.registry[source]

        path = Path(record["path"])

        if sha256(path) != record["sha256"]:

            raise PermissionError(
                "Source artifact checksum mismatch"
            )

        ids = set(metadata["requirementID"])

        self.content_reads += 1

        pieces = []

        # Only requested columns and authorized
        # requirement identities are returned.

        for chunk in pd.read_csv(
            path,
            usecols=columns,
            dtype=str,
            keep_default_na=False,
            chunksize=4096
        ):

            selected = chunk.loc[
                chunk["requirementID"].isin(ids),
                columns
            ].copy()

            if not selected.empty:

                pieces.append(selected)

        if not pieces:

            raise PermissionError(
                "Authorized records unavailable"
            )

        selected = pd.concat(
            pieces,
            ignore_index=True
        )

        if selected["requirementID"].duplicated().any():

            raise PermissionError(
                "Duplicate source requirements"
            )

        if set(selected["requirementID"]) != ids:

            raise PermissionError(
                "Incomplete source alignment"
            )

        selected = (
            selected
            .set_index("requirementID")
            .loc[metadata["requirementID"]]
            .reset_index()
        )

        if "projectID" in selected.columns:

            if not (
                selected["projectID"].tolist()
                == metadata["projectID"].tolist()
            ):

                raise PermissionError(
                    "Source project alignment mismatch"
                )

        return selected


    # ------------------------------------------------------
    # Operational input API
    # ------------------------------------------------------

    def load_operational(self, fold, role):

        self.authorize(
            fold,
            role,
            "operational_inputs"
        )

        metadata = self.partitions[
            (fold, role)
        ].copy()

        text = self._read_selected(
            "text",
            metadata,
            [
                "requirementID",
                "projectID",
                "requirementText"
            ]
        )

        linguistic = self._read_selected(
            "features",
            metadata,
            [
                "requirementID",
                *self.linguistic_columns
            ]
        )

        features = linguistic[
            self.linguistic_columns
        ].astype(float)

        if not np.isfinite(
            features.to_numpy()
        ).all():

            raise ValueError(
                "Nonfinite linguistic features"
            )

        if text["requirementText"].str.strip().eq("").any():

            raise ValueError(
                "Empty requirement text"
            )

        return {
            "outer_fold": fold,
            "role": role,

            "metadata": metadata,

            "texts":
                text["requirementText"].tolist(),

            "linguistic_features": features
        }


    # ------------------------------------------------------
    # Prediction locking
    # ------------------------------------------------------

    def lock_predictions(
        self,
        fold,
        role,
        prediction_path
    ):

        self.authorize(
            fold,
            role,
            "operational_inputs"
        )

        path = Path(
            prediction_path
        ).resolve()

        if not path.is_relative_to(
            self.prediction_root
        ):

            raise PermissionError(
                "Prediction path outside registered directory"
            )

        if (fold, role) in self.prediction_locks:

            raise PermissionError(
                "Predictions already locked"
            )

        predictions = pd.read_csv(
            path,
            dtype={
                key: str
                for key in KEYS
            }
        )

        required = [
            *KEYS,
            "outer_fold",
            "role",
            "D02_probability",
            "E03_probability",
            "E04_probability"
        ]

        if not set(required).issubset(
            predictions.columns
        ):

            raise ValueError(
                "Incomplete prediction schema"
            )

        forbidden = {
            "child_exact_set_error",
            "non_conformance",
            *self.classification_columns
        }

        if forbidden.intersection(
            predictions.columns
        ):

            raise PermissionError(
                "Gold outcomes present in predictions"
            )

        self.validate_metadata(
            fold,
            role,
            predictions[KEYS]
        )

        if not (
            predictions["outer_fold"].eq(fold).all()
            and predictions["role"].eq(role).all()
        ):

            raise PermissionError(
                "Prediction partition label mismatch"
            )

        values = predictions[[
            "D02_probability",
            "E03_probability",
            "E04_probability"
        ]].to_numpy(dtype=float)

        if not (
            np.isfinite(values).all()
            and np.all((values >= 0) & (values <= 1))
        ):

            raise ValueError(
                "Invalid prediction probabilities"
            )

        receipt = {
            "outer_fold": fold,
            "role": role,
            "records": len(predictions),
            "path": str(path),
            "sha256": sha256(path)
        }

        self.prediction_locks[
            (fold, role)
        ] = receipt

        return dict(receipt)


    # ------------------------------------------------------
    # Outcome access API
    # ------------------------------------------------------

    def load_targets(self, fold, role):

        self.authorize(
            fold,
            role,
            "evaluation_targets"
        )

        receipt = self.prediction_locks.get(
            (fold, role)
        )

        if receipt is None:

            raise PermissionError(
                "Predictions must be locked before outcomes"
            )

        if (
            sha256(receipt["path"])
            != receipt["sha256"]
        ):

            raise PermissionError(
                "Locked predictions changed"
            )

        metadata = self.partitions[
            (fold, role)
        ].copy()

        classification = self._read_selected(
            "classification",
            metadata,
            [
                "requirementID",
                "projectID",
                *self.classification_columns
            ]
        )

        defect = self._read_selected(
            "defect",
            metadata,
            [
                "requirementID",
                "projectID",
                "non_conformance"
            ]
        )

        classification_targets = classification[
            self.classification_columns
        ].astype(float)

        defect_targets = defect[
            "non_conformance"
        ].astype(float)

        if not np.isin(
            classification_targets.to_numpy(),
            [0, 1]
        ).all():

            raise ValueError(
                "Invalid classification targets"
            )

        if not np.isin(
            defect_targets.to_numpy(),
            [0, 1]
        ).all():

            raise ValueError(
                "Invalid defect targets"
            )

        children = [
            name
            for name in self.classification_columns
            if name.startswith("child__")
        ]

        if not (
            classification_targets[children]
            .sum(axis=1)
            .gt(0)
            .all()
        ):

            raise ValueError(
                "Empty primary gold child set"
            )

        return {
            "metadata": metadata,

            "classification_targets":
                classification_targets.astype(int),

            "defect_targets":
                defect_targets.astype(int),

            "prediction_receipt": dict(receipt)
        }


# ----------------------------------------------------------
# 4. Recover actual partition metadata
# ----------------------------------------------------------

def recover_empirical_registry(inventory):

    partition_contract = read_json(
        CONFIG /
        "01A_final_partition_contract.json"
    )

    outer_path = ROOT / partition_contract[
        "outer_partition_source"
    ]

    primary_path = ROOT / partition_contract[
        "primary_population_source"
    ]

    check(
        "Outer assignment integrity",
        sha256(outer_path)
        == partition_contract["outer_partition_sha256"]
    )

    check(
        "Primary population integrity",
        sha256(primary_path)
        == partition_contract["primary_population_sha256"]
    )

    # Read metadata columns only.

    primary = pd.read_csv(
        primary_path,
        usecols=["requirementID"],
        dtype=str
    )

    check(
        "Primary population identities",
        len(primary) == 1726
        and primary["requirementID"].is_unique
    )

    outer = pd.read_csv(
        outer_path,
        usecols=[
            "fold",
            "partition",
            *KEYS
        ],
        dtype=str
    )

    outer = outer.loc[
        outer["requirementID"].isin(
            primary["requirementID"]
        )
    ].copy()

    partitions = {}

    profiles = []

    for fold in [1, 2, 3]:

        current = outer.loc[
            outer["fold"] == str(fold)
        ]

        for role in [
            "train",
            "calibration",
            "test"
        ]:

            metadata = normalize_metadata(
                current.loc[
                    current["partition"] == role,
                    KEYS
                ].copy()
            )

            partitions[(fold, role)] = metadata

            profiles.append({
                "outer_fold": fold,
                "role": role,
                "records": len(metadata),

                "projects":
                    metadata["projectID"].nunique(),

                "components":
                    metadata["leakage_group"].nunique()
            })

        for first, second in [
            ("train", "calibration"),
            ("train", "test"),
            ("calibration", "test")
        ]:

            for key in KEYS:

                check(
                    f"Partition isolation: {fold}/{first}/{second}/{key}",
                    set(
                        partitions[(fold, first)][key]
                    ).isdisjoint(
                        partitions[(fold, second)][key]
                    )
                )

    profiles = pd.DataFrame(profiles)

    expected_counts = {
        "train": 2573,
        "calibration": 879,
        "test": 1726
    }

    for role, count in expected_counts.items():

        check(
            f"Registered population count: {role}",
            profiles.loc[
                profiles["role"] == role,
                "records"
            ].sum() == count
        )

    all_test = pd.concat([
        partitions[(fold, "test")]
        for fold in [1, 2, 3]
    ])

    check(
        "Each primary requirement tested exactly once",
        all_test["requirementID"].is_unique
        and set(all_test["requirementID"])
        == set(primary["requirementID"])
    )

    taxonomy_path = locate_frozen(
        "03_hierarchical_taxonomy.json",
        inventory
    )

    feature_path = locate_frozen(
        "07_text_feature_definition.json",
        inventory
    )

    taxonomy = read_json(
        taxonomy_path["path"]
    )

    definition = read_json(
        feature_path["path"]
    )

    classification_columns = (
        taxonomy["parent_target_columns"]
        + taxonomy["child_target_columns"]
    )

    linguistic_columns = definition[
        "feature_columns"
    ]

    check(
        "Classification schema dimensions",
        len(classification_columns) == 49
    )

    check(
        "Linguistic schema dimensions",
        len(linguistic_columns) == 29
    )

    registry = {
        "text": {
            "path": str(primary_path),
            "sha256": sha256(primary_path)
        },

        "features": locate_frozen(
            "07_primary_text_control_features.csv",
            inventory
        ),

        "classification": locate_frozen(
            "03_primary_hierarchical_targets.csv",
            inventory
        ),

        "defect": locate_frozen(
            "03_primary_provisional_defect_targets.csv",
            inventory
        )
    }

    return (
        registry,
        partitions,
        classification_columns,
        linguistic_columns,
        profiles
    )


# ----------------------------------------------------------
# 5. Synthetic access-control validation
# ----------------------------------------------------------

def validate_synthetic_loader(
    classification_columns,
    linguistic_columns
):

    with TemporaryDirectory(
        prefix="dshc_guarded_loader_"
    ) as temporary:

        directory = Path(temporary)

        metadata = pd.DataFrame({
            "requirementID": ["SYN001", "SYN002"],
            "projectID": ["PROJECT_A", "PROJECT_B"],
            "leakage_group": ["GROUP_A", "GROUP_B"]
        })

        metadata = normalize_metadata(metadata)

        other = pd.DataFrame({
            "requirementID": ["SYN003", "SYN004"],
            "projectID": ["PROJECT_C", "PROJECT_D"],
            "leakage_group": ["GROUP_C", "GROUP_D"]
        })

        other = normalize_metadata(other)

        partitions = {
            (1, "calibration"): metadata,
            (1, "test"): other
        }

        all_metadata = pd.concat(
            [metadata, other],
            ignore_index=True
        )

        text = all_metadata.copy()

        text["requirementText"] = [
            "The system shall respond.",
            "The application must recover.",
            "Synthetic test text one.",
            "Synthetic test text two."
        ]

        features = all_metadata[
            ["requirementID"]
        ].copy()

        for column in linguistic_columns:

            features[column] = 0.0

        classification = all_metadata[
            ["requirementID", "projectID"]
        ].copy()

        for column in classification_columns:

            classification[column] = 0

        classification[
            classification_columns[0]
        ] = 1

        first_child = next(
            name for name in classification_columns
            if name.startswith("child__")
        )

        classification[first_child] = 1

        defect = all_metadata[
            ["requirementID", "projectID"]
        ].copy()

        defect["non_conformance"] = [0, 1, 0, 1]

        registry = {}

        for name, frame in [
            ("text", text),
            ("features", features),
            ("classification", classification),
            ("defect", defect)
        ]:

            path = directory / f"{name}.csv"

            frame.to_csv(
                path,
                index=False
            )

            registry[name] = {
                "path": str(path),
                "sha256": sha256(path)
            }

        contract_path = directory / "guard.json"

        contract_path.write_text(
            json.dumps({"mode": "SYNTHETIC"})
        )

        auth_path = directory / "authorization.json"

        auth = {
            "research_name": "DSHC",

            "mode": "SYNTHETIC",

            "access_kind": "CALIBRATION_ONLY",

            "researcher_explicit_approval": True,

            "independent_prediction_authorized": True,

            "additional_model_training_authorized": False,

            "permitted_roles": ["calibration"],

            "permitted_outer_folds": [1],

            "operations": {
                "operational_inputs": True,
                "evaluation_targets": True
            },

            "guard_contract_sha256":
                sha256(contract_path)
        }

        auth_path.write_text(
            json.dumps(auth)
        )

        loader = GuardedEmpiricalLoader(
            registry,
            partitions,
            classification_columns,
            linguistic_columns,
            auth_path,
            sha256(auth_path),
            contract_path,
            directory,
            mode="SYNTHETIC"
        )

        check(
            "Synthetic test access denied under calibration authorization",
            rejected(
                lambda: loader.load_operational(
                    1, "test"
                )
            )
        )

        check(
            "Outcomes denied before prediction locking",
            rejected(
                lambda: loader.load_targets(
                    1, "calibration"
                )
            )
        )

        check(
            "Denied requests performed no content reads",
            loader.content_reads == 0
        )

        operational = loader.load_operational(
            1,
            "calibration"
        )

        check(
            "Authorized synthetic input count",
            len(operational["texts"]) == 2
        )

        check(
            "Exact synthetic input membership",
            operational["metadata"].equals(metadata)
        )

        check(
            "Operational payload excludes gold",
            set(operational) == {
                "outer_fold",
                "role",
                "metadata",
                "texts",
                "linguistic_features"
            }
        )

        check(
            "Synthetic linguistic schema",
            operational["linguistic_features"].shape
            == (2, 29)
        )

        predictions = metadata.copy()

        predictions["outer_fold"] = 1
        predictions["role"] = "calibration"

        predictions["D02_probability"] = [0.2, 0.8]
        predictions["E03_probability"] = [0.3, 0.7]
        predictions["E04_probability"] = [0.25, 0.75]

        path = directory / "predictions.csv"

        invalid_path = directory / "invalid_predictions.csv"

        invalid = predictions.copy()

        invalid.loc[0, "requirementID"] = "WRONG_ID"

        invalid.to_csv(
            invalid_path,
            index=False
        )

        check(
            "Incorrect prediction identity denied",
            rejected(
                lambda: loader.lock_predictions(
                    1,
                    "calibration",
                    invalid_path
                )
            )
        )

        predictions.to_csv(
            path,
            index=False
        )

        receipt = loader.lock_predictions(
            1,
            "calibration",
            path
        )

        targets = loader.load_targets(
            1,
            "calibration"
        )

        check(
            "Targets available after prediction lock",
            targets["classification_targets"].shape
            == (2, 49)
        )

        check(
            "Defect outcomes aligned",
            targets["defect_targets"].tolist()
            == [0, 1]
        )

        check(
            "Prediction checksum retained",
            receipt["sha256"] == sha256(path)
        )

        check(
            "Second prediction lock denied",
            rejected(
                lambda: loader.lock_predictions(
                    1,
                    "calibration",
                    path
                )
            )
        )

        # Test-only authorization requires a prior
        # calibration-completion manifest.

        test_auth = dict(auth)

        test_auth["access_kind"] = "OUTER_TEST_ONLY"

        test_auth["permitted_roles"] = ["test"]

        test_auth_path = directory / "test_authorization.json"

        test_auth_path.write_text(
            json.dumps(test_auth)
        )

        test_loader = GuardedEmpiricalLoader(
            registry,
            partitions,
            classification_columns,
            linguistic_columns,
            test_auth_path,
            sha256(test_auth_path),
            contract_path,
            directory,
            mode="SYNTHETIC"
        )

        check(
            "Outer test denied before calibration completion",
            rejected(
                lambda: test_loader.load_operational(
                    1,
                    "test"
                )
            )
        )

        lock_path = directory / "calibration_lock.json"

        lock_path.write_text(
            json.dumps({
                "status": "CALIBRATION_LOCKED",
                "completed_outer_folds": [1, 2, 3],
                "outer_test_outcomes_loaded": False,
                "exported_artifacts": [
                    {
                        "path": str(path),
                        "sha256": sha256(path)
                    }
                ]
            })
        )

        test_auth[
            "calibration_completion_sha256"
        ] = sha256(lock_path)

        test_auth_path.write_text(
            json.dumps(test_auth)
        )

        test_loader = GuardedEmpiricalLoader(
            registry,
            partitions,
            classification_columns,
            linguistic_columns,
            test_auth_path,
            sha256(test_auth_path),
            contract_path,
            directory,
            mode="SYNTHETIC",
            calibration_lock_path=lock_path
        )

        test_inputs = test_loader.load_operational(
            1,
            "test"
        )

        check(
            "Authorized synthetic test identities",
            test_inputs["metadata"].equals(other)
        )

        check(
            "Test authorization cannot access calibration",
            rejected(
                lambda: test_loader.load_operational(
                    1,
                    "calibration"
                )
            )
        )

        # Confirm prediction mutation is rejected.

        with path.open("a") as handle:

            handle.write("\n")

        check(
            "Changed locked predictions denied",
            rejected(
                lambda: loader.load_targets(
                    1,
                    "calibration"
                )
            )
        )

        check(
            "Changed calibration artifact denies test access",
            rejected(
                lambda: test_loader.load_operational(
                    1,
                    "test"
                )
            )
        )

        auth_path.write_text(
            json.dumps({
                **auth,
                "researcher_explicit_approval": False
            })
        )

        check(
            "Altered authorization denied",
            rejected(
                lambda: loader.load_operational(
                    1,
                    "calibration"
                )
            )
        )


# ----------------------------------------------------------
# 6. Future empirical loader factory
# ----------------------------------------------------------

def build_empirical_loader(
    role,
    authorization_sha256
):

    if role not in ["calibration", "test"]:

        raise PermissionError(
            "Invalid requested evaluation role"
        )

    contract_path = (
        CONFIG /
        "10_guarded_empirical_inference_contract.json"
    )

    contract = read_json(contract_path)

    if (
        sha256(Path(__file__))
        != contract["loader_source_sha256"]
    ):

        raise PermissionError(
            "Loader implementation checksum mismatch"
        )

    inventory = verify_frozen()

    (
        registry,
        partitions,
        classification_columns,
        linguistic_columns,
        _
    ) = recover_empirical_registry(inventory)

    if registry != contract["registered_sources"]:

        raise PermissionError(
            "Registered empirical sources changed"
        )

    authorization_path = (
        CONFIG /
        f"11_{role}_execution_authorization.json"
    )

    return GuardedEmpiricalLoader(
        registry,
        partitions,
        classification_columns,
        linguistic_columns,
        authorization_path,
        authorization_sha256,
        contract_path,
        WORK / "outputs/predictions/locked",
        mode="EMPIRICAL",

        calibration_lock_path=(
            VALIDATED /
            "phase10_calibration_completion_manifest.json"
        )
    )


# ----------------------------------------------------------
# 7. Main guarded validation
# ----------------------------------------------------------

def main():

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
    print("10 | GUARDED EMPIRICAL INFERENCE INTEGRATION")
    print("=" * 72)

    for directory in [
        CONFIG,
        TABLES,
        VALIDATED
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    inventory = verify_frozen()

    authorization = read_json(
        CONFIG /
        "00_phase9_authorization.json"
    )

    for key in [
        "additional_model_training_authorized",
        "independent_prediction_authorized",
        "reserved_calibration_access_authorized",
        "outer_test_access_authorized",
        "formal_hypothesis_testing_authorized"
    ]:

        check(
            f"Original phase authorization: {key}",
            authorization[key] is False
        )

    manifest09 = read_json(
        VALIDATED /
        "09_end_to_end_synthetic_validation_manifest.json"
    )

    for item in manifest09["exported_artifacts"]:

        check(
            f"09 artifact integrity: {item['path']}",
            sha256(ROOT / item["path"])
            == item["sha256"]
        )

    (
        registry,
        partitions,
        classification_columns,
        linguistic_columns,
        profiles
    ) = recover_empirical_registry(inventory)

    print("\nRegistered primary partition profiles")

    print(
        profiles.to_string(index=False)
    )

    # Actual source registry is connected,
    # but access authorization stays absent.

    empirical_loader = GuardedEmpiricalLoader(
        registry,
        partitions,
        classification_columns,
        linguistic_columns,

        CONFIG /
        "11_calibration_execution_authorization.json",

        None,
        None,

        WORK / "outputs/predictions/locked",

        mode="EMPIRICAL"
    )

    initial_checks = len(CHECKS)

    for fold in [1, 2, 3]:

        for role in ["calibration", "test"]:

            check(
                f"Empirical inputs blocked: {fold}/{role}",
                rejected(
                    lambda: empirical_loader.load_operational(
                        fold,
                        role
                    )
                )
            )

            check(
                f"Empirical outcomes blocked: {fold}/{role}",
                rejected(
                    lambda: empirical_loader.load_targets(
                        fold,
                        role
                    )
                )
            )

    check(
        "No empirical content loading",
        empirical_loader.content_reads == 0
    )

    empirical_guard_checks = (
        len(CHECKS) - initial_checks
    )

    synthetic_start = len(CHECKS)

    validate_synthetic_loader(
        classification_columns,
        linguistic_columns
    )

    synthetic_checks = (
        len(CHECKS) - synthetic_start
    )

    # ------------------------------------------------------
    # 8. Save loader contract
    # ------------------------------------------------------

    contract = {
        "research_name": "DSHC",
        "phase": 9,
        "script": "10",

        "loader_implemented": True,

        "loader_source_sha256":
            sha256(Path(__file__)),

        "registered_sources": registry,

        "registered_primary_records": 1726,

        "registered_calibration_slots": 879,

        "registered_outer_test_slots": 1726,

        "primary_classifier": "B02",

        "primary_defect_predictor": "D02",

        "primary_population": "primary",

        "authorization_policy":
            "SEPARATE_CHECKSUM_BOUND_ROLE_AUTHORIZATION",

        "calibration_authorization_file":
            "11_calibration_execution_authorization.json",

        "outer_test_authorization_file":
            "11_test_execution_authorization.json",

        "calibration_completion_manifest":
            "phase10_calibration_completion_manifest.json",

        "outer_test_requires_locked_calibration": True,

        "prediction_lock_required_for_gold_access": True,

        "operational_gold_inputs_allowed": False,

        "empirical_content_reads": 0,

        "metadata_only_partition_validation": True,

        "source_storage_limitation":
            "Shared CSV files are scanned and filtered to authorized rows; physical partition isolation is not established.",

        "synthetic_access_validation": True,

        "minimum_prediction_lock_schema_validated": True,

        "complete_empirical_model_runner_implemented": False,

        "empirical_calibration_execution_implemented": False,

        "empirical_gold_outcomes_loaded": False,

        "empirical_requirement_text_loaded": False,

        "additional_model_training_authorized": False,

        "independent_prediction_authorized": False,

        "reserved_calibration_access_authorized": False,

        "outer_test_access_authorized": False,

        "formal_hypothesis_testing_authorized": False,

        "primary_hypotheses_tested": False,

        "frozen_artifacts_modified": False
    }

    save_json(
        CONFIG /
        "10_guarded_empirical_inference_contract.json",
        contract
    )

    save_csv(
        TABLES /
        "10_registered_partition_profiles.csv",
        profiles
    )

    # ------------------------------------------------------
    # 9. Final frozen integrity
    # ------------------------------------------------------

    for item in inventory:

        check(
            f"Final frozen checksum: {item['path']}",
            sha256(FREEZE / item["path"])
            == item["sha256"]
        )

    check(
        "Final frozen release checksum",
        sha256(
            FREEZE /
            "DSHC_v1_release_manifest.json"
        ) == RELEASE_HASH
    )

    save_csv(
        VALIDATED /
        "10_guarded_empirical_validation_checks.csv",
        pd.DataFrame(CHECKS)
    )

    save_json(
        VALIDATED /
        "10_guarded_empirical_inference_manifest.json",

        {
            "phase": 9,
            "script": "10",

            "validation_checks": len(CHECKS),

            "failed_checks": 0,

            "exported_artifacts": [
                {
                    "path": str(
                        path.relative_to(ROOT)
                    ),

                    "sha256": sha256(path)
                }
                for path in SAVED
            ],

            "empirical_content_reads": 0,

            "empirical_evaluation_performed": False
        }
    )

    # ------------------------------------------------------
    # 10. Final summary
    # ------------------------------------------------------

    print("\n" + "=" * 72)
    print("10 | FINAL GUARDED EMPIRICAL LOADER SUMMARY")
    print("=" * 72)

    print(
        f"Frozen artifacts verified    : {len(inventory)}"
    )

    print(
        f"Registered partition groups  : {len(partitions)}"
    )

    print("Registered primary records   : 1726")
    print("Registered calibration slots  : 879")
    print("Registered outer test slots   : 1726")

    print(
        f"Empirical access guard checks: {empirical_guard_checks}"
    )

    print(
        f"Synthetic access checks      : {synthetic_checks}"
    )

    print(
        f"Empirical content reads      : {empirical_loader.content_reads}"
    )

    print(
        f"Validation checks            : {len(CHECKS)}"
    )

    print("Failed validation checks     : 0")

    print("\nRESEARCH STATUS")

    statuses = [
        ("Guarded empirical loader", "IMPLEMENTED"),

        ("Partition membership checks", "VALIDATED"),

        ("Separate role authorization", "VALIDATED"),

        ("Calibration completion lock", "SYNTHETIC VALIDATED"),

        ("Prediction-before-outcome policy", "SYNTHETIC VALIDATED"),

        ("Operational gold exclusion", "VALIDATED"),

        ("Prediction mutation detection", "VALIDATED"),

        ("Empirical model runner", "PENDING"),

        ("Empirical calibration execution", "PENDING"),

        ("Reserved requirement text", "NOT LOADED"),

        ("Gold outcomes", "NOT LOADED"),

        ("Independent prediction", "BLOCKED"),

        ("Primary hypotheses H1/H2/H3", "UNTESTED"),

        ("Formal hypothesis testing", "BLOCKED"),

        ("Reserved calibration access", "BLOCKED"),

        ("Outer test access", "BLOCKED"),

        ("Frozen artifacts modified", "NO")
    ]

    for name, status in statuses:

        print(f"{name:35s}: {status}")

    print("\n" + "=" * 72)
    print("10 | GUARDED EMPIRICAL LOADER COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
