from pathlib import Path
from datetime import datetime, timezone
from dataclasses import dataclass

import hashlib
import importlib.util
import json
import sys

import numpy as np
import pandas as pd


# ============================================================
# DSHC RESEARCH
# PHASE 13 | ADVANCED DSHC RESEARCH
# 10C | GUARDED TRANSFORMER DEVELOPMENT LOADER
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

ADV = ROOT / "experiments/advanced_research"

S = ADV / "scripts"
C = ADV / "configs"
V = ADV / "outputs/validated"
T = ADV / "outputs/tables"

FOLDS = (1, 2, 3)

EXPECTED = {
    1: 860,
    2: 934,
    3: 779
}

KEYS = [
    "requirementID",
    "projectID",
    "leakage_group"
]

CONTRACT = (
    C / "10B_transformer_empirical_training_contract.json"
)

PROFILE_TABLE = (
    T / "10C_guarded_transformer_loader_profiles.csv"
)

MANIFEST = (
    V / "10C_guarded_transformer_loader_manifest.json"
)

CHECKS = []
VERIFIED = {}

_INITIALIZED = False
_CONTRACT = None
_BASE_LOADER = None
_PREPROCESSING = None


# ============================================================
# VALIDATION UTILITIES
# ============================================================

def require(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed
    })

    if not passed:
        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def relative(path):

    return str(
        Path(path).resolve().relative_to(ROOT)
    )


def verify(path, expected):

    path = Path(path)

    require(
        f"Artifact available: {path.name}",
        path.is_file()
    )

    actual = sha256(path)

    require(
        f"Artifact integrity: {path.name}",
        actual == expected
    )

    VERIFIED[relative(path)] = actual

    return path


def read_json(path):

    with Path(path).open(
        encoding="utf-8"
    ) as file:

        return json.load(file)


def artifact(path):

    return {
        "path": relative(path),
        "sha256": sha256(path),
        "size_bytes": Path(path).stat().st_size
    }


def import_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    require(
        f"Module specification: {name}",
        spec is not None
        and spec.loader is not None
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module


# ============================================================
# LAZY VERIFIED INITIALIZATION
# ============================================================

def initialize():

    global _INITIALIZED
    global _CONTRACT
    global _BASE_LOADER
    global _PREPROCESSING

    if _INITIALIZED:
        return

    verify(

        CONTRACT,

        "625d244033888073b452b5fc7f643173c"
        "544f2b45dc8c8a2c0d5b0819d5d3bd3"
    )

    approval_manifest = verify(

        V / "10B_transformer_empirical_protocol_manifest.json",

        "7aee1cac7d6ed781536a53371ba6717e8"
        "03f64e9cb52653c6499de51572d4b2f"
    )

    original_loader_manifest = verify(

        V / "08A3_guarded_development_loader_manifest.json",

        "cc447de984267285cae94c27567c4b400"
        "9d8dd768f05a4642040e52918143e6f"
    )

    verify(

        V / "08A2_development_partition_integrity_manifest.json",

        "63b39bb77c2ef3fb9e92e2743e241612"
        "285af02bb594febb830a9260f1522e01"
    )

    contextual_manifest = verify(

        V / "09H_final_contextual_classifier_refitting_manifest.json",

        "ba115885af543cdacd4a6de144daeb7a6"
        "78b27a60fed939d6ec5533a12bb77ab"
    )

    approval = read_json(approval_manifest)

    previous = read_json(contextual_manifest)

    _CONTRACT = read_json(CONTRACT)

    require(
        "Approved limited transformer protocol",

        _CONTRACT["protocol_status"]
        == "APPROVED_LIMITED"
    )

    require(
        "Approved contract identity",

        approval["approved_contract_sha256"]
        == sha256(CONTRACT)
    )

    require(
        "Only A06 immediately authorized",

        approval["immediately_authorized_models"]
        == ["A06"]
    )

    require(
        "A06 explicit training authorization",

        _CONTRACT["authorization"]["A06"]
        == "DEVELOPMENT_TRAINING_AUTHORIZED"
    )

    require(
        "Outer test predictions prohibited",

        _CONTRACT["partition_policy"][
            "outer_test_predictions_authorized"
        ] is False
    )

    require(
        "Held-out outcome access prohibited",

        _CONTRACT["partition_policy"][
            "outer_test_outcomes_authorized"
        ] is False
    )

    require(
        "Reserved calibration access prohibited",

        _CONTRACT["partition_policy"][
            "reserved_calibration_access_authorized"
        ] is False
    )

    loader_path = (
        S / "08A3_guarded_development_loader.py"
    )

    key = relative(loader_path)

    require(
        "Original loader source registered",

        key in previous["verified_inputs"]
    )

    verify(
        loader_path,
        previous["verified_inputs"][key]
    )

    preprocessing_path = verify(

        ROOT / "experiments/baselines/scripts/"
        "dshc_training_preprocessing.py",

        "e441a16b75738267e5c8447fc793d86a3"
        "fb94e9da602560485000b93c2bdee84"
    )

    sys.path.insert(
        0,
        str(S)
    )

    sys.path.insert(
        0,
        str(preprocessing_path.parent)
    )

    module = import_module(

        "dshc_advanced_guarded_loader",

        loader_path
    )

    _PREPROCESSING = import_module(

        "dshc_training_preprocessing",

        preprocessing_path
    )

    _BASE_LOADER = (
        module.GuardedDevelopmentLoader
    )

    _INITIALIZED = True


# ============================================================
# TEXT-ONLY HOLDOUT CONTAINER
# ============================================================

@dataclass
class TextOnlyBatch:

    metadata: pd.DataFrame

    text: pd.Series

    outer_fold: int

    crossfit_fold: int

    role: str = "crossfit_holdout"

    @property
    def size(self):

        return len(self.metadata)

    @property
    def fit_allowed(self):

        return False

    def require_fit(self):

        raise PermissionError(
            "Text-only holdout batches cannot be used for fitting."
        )


# ============================================================
# GUARDED TRANSFORMER LOADER
# ============================================================

class GuardedTransformerLoader:

    FIT_ROLES = {

        "outer": "train",

        "crossfit": "crossfit_fit",

        "nested_tuning": "tuning_fit",

        "final_refit_tuning": "refit_tuning_fit"
    }

    VALIDATION_ROLES = {

        "nested_tuning": "tuning_validation",

        "final_refit_tuning":
            "refit_tuning_validation"
    }

    def __init__(
        self,
        model_id,
        outer_fold
    ):

        initialize()

        if model_id != "A06":

            raise PermissionError(
                f"{model_id} is not immediately authorized."
            )

        if (
            type(outer_fold) is not int
            or outer_fold not in FOLDS
        ):

            raise ValueError(
                "Invalid outer fold."
            )

        self.model_id = model_id

        self.outer_fold = outer_fold

        self._loader = _BASE_LOADER(
            outer_fold
        )

        self.target_columns = list(
            self._loader.target_columns
        )

        require(
            "Original 49-target taxonomy",

            len(self.target_columns) == 49
        )


    def _validate_context(
        self,
        stage,
        crossfit_fold,
        tuning_fold
    ):

        if stage not in self.FIT_ROLES:

            raise PermissionError(
                f"Unauthorized development stage: {stage}"
            )

        if stage in [
            "crossfit",
            "nested_tuning"
        ]:

            if (
                type(crossfit_fold) is not int
                or crossfit_fold not in FOLDS
            ):

                raise ValueError(
                    "Valid crossfit fold required."
                )

        elif crossfit_fold is not None:

            raise ValueError(
                "Unexpected crossfit fold."
            )

        if stage in [
            "nested_tuning",
            "final_refit_tuning"
        ]:

            if (
                type(tuning_fold) is not int
                or tuning_fold not in FOLDS
            ):

                raise ValueError(
                    "Valid tuning fold required."
                )

        elif tuning_fold is not None:

            raise ValueError(
                "Unexpected tuning fold."
            )


    def _validate_batch(
        self,
        batch,
        expected_role
    ):

        require(
            "Correct authorized batch role",

            batch.role == expected_role
        )

        require(
            "Nonempty development batch",

            batch.size > 0
        )

        require(
            "Metadata, text and targets aligned",

            len(batch.metadata)
            == len(batch.text)
            == len(batch.targets)
            == batch.size
        )

        require(
            "Unique requirement identities",

            batch.metadata[
                "requirementID"
            ].is_unique
        )

        require(
            "Nonblank requirement texts",

            batch.text.astype(str).str.strip().ne(
                ""
            ).all()
        )

        require(
            "Frozen taxonomy order",

            batch.targets.columns.tolist()
            == self.target_columns
        )

        require(
            "Binary classification targets",

            np.isin(

                batch.targets.to_numpy(dtype=int),

                [0, 1]

            ).all()
        )

        return batch


    def load_fit(
        self,
        stage,
        crossfit_fold=None,
        tuning_fold=None
    ):

        self._validate_context(
            stage,
            crossfit_fold,
            tuning_fold
        )

        role = self.FIT_ROLES[stage]

        authorized = _CONTRACT[
            "partition_policy"
        ][
            "authorized_training_contexts"
        ]

        if {

            "stage": stage,

            "role": role

        } not in authorized:

            raise PermissionError(
                "Training context not authorized."
            )

        batch = self._loader.load(

            stage=stage,

            role=role,

            crossfit_fold=crossfit_fold,

            tuning_fold=tuning_fold
        )

        batch.require_fit()

        return self._validate_batch(
            batch,
            role
        )


    def load_validation(
        self,
        stage,
        crossfit_fold=None,
        tuning_fold=None
    ):

        if stage not in self.VALIDATION_ROLES:

            raise PermissionError(
                f"Unauthorized validation stage: {stage}"
            )

        self._validate_context(
            stage,
            crossfit_fold,
            tuning_fold
        )

        role = self.VALIDATION_ROLES[stage]

        authorized = _CONTRACT[
            "partition_policy"
        ][
            "authorized_validation_contexts"
        ]

        if {

            "stage": stage,

            "role": role

        } not in authorized:

            raise PermissionError(
                "Validation context not authorized."
            )

        batch = self._loader.load(

            stage=stage,

            role=role,

            crossfit_fold=crossfit_fold,

            tuning_fold=tuning_fold
        )

        return self._validate_batch(
            batch,
            role
        )


    def load_holdout_features(
        self,
        crossfit_fold
    ):

        self._validate_context(
            "crossfit",
            crossfit_fold,
            None
        )

        metadata = self._loader.partition(

            stage="crossfit",

            role="crossfit_holdout",

            crossfit_fold=crossfit_fold
        )[KEYS].copy()

        texts = self._loader.selected_rows(

            "validated",

            self._loader.population_file,

            metadata[
                "requirementID"
            ].tolist(),

            [

                "requirementID",

                "projectID",

                "requirementText"
            ]
        )

        for column in [
            "requirementID",
            "projectID"
        ]:

            require(
                f"Holdout text alignment: {column}",

                texts[column].astype(str).tolist()

                == metadata[column].astype(str).tolist()
            )

        require(
            "Unique holdout requirement IDs",

            metadata["requirementID"].is_unique
        )

        require(
            "Nonblank holdout text",

            texts[
                "requirementText"
            ].str.strip().ne("").all()
        )

        return TextOnlyBatch(

            metadata=metadata.reset_index(drop=True),

            text=texts[
                "requirementText"
            ].reset_index(drop=True),

            outer_fold=self.outer_fold,

            crossfit_fold=crossfit_fold
        )


    def training_profile(self, batch):

        batch.require_fit()

        return _PREPROCESSING.training_target_profile(
            batch
        )


# ============================================================
# PARTITION ISOLATION
# ============================================================

def check_isolation(first, second):

    for column in KEYS:

        require(

            f"Partition isolation: {column}",

            set(
                first.metadata[column].astype(str)
            ).isdisjoint(

                second.metadata[column].astype(str)
            )
        )


# ============================================================
# UNAUTHORIZED OPERATION AUDIT
# ============================================================

def expect_denied(name, operation):

    rejected = False

    try:

        operation()

    except (
        PermissionError,
        RuntimeError,
        ValueError
    ):

        rejected = True

    require(
        f"Prohibited operation rejected: {name}",
        rejected
    )


# ============================================================
# LOADER VALIDATION
# ============================================================

def main():

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 13 | ADVANCED DSHC RESEARCH")
    print("10C | GUARDED TRANSFORMER DEVELOPMENT LOADER")
    print("=" * 72)

    for path in [
        PROFILE_TABLE,
        MANIFEST
    ]:

        require(
            f"Output does not already exist: {path.name}",
            not path.exists()
        )

    initialize()

    print("\nApproved A06 training protocol: VERIFIED")
    print("Original guarded dataset loader: VERIFIED")
    print("Original target utilities: VERIFIED")
    print("Held-out access restrictions: VERIFIED")

    profiles = []

    denied_operations = 0

    ALL_TARGETS = None

    for fold in FOLDS:

        loader = GuardedTransformerLoader(
            "A06",
            fold
        )

        if ALL_TARGETS is None:

            ALL_TARGETS = loader.target_columns

        require(
            "Identical outer-fold taxonomy",

            loader.target_columns == ALL_TARGETS
        )

        def register(batch, stage, access_type):

            record = {

                "model_id": "A06",

                "outer_fold": fold,

                "stage": stage,

                "role": batch.role,

                "access_type": access_type,

                "records": batch.size,

                "targets_exposed":
                    access_type != "TEXT_ONLY"
            }

            if access_type == "FIT":

                profile = loader.training_profile(batch)

                record["trainable_targets"] = int(

                    profile["trainable"].sum()
                )

                record["constant_targets"] = int(

                    (
                        ~profile[
                            "trainable"
                        ].to_numpy(dtype=bool)

                    ).sum()
                )

            profiles.append(record)

            print(
                f"Outer {fold} | "
                f"{stage} | "
                f"{batch.role} | "
                f"Records={batch.size} | PASS"
            )


        # ----------------------------------------------------
        # Full development training
        # ----------------------------------------------------

        outer_fit = loader.load_fit(
            "outer"
        )

        require(
            "Original outer development population",

            outer_fit.size == EXPECTED[fold]
        )

        register(
            outer_fit,
            "outer",
            "FIT"
        )


        # ----------------------------------------------------
        # Crossfit training and text-only holdout access
        # ----------------------------------------------------

        crossfit_fit = loader.load_fit(

            "crossfit",

            crossfit_fold=1
        )

        register(
            crossfit_fit,
            "crossfit",
            "FIT"
        )

        holdout = loader.load_holdout_features(1)

        require(
            "Holdout contains no target interface",

            not hasattr(
                holdout,
                "targets"
            )
        )

        require(
            "Complete crossfit partition",

            crossfit_fit.size + holdout.size
            == outer_fit.size
        )

        check_isolation(
            crossfit_fit,
            holdout
        )

        register(
            holdout,
            "crossfit",
            "TEXT_ONLY"
        )


        # ----------------------------------------------------
        # Nested tuning
        # ----------------------------------------------------

        nested_fit = loader.load_fit(

            "nested_tuning",

            crossfit_fold=1,

            tuning_fold=1
        )

        nested_validation = loader.load_validation(

            "nested_tuning",

            crossfit_fold=1,

            tuning_fold=1
        )

        check_isolation(
            nested_fit,
            nested_validation
        )

        require(
            "Nested tuning population reconciliation",

            nested_fit.size
            + nested_validation.size
            == crossfit_fit.size
        )

        register(
            nested_fit,
            "nested_tuning",
            "FIT"
        )

        register(
            nested_validation,
            "nested_tuning",
            "VALIDATION"
        )


        # ----------------------------------------------------
        # Final-refit tuning
        # ----------------------------------------------------

        final_fit = loader.load_fit(

            "final_refit_tuning",

            tuning_fold=1
        )

        final_validation = loader.load_validation(

            "final_refit_tuning",

            tuning_fold=1
        )

        check_isolation(
            final_fit,
            final_validation
        )

        require(
            "Final-refit tuning population reconciliation",

            final_fit.size
            + final_validation.size
            == outer_fit.size
        )

        register(
            final_fit,
            "final_refit_tuning",
            "FIT"
        )

        register(
            final_validation,
            "final_refit_tuning",
            "VALIDATION"
        )


        # ----------------------------------------------------
        # Prohibited operations
        # ----------------------------------------------------

        prohibited = [

            (
                "Outer test training",

                lambda: loader.load_fit(
                    "test"
                )
            ),

            (
                "Reserved calibration fitting",

                lambda: loader.load_fit(
                    "calibration"
                )
            ),

            (
                "Crossfit holdout gold access",

                lambda: loader.load_validation(
                    "crossfit",
                    crossfit_fold=1
                )
            ),

            (
                "Text-only holdout training",

                holdout.require_fit
            ),

            (
                "Nested validation training",

                nested_validation.require_fit
            ),

            (
                "Final-refit validation training",

                final_validation.require_fit
            ),

            (
                "Invalid crossfit identity",

                lambda: loader.load_fit(
                    "crossfit",
                    crossfit_fold=4
                )
            ),

            (
                "Missing tuning fold",

                lambda: loader.load_fit(
                    "nested_tuning",
                    crossfit_fold=1
                )
            ),

            (
                "Unexpected outer tuning fold",

                lambda: loader.load_fit(
                    "outer",
                    tuning_fold=1
                )
            )
        ]

        for name, operation in prohibited:

            expect_denied(
                name,
                operation
            )

            denied_operations += 1

    for model_id in [
        "A01",
        "A07",
        "A08",
        "A09",
        "A10"
    ]:

        expect_denied(

            f"Unauthorized transformer model: {model_id}",

            lambda model_id=model_id:

                GuardedTransformerLoader(
                    model_id,
                    1
                )
        )

        denied_operations += 1


    # ========================================================
    # FINAL VALIDATION
    # ========================================================

    frame = pd.DataFrame(profiles)

    require(
        "21 verified batch contexts",

        len(frame) == 21
    )

    require(
        "12 authorized training contexts",

        frame["access_type"].eq(
            "FIT"
        ).sum() == 12
    )

    require(
        "Six authorized validation contexts",

        frame["access_type"].eq(
            "VALIDATION"
        ).sum() == 6
    )

    require(
        "Three text-only holdout contexts",

        frame["access_type"].eq(
            "TEXT_ONLY"
        ).sum() == 3
    )

    require(
        "32 prohibited operations rejected",

        denied_operations == 32
    )

    require(
        "Original taxonomy preserved",

        len(ALL_TARGETS) == 49
    )

    for path_name, digest in VERIFIED.items():

        require(

            f"Inherited artifact preserved: {Path(path_name).name}",

            sha256(ROOT / path_name) == digest
        )


    # ========================================================
    # OUTPUT ARTIFACTS
    # ========================================================

    with PROFILE_TABLE.open(
        "x",
        encoding="utf-8"
    ) as file:

        frame.to_csv(
            file,
            index=False
        )

    manifest = {

        "research_name": "DSHC",

        "phase": 13,

        "script": "10C",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "analysis_role": "EXPLORATORY",

        "authorized_model": "A06",

        "outer_folds": 3,

        "development_slots": 2573,

        "classification_targets": 49,

        "verified_batch_contexts": len(frame),

        "verified_training_contexts": 12,

        "verified_validation_contexts": 6,

        "verified_text_only_holdouts": 3,

        "prohibited_operations_rejected":
            denied_operations,

        "loader_ready": True,

        "development_classification_targets_loaded": True,

        "crossfit_holdout_targets_returned": False,

        "model_training_performed": False,

        "tokenization_performed": False,

        "outer_test_content_loaded": False,

        "outer_test_outcomes_loaded": False,

        "reserved_calibration_accessed": False,

        "frozen_artifacts_modified": False,

        "validation_checks": len(CHECKS),

        "failed_validation_checks": 0,

        "approved_contract_sha256":
            sha256(CONTRACT),

        "loader_source_sha256":
            sha256(Path(__file__)),

        "verified_inputs": VERIFIED,

        "exported_artifacts": [

            artifact(Path(__file__)),

            artifact(PROFILE_TABLE)
        ]
    }

    with MANIFEST.open(
        "x",
        encoding="utf-8"
    ) as file:

        json.dump(

            manifest,

            file,

            indent=2,

            allow_nan=False
        )


    # ========================================================
    # COMPACT TERMINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 72)

    print("10C | FINAL GUARDED TRANSFORMER LOADER SUMMARY")

    print("=" * 72)

    print("Authorized transformer          : A06")
    print("Outer folds verified            : 3")
    print("Development slots               : 2573")
    print("Classification targets          : 49")
    print("Verified batch contexts         : 21")
    print("Authorized training contexts    : 12")
    print("Authorized validation contexts  : 6")
    print("Text-only holdout contexts      : 3")
    print(f"Prohibited operations rejected  : {denied_operations}")
    print(f"Validation checks               : {len(CHECKS)}")
    print("Failed validation checks        : 0")

    print("\nRESEARCH STATUS")
    print("Transformer development loader  : READY")
    print("Development target access       : AUTHORIZED")
    print("Crossfit holdout target access   : PROHIBITED BEFORE LOCK")
    print("Model training performed         : NO")
    print("Tokenization performed           : NO")
    print("Outer test content loaded        : NO")
    print("Outer test outcomes loaded       : NO")
    print("Reserved calibration accessed     : NO")
    print("Frozen artifacts modified        : NO")

    print("\nLOADER SOURCE CHECKSUM")
    print(sha256(Path(__file__)))

    print("\nMANIFEST CHECKSUM")
    print(sha256(MANIFEST))

    print("=" * 72)

    print("10C | GUARDED TRANSFORMER LOADER COMPLETED")

    print("=" * 72)


if __name__ == "__main__":

    main()
