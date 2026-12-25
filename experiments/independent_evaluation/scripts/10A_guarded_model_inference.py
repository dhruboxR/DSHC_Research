from pathlib import Path
from tempfile import TemporaryDirectory
import ast
import hashlib
import importlib
import importlib.util
import json
import sys

import joblib
import numpy as np
import pandas as pd


ROOT = Path.cwd()

WORK = ROOT / "experiments/independent_evaluation"

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

CONFIG = WORK / "configs"
SCRIPTS = WORK / "scripts"
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"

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


def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module


def import_utility(root, filename):

    matches = list(
        root.rglob(filename)
    )

    if len(matches) != 1:

        raise RuntimeError(
            f"Unique utility required: {filename}"
        )

    path = matches[0]

    sys.path.insert(
        0,
        str(path.parent)
    )

    module = importlib.import_module(
        path.stem
    )

    if (
        Path(module.__file__).resolve()
        != path.resolve()
    ):

        raise RuntimeError(
            f"Utility identity mismatch: {filename}"
        )

    return module


def probability_array(values, shape):

    values = np.asarray(
        values,
        dtype=float
    )

    if values.shape != shape:

        raise ValueError(
            f"Probability shape mismatch: {values.shape}"
        )

    if not (
        np.isfinite(values).all()
        and np.all((values >= 0) & (values <= 1))
    ):

        raise ValueError(
            "Invalid probabilities"
        )

    return values


# ----------------------------------------------------------
# 2. Guarded loader recovery
# ----------------------------------------------------------

def recover_loader_module():

    contract = read_json(
        CONFIG /
        "10_guarded_empirical_inference_contract.json"
    )

    path = (
        SCRIPTS /
        "10_guarded_empirical_inference.py"
    )

    check(
        "Guarded loader source integrity",
        sha256(path)
        == contract["loader_source_sha256"]
    )

    return load_module(
        "dshc_guarded_empirical_loader",
        path
    )


# ----------------------------------------------------------
# 3. Primary model inference runner
# ----------------------------------------------------------

class PrimaryInferenceRunner:

    def __init__(self):

        self.base_contract = read_json(
            CONFIG /
            "02A_reconciled_final_base_model_contract.json"
        )

        self.error_contract = read_json(
            CONFIG /
            "03_error_estimator_inference_contract.json"
        )

        self.action_contract = read_json(
            CONFIG /
            "04_action_risk_inference_contract.json"
        )

        self.models_loaded = 0

        for directory in (
            ROOT / "experiments"
        ).glob("*/scripts"):

            sys.path.insert(
                0,
                str(directory)
            )

        self.preprocessing = import_utility(
            ROOT / "experiments",
            "dshc_training_preprocessing.py"
        )

        self.operational = import_utility(
            ROOT / "experiments",
            "dshc_operational_features.py"
        )

        self.canonical = import_utility(
            ROOT / "experiments",
            "dshc_canonical_features.py"
        )

        self.selective = import_utility(
            FREEZE,
            "dshc_selective_policy_v2.py"
        )

        self.decision_reference = import_utility(
            ROOT / "experiments",
            "dshc_selective_decision.py"
        )


    # ------------------------------------------------------
    # Registered model loading
    # ------------------------------------------------------

    def load_model(
        self,
        contract,
        identity,
        fold,
        identity_key
    ):

        matches = [
            record
            for record in contract["registered_models"]

            if record[identity_key] == identity

            and record["outer_fold"] == fold
        ]

        if len(matches) != 1:

            raise RuntimeError(
                f"Model registration mismatch: {identity}"
            )

        record = matches[0]

        path = ROOT / record["model_path"]

        if (
            sha256(path)
            != record["model_sha256"]
        ):

            raise PermissionError(
                f"Model checksum mismatch: {identity}"
            )

        model = joblib.load(path)

        self.models_loaded += 1

        return model, record


    # ------------------------------------------------------
    # B02 classification
    # ------------------------------------------------------

    def predict_b02(self, model, texts):

        if not model._fitted:

            raise RuntimeError(
                "B02 model not fitted"
            )

        n = len(texts)

        x = model.transformer.estimator.transform(
            texts
        )

        active = np.flatnonzero(
            model.trainable
        )

        probabilities = np.empty(
            (n, len(active)),
            dtype=float
        )

        for column, j in enumerate(active):

            probabilities[:, column] = (
                model.models[int(j)]
                .predict_proba(x)[:, 1]
            )

        probabilities = (
            self.preprocessing.restore_full_probabilities(
                probabilities,
                model.profile,
                n
            )
        )

        probabilities = probability_array(
            probabilities,
            (n, 49)
        )

        predictions = (
            self.preprocessing.threshold_probabilities(
                probabilities,
                0.5
            )
        )

        trainable = np.tile(
            np.asarray(model.trainable),
            (n, 1)
        ).astype(int)

        prevalence = (
            self.preprocessing.prevalence_probabilities(
                model.profile,
                n
            )
        )

        prevalence = probability_array(
            prevalence,
            (n, 49)
        )

        return (
            probabilities,
            predictions,
            trainable,
            prevalence
        )


    # ------------------------------------------------------
    # D02 defect prediction
    # ------------------------------------------------------

    def predict_d02(self, model, texts):

        if not model._fitted:

            raise RuntimeError(
                "D02 model not fitted"
            )

        if model.estimator is None:

            probabilities = np.full(
                len(texts),
                model.prevalence
            )

        else:

            x = (
                model.transformer.estimator.transform(
                    texts
                )
            )

            probabilities = (
                model.estimator.predict_proba(x)[:, 1]
            )

        return probability_array(
            probabilities,
            (len(texts),)
        )


    # ------------------------------------------------------
    # Error estimator numerical adapter
    # ------------------------------------------------------

    def predict_error(
        self,
        estimator,
        features,
        expected_columns,
        fold,
        synthetic_validation
    ):

        if (
            features.columns.tolist()
            != expected_columns
        ):

            raise ValueError(
                "Error estimator feature schema mismatch"
            )

        if estimator.outer_fold != fold:

            raise PermissionError(
                "Error estimator fold mismatch"
            )

        x = features.to_numpy(
            dtype=float
        )

        if not np.isfinite(x).all():

            raise ValueError(
                "Nonfinite error estimator features"
            )

        # Numerical inference is protected by the
        # runner's external partition authorization.

        z = estimator.scaler.transform(x)

        probabilities = (
            estimator.model.predict_proba(z)[:, 1]
        )

        probabilities = probability_array(
            probabilities,
            (len(x),)
        )

        if synthetic_validation:

            reference = estimator.predict_proba(
                features,
                role="synthetic",
                outer_fold=fold
            )

            check(
                f"Error adapter reproduction: fold {fold}",
                np.allclose(
                    probabilities,
                    reference,
                    atol=1e-12,
                    rtol=0
                )
            )

        return probabilities


    # ------------------------------------------------------
    # Action-risk numerical adapter
    # ------------------------------------------------------

    def predict_action_risk(
        self,
        bundle,
        features,
        eligible,
        fold
    ):

        if bundle["outer_fold"] != fold:

            raise PermissionError(
                "Action-risk fold mismatch"
            )

        if (
            features.columns.tolist()
            != bundle["feature_columns"]
        ):

            raise ValueError(
                "Action-risk feature mismatch"
            )

        x = features.to_numpy(
            dtype=float
        )

        eligible = np.asarray(
            eligible
        )

        if (
            eligible.shape != (len(x),)
            or eligible.dtype != bool
        ):

            raise ValueError(
                "Invalid eligibility mask"
            )

        if not np.isfinite(x).all():

            raise ValueError(
                "Nonfinite action-risk features"
            )

        raw = np.full(
            len(x),
            np.nan
        )

        if eligible.any():

            if bundle["constant_risk"] is not None:

                raw[eligible] = (
                    bundle["constant_risk"]
                )

            else:

                z = bundle["scaler"].transform(
                    x[eligible]
                )

                raw[eligible] = (
                    bundle["model"].predict(z)
                )

        if not np.isfinite(
            raw[eligible]
        ).all():

            raise RuntimeError(
                "Invalid eligible action risk"
            )

        clipped = raw.copy()

        clipped[eligible] = np.clip(
            raw[eligible],
            0,
            1
        )

        return raw, clipped


    # ------------------------------------------------------
    # Preferred operational decisions
    # ------------------------------------------------------

    @staticmethod
    def preferred_actions(
        fine_risk,
        parent_risk,
        fine_eligible,
        parent_eligible
    ):

        n = len(fine_risk)

        actions = np.full(
            n,
            "REVIEW",
            dtype=object
        )

        risks = np.full(
            n,
            np.nan
        )

        for i in range(n):

            if fine_eligible[i] and (
                not parent_eligible[i]
                or fine_risk[i] <= parent_risk[i]
            ):

                actions[i] = "FINE"
                risks[i] = fine_risk[i]

            elif parent_eligible[i]:

                actions[i] = "PARENT"
                risks[i] = parent_risk[i]

        return actions, risks


    # ------------------------------------------------------
    # Candidate interface
    # ------------------------------------------------------

    @staticmethod
    def candidate_value(candidates, action):

        if isinstance(candidates, dict):

            aliases = [
                action,
                action.lower(),
                f"{action.lower()}_candidate",
                f"{action.lower()}_labels",
                f"{action.lower()}_prediction"
            ]

            for key in aliases:

                if key in candidates:

                    return set(candidates[key])

        if isinstance(
            candidates,
            (tuple, list)
        ):

            if len(candidates) == 2:

                return set(
                    candidates[
                        0 if action == "FINE" else 1
                    ]
                )

        raise RuntimeError(
            "Unrecognized candidate representation"
        )


    # ------------------------------------------------------
    # Authorized prediction pipeline
    # ------------------------------------------------------

    def predict(self, loader, fold, role):

        # No model loading or prediction before
        # role authorization succeeds.

        loader.authorize(
            fold,
            role,
            "operational_inputs"
        )

        batch = loader.load_operational(
            fold,
            role
        )

        metadata = batch["metadata"]

        loader.validate_metadata(
            fold,
            role,
            metadata
        )

        texts = batch["texts"]

        linguistic = batch[
            "linguistic_features"
        ]

        target_names = (
            loader.classification_columns
        )

        linguistic_names = (
            loader.linguistic_columns
        )

        n = len(metadata)

        synthetic_validation = (
            loader.mode == "SYNTHETIC"
        )

        taxonomy_path, = FREEZE.rglob(
            "03_hierarchical_taxonomy.json"
        )

        taxonomy = read_json(
            taxonomy_path
        )

        child_to_parent = taxonomy[
            "child_to_parent"
        ]

        parent_labels = [
            name.split("__", 1)[1]
            for name in target_names[:9]
        ]

        child_labels = [
            name.split("__", 1)[1]
            for name in target_names[9:]
        ]

        b02, _ = self.load_model(
            self.base_contract,
            "B02",
            fold,
            "model_id"
        )

        d02, _ = self.load_model(
            self.base_contract,
            "D02",
            fold,
            "model_id"
        )

        (
            b02_p,
            b02_pred,
            trainable,
            prevalence
        ) = self.predict_b02(
            b02,
            texts
        )

        d02_p = self.predict_d02(
            d02,
            texts
        )

        error_models = {}
        error_records = {}

        for identity in ["E03", "E04"]:

            model, record = self.load_model(
                self.error_contract,
                identity,
                fold,
                "estimator"
            )

            error_models[identity] = model
            error_records[identity] = record

        raw_features = self.operational.build_features(
            probabilities=b02_p,
            trainable=trainable,
            prevalence=prevalence,

            linguistic=linguistic.to_numpy(
                dtype=float
            ),

            defect_probability=d02_p,
            target_names=target_names,
            linguistic_names=linguistic_names,
            parent_count=9
        )

        features = {}

        error_probabilities = {}

        for identity in ["E03", "E04"]:

            columns = error_records[
                identity
            ]["feature_columns"]

            features[identity] = (
                self.canonical.canonicalize(
                    raw_features[identity],
                    columns
                )
            )

            error_probabilities[identity] = (
                self.predict_error(
                    error_models[identity],
                    features[identity],
                    columns,
                    fold,
                    synthetic_validation
                )
            )

        if not np.array_equal(
            features["E03"].to_numpy(),

            features["E04"][
                features["E03"].columns
            ].to_numpy()
        ):

            raise RuntimeError(
                "Matched error estimator feature mismatch"
            )

        fine_candidates = []
        parent_candidates = []

        fine_eligible = []
        parent_eligible = []

        for row in b02_pred:

            parents = {
                label
                for label, value in zip(
                    parent_labels,
                    row[:9]
                )
                if value == 1
            }

            children = {
                label
                for label, value in zip(
                    child_labels,
                    row[9:]
                )
                if value == 1
            }

            candidates = (
                self.selective.construct_action_candidates(
                    parents,
                    children,
                    child_to_parent
                )
            )

            fine = self.candidate_value(
                candidates,
                "FINE"
            )

            parent = self.candidate_value(
                candidates,
                "PARENT"
            )

            fine_candidates.append(fine)
            parent_candidates.append(parent)

            fine_eligible.append(
                bool(children)
            )

            parent_eligible.append(
                bool(parent)
            )

        fine_eligible = np.asarray(
            fine_eligible,
            dtype=bool
        )

        parent_eligible = np.asarray(
            parent_eligible,
            dtype=bool
        )

        scores = {}

        raw_scores = {}

        for identity, estimator, eligible in [
            ("AR01", "E03", fine_eligible),
            ("AR02", "E03", parent_eligible),
            ("AR03", "E04", fine_eligible),
            ("AR04", "E04", parent_eligible)
        ]:

            bundle, _ = self.load_model(
                self.action_contract,
                identity,
                fold,
                "model_id"
            )

            raw, clipped = (
                self.predict_action_risk(
                    bundle,
                    features[estimator],
                    eligible,
                    fold
                )
            )

            raw_scores[identity] = raw

            scores[identity] = clipped

        data = {
            key: metadata[key].to_numpy()
            for key in KEYS
        }

        data.update({
            "outer_fold": np.full(n, fold),

            "role": np.full(n, role),

            "D02_probability": d02_p,

            "E03_probability":
                error_probabilities["E03"],

            "E04_probability":
                error_probabilities["E04"],

            "fine_eligible":
                fine_eligible,

            "parent_eligible":
                parent_eligible,

            "automated_eligible":
                fine_eligible | parent_eligible,

            "FINE_candidate": [
                json.dumps(sorted(value))
                for value in fine_candidates
            ],

            "PARENT_candidate": [
                json.dumps(sorted(value))
                for value in parent_candidates
            ]
        })

        for j, label in enumerate(target_names):

            data[f"prob__{label}"] = b02_p[:, j]

            data[f"pred__{label}"] = b02_pred[:, j]

            data[f"trainable__{label}"] = trainable[:, j]

            data[f"prevalence__{label}"] = prevalence[:, j]

        for identity in [
            "AR01", "AR02", "AR03", "AR04"
        ]:

            data[identity] = scores[identity]

            data[f"{identity}_raw"] = (
                raw_scores[identity]
            )

        for policy, fine_model, parent_model in [
            ("S04", "AR01", "AR02"),
            ("S05", "AR03", "AR04")
        ]:

            actions, risk = self.preferred_actions(
                scores[fine_model],
                scores[parent_model],
                fine_eligible,
                parent_eligible
            )

            if synthetic_validation:

                reference = (
                    self.decision_reference.choose_actions(
                        scores[fine_model],
                        scores[parent_model],
                        fine_eligible,
                        parent_eligible,

                        metadata[
                            "requirementID"
                        ].to_numpy(),

                        policy,
                        "synthetic"
                    )
                )

                check(
                    f"Preferred action reproduction: {policy}/{fold}",

                    np.array_equal(
                        actions,

                        np.char.upper(
                            np.asarray(
                                reference["preferred_action"],
                                dtype=str
                            )
                        )
                    )
                )

                check(
                    f"Preferred risk reproduction: {policy}/{fold}",

                    np.allclose(
                        risk,
                        reference["preferred_risk"],
                        equal_nan=True
                    )
                )

            data[f"{policy}_action"] = actions

            data[f"{policy}_risk"] = risk

        frame = pd.DataFrame(data)

        self.validate_prediction_schema(
            frame,
            loader,
            fold,
            role
        )

        return frame


    # ------------------------------------------------------
    # Complete primary prediction schema
    # ------------------------------------------------------

    def validate_prediction_schema(
        self,
        frame,
        loader,
        fold,
        role
    ):

        loader.validate_metadata(
            fold,
            role,
            frame[KEYS]
        )

        required = {
            *KEYS,
            "outer_fold",
            "role",

            "D02_probability",
            "E03_probability",
            "E04_probability",

            "fine_eligible",
            "parent_eligible",
            "automated_eligible",

            "FINE_candidate",
            "PARENT_candidate",

            "S04_action",
            "S04_risk",
            "S05_action",
            "S05_risk"
        }

        for label in loader.classification_columns:

            for prefix in [
                "prob",
                "pred",
                "trainable",
                "prevalence"
            ]:

                required.add(
                    f"{prefix}__{label}"
                )

        for identity in [
            "AR01", "AR02", "AR03", "AR04"
        ]:

            required.add(identity)

            required.add(
                f"{identity}_raw"
            )

        if set(frame.columns) != required:

            raise ValueError(
                "Complete primary prediction schema mismatch"
            )

        if frame.columns.duplicated().any():

            raise ValueError(
                "Duplicate prediction columns"
            )

        if not (
            frame["outer_fold"].eq(fold).all()
            and frame["role"].eq(role).all()
        ):

            raise PermissionError(
                "Prediction partition mismatch"
            )

        n = len(frame)

        for name in [
            "D02_probability",
            "E03_probability",
            "E04_probability"
        ]:

            probability_array(
                frame[name].to_numpy(),
                (n,)
            )

        for label in loader.classification_columns:

            p = probability_array(
                frame[f"prob__{label}"].to_numpy(),
                (n,)
            )

            probability_array(
                frame[
                    f"prevalence__{label}"
                ].to_numpy(),
                (n,)
            )

            if not np.array_equal(
                frame[f"pred__{label}"].to_numpy(),
                (p >= 0.5).astype(int)
            ):

                raise ValueError(
                    "Threshold reproduction failed"
                )

            if not np.isin(
                frame[f"trainable__{label}"],
                [0, 1]
            ).all():

                raise ValueError(
                    "Invalid trainability mask"
                )

        fine = frame["fine_eligible"].to_numpy()

        parent = frame["parent_eligible"].to_numpy()

        if not np.array_equal(
            frame["automated_eligible"].to_numpy(),
            fine | parent
        ):

            raise ValueError(
                "Automated eligibility mismatch"
            )

        for identity, eligible in [
            ("AR01", fine),
            ("AR02", parent),
            ("AR03", fine),
            ("AR04", parent)
        ]:

            clipped = frame[identity].to_numpy()

            raw = frame[
                f"{identity}_raw"
            ].to_numpy()

            if not (
                np.isnan(raw[~eligible]).all()
                and np.isnan(clipped[~eligible]).all()
                and np.isfinite(raw[eligible]).all()
                and np.array_equal(
                    clipped[eligible],

                    np.clip(
                        raw[eligible],
                        0,
                        1
                    )
                )
            ):

                raise ValueError(
                    f"Action-risk validation failed: {identity}"
                )

        return True


    # ------------------------------------------------------
    # Persistent prediction artifact and lock
    # ------------------------------------------------------

    def predict_and_lock(self, loader, fold, role):

        frame = self.predict(
            loader,
            fold,
            role
        )

        loader.authorize(
            fold,
            role,
            "operational_inputs"
        )

        directory = loader.prediction_root

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        path = (
            directory /
            f"{role}_outer_{fold:02d}_predictions.csv"
        )

        receipt_path = (
            directory /
            f"{role}_outer_{fold:02d}_receipt.json"
        )

        if path.exists() or receipt_path.exists():

            raise PermissionError(
                "Existing prediction artifacts cannot be overwritten"
            )

        with path.open("x") as handle:

            frame.to_csv(
                handle,
                index=False
            )

        receipt = loader.lock_predictions(
            fold,
            role,
            path
        )

        with receipt_path.open("x") as handle:

            json.dump(
                receipt,
                handle,
                indent=2
            )

        return frame, receipt


# ----------------------------------------------------------
# 4. Main synthetic integration validation
# ----------------------------------------------------------

def main():

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
    print("10A | GUARDED MODEL INFERENCE ADAPTER")
    print("=" * 72)

    loader_module = recover_loader_module()

    inventory = loader_module.verify_frozen()

    contract09 = read_json(
        CONFIG /
        "09_end_to_end_synthetic_validation_contract.json"
    )

    for path, expected in contract09[
        "source_artifacts"
    ].items():

        check(
            f"Validated inference source: {path}",
            sha256(ROOT / path) == expected
        )

    manifest10 = read_json(
        VALIDATED /
        "10_guarded_empirical_inference_manifest.json"
    )

    for item in manifest10["exported_artifacts"]:

        check(
            f"Loader artifact: {item['path']}",
            sha256(ROOT / item["path"])
            == item["sha256"]
        )

    (
        _,
        _,
        classification_columns,
        linguistic_columns,
        _
    ) = loader_module.recover_empirical_registry(
        inventory
    )

    runner = PrimaryInferenceRunner()

    # ------------------------------------------------------
    # Actual empirical access remains denied.
    # ------------------------------------------------------

    empirical = loader_module.build_empirical_loader(
        "calibration",
        None
    )

    check(
        "Empirical runner blocked before authorization",
        rejected(
            lambda: runner.predict(
                empirical,
                1,
                "calibration"
            )
        )
    )

    check(
        "No model loading under denied authorization",
        runner.models_loaded == 0
    )

    check(
        "No empirical content reads",
        empirical.content_reads == 0
    )

    # ------------------------------------------------------
    # Recover the exact Step 09 synthetic fixtures.
    # ------------------------------------------------------

    source09 = (
        SCRIPTS /
        "09_end_to_end_synthetic_validation.py"
    )

    tree = ast.parse(
        source09.read_text()
    )

    fixtures = None

    for node in tree.body:

        if isinstance(node, ast.Assign):

            if any(
                isinstance(target, ast.Name)
                and target.id == "fixtures"
                for target in node.targets
            ):

                fixtures = ast.literal_eval(
                    node.value
                )

    check(
        "Original synthetic fixtures recovered",
        isinstance(fixtures, list)
        and len(fixtures) == 8
    )

    expected = pd.read_csv(
        TABLES /
        "09_synthetic_pipeline_predictions.csv",

        dtype={
            "requirementID": str
        }
    )

    synthetic_profiles = []

    comparison_profiles = []

    with TemporaryDirectory(
        prefix="dshc_10A_synthetic_"
    ) as temporary:

        directory = Path(temporary)

        metadata_rows = []
        text_rows = []
        feature_rows = []

        for fold in [1, 2, 3]:

            for i, fixture in enumerate(fixtures):

                identity = f"SYN09_{fold}_{i:03d}"

                metadata = {
                    "requirementID": identity,

                    "projectID":
                        f"SYN_PROJECT_{fold}_{i // 2}",

                    "leakage_group":
                        f"SYN_{fold}_{i // 2}"
                }

                metadata_rows.append({
                    **metadata,
                    "outer_fold": fold
                })

                text_rows.append({
                    **metadata,

                    "requirementText":
                        fixture["text"]
                })

                text = fixture["text"]

                words = text.lower().split()

                features = {
                    name: 0.0
                    for name in linguistic_columns
                }

                features.update({
                    "word_count": len(words),

                    "character_count": len(text),

                    "contains_shall":
                        int("shall" in words),

                    "contains_must":
                        int("must" in words),

                    "contains_mandatory_modal":
                        int(
                            "shall" in words
                            or "must" in words
                        ),

                    "contains_weak_modal":
                        int("should" in words),

                    "contains_and":
                        int("and" in words),

                    "missing_mandatory_modal":
                        int(
                            "shall" not in words
                            and "must" not in words
                        )
                })

                for threshold in [10, 20, 30, 50]:

                    features[
                        f"word_count_above_{threshold}"
                    ] = int(
                        len(words) > threshold
                    )

                feature_rows.append({
                    "requirementID": identity,

                    **{
                        name: features[name]
                        for name in linguistic_columns
                    }
                })

        metadata_frame = pd.DataFrame(
            metadata_rows
        )

        partitions = {
            (fold, "calibration"):

                metadata_frame.loc[
                    metadata_frame["outer_fold"] == fold,
                    KEYS
                ].copy()

            for fold in [1, 2, 3]
        }

        registry = {}

        for name, frame in [
            ("text", pd.DataFrame(text_rows)),
            ("features", pd.DataFrame(feature_rows))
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

        mock_contract = directory / "mock_contract.json"

        mock_contract.write_text(
            json.dumps({
                "mode": "SYNTHETIC"
            })
        )

        mock_authorization = directory / "mock_authorization.json"

        mock_authorization.write_text(
            json.dumps({
                "research_name": "DSHC",

                "mode": "SYNTHETIC",

                "access_kind": "CALIBRATION_ONLY",

                "researcher_explicit_approval": True,

                "independent_prediction_authorized": True,

                "additional_model_training_authorized": False,

                "permitted_roles": ["calibration"],

                "permitted_outer_folds": [1, 2, 3],

                "operations": {
                    "operational_inputs": True,
                    "evaluation_targets": False
                },

                "guard_contract_sha256":
                    sha256(mock_contract)
            })
        )

        synthetic_loader = (
            loader_module.GuardedEmpiricalLoader(
                registry,
                partitions,
                classification_columns,
                linguistic_columns,
                mock_authorization,
                sha256(mock_authorization),
                mock_contract,
                directory / "locked",
                mode="SYNTHETIC"
            )
        )

        comparisons = [
            "D02_probability",
            "E03_probability",
            "E04_probability",
            "AR01",
            "AR02",
            "AR03",
            "AR04",
            "S04_risk",
            "S05_risk"
        ]

        for fold in [1, 2, 3]:

            print(
                f"Outer fold {fold} | Guarded synthetic inference"
            )

            output, receipt = (
                runner.predict_and_lock(
                    synthetic_loader,
                    fold,
                    "calibration"
                )
            )

            reference = (
                expected.loc[
                    expected["outer_fold"] == fold
                ]
                .set_index("requirementID")
                .loc[output["requirementID"]]
            )

            for column in comparisons:

                first = output[
                    column
                ].to_numpy(dtype=float)

                second = reference[
                    column
                ].to_numpy(dtype=float)

                check(
                    f"09 reproduction: {fold}/{column}",
                    np.allclose(
                        first,
                        second,
                        atol=1e-10,
                        rtol=0,
                        equal_nan=True
                    )
                )

                finite = (
                    np.isfinite(first)
                    & np.isfinite(second)
                )

                difference = (
                    float(
                        np.max(
                            np.abs(
                                first[finite]
                                - second[finite]
                            )
                        )
                    )
                    if finite.any()
                    else np.nan
                )

                comparison_profiles.append({
                    "outer_fold": fold,

                    "score": column,

                    "maximum_difference": difference
                })

            for policy in ["S04", "S05"]:

                check(
                    f"09 action reproduction: {fold}/{policy}",

                    np.array_equal(
                        output[
                            f"{policy}_action"
                        ].to_numpy(),

                        np.char.upper(
                            reference[
                                f"{policy}_action"
                            ].to_numpy(dtype=str)
                        )
                    )
                )

            check(
                f"Persistent prediction checksum: fold {fold}",
                sha256(receipt["path"])
                == receipt["sha256"]
            )

            check(
                f"Complete primary prediction schema: fold {fold}",

                runner.validate_prediction_schema(
                    output,
                    synthetic_loader,
                    fold,
                    "calibration"
                )
            )

            invalid = output.drop(
                columns=["AR01"]
            )

            check(
                f"Incomplete prediction schema rejected: fold {fold}",

                rejected(
                    lambda: runner.validate_prediction_schema(
                        invalid,
                        synthetic_loader,
                        fold,
                        "calibration"
                    )
                )
            )

            check(
                f"Gold access remains denied: fold {fold}",

                rejected(
                    lambda: synthetic_loader.load_targets(
                        fold,
                        "calibration"
                    )
                )
            )

            synthetic_profiles.append({
                "outer_fold": fold,

                "records": len(output),

                "prediction_columns":
                    len(output.columns),

                "fine_eligible":
                    int(output["fine_eligible"].sum()),

                "parent_eligible":
                    int(output["parent_eligible"].sum()),

                "prediction_lock_verified": True
            })

        check(
            "All registered primary models executed",
            runner.models_loaded == 24
        )

        check(
            "All synthetic prediction locks established",
            len(synthetic_loader.prediction_locks) == 3
        )

    # ------------------------------------------------------
    # 5. Save results
    # ------------------------------------------------------

    save_csv(
        TABLES /
        "10A_guarded_synthetic_inference_profiles.csv",

        pd.DataFrame(synthetic_profiles)
    )

    save_csv(
        TABLES /
        "10A_pipeline_reproduction_profiles.csv",

        pd.DataFrame(comparison_profiles)
    )

    contract = {
        "research_name": "DSHC",

        "phase": 9,

        "script": "10A",

        "runner_source_sha256":
            sha256(Path(__file__)),

        "guarded_loader_sha256":
            sha256(
                SCRIPTS /
                "10_guarded_empirical_inference.py"
            ),

        "primary_model_runner_implemented": True,

        "registered_models_validated": 24,

        "original_model_guards_modified": False,

        "synthetic_pipeline_reproduction": True,

        "complete_primary_prediction_schema_validated":
            True,

        "persistent_prediction_lock_validated":
            True,

        "prediction_overwrite_allowed": False,

        "operational_gold_inputs": False,

        "secondary_E00_runner":
            "PENDING",

        "empirical_calibration_execution":
            "PENDING",

        "empirical_model_inference_performed": False,

        "empirical_content_reads": 0,

        "additional_empirical_model_training": False,

        "primary_hypotheses_tested": False,

        "reserved_calibration_access_authorized": False,

        "outer_test_access_authorized": False,

        "formal_hypothesis_testing_authorized": False
    }

    save_json(
        CONFIG /
        "10A_guarded_model_inference_contract.json",
        contract
    )

    for item in inventory:

        check(
            f"Final frozen checksum: {item['path']}",

            sha256(
                FREEZE / item["path"]
            ) == item["sha256"]
        )

    for model_contract in [
        runner.base_contract,
        runner.error_contract,
        runner.action_contract
    ]:

        for record in model_contract[
            "registered_models"
        ]:

            check(
                f"Final model checksum: {record['model_path']}",

                sha256(
                    ROOT / record["model_path"]
                ) == record["model_sha256"]
            )

    save_csv(
        VALIDATED /
        "10A_guarded_model_validation_checks.csv",

        pd.DataFrame(CHECKS)
    )

    save_json(
        VALIDATED /
        "10A_guarded_model_inference_manifest.json",

        {
            "phase": 9,

            "script": "10A",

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

            "empirical_evaluation_performed": False
        }
    )

    # ------------------------------------------------------
    # 6. Final summary
    # ------------------------------------------------------

    print("\n" + "=" * 72)
    print("10A | FINAL GUARDED MODEL INFERENCE SUMMARY")
    print("=" * 72)

    print(
        f"Frozen artifacts verified    : {len(inventory)}"
    )

    print(
        f"Registered models executed   : {runner.models_loaded}"
    )

    print("Synthetic requirements       : 8")
    print("Synthetic prediction records : 24")

    print(
        f"Score reproduction checks    : {len(comparison_profiles)}"
    )

    print("Persistent prediction locks  : 3")

    print(
        f"Empirical content reads      : {empirical.content_reads}"
    )

    print(
        f"Validation checks            : {len(CHECKS)}"
    )

    print("Failed validation checks     : 0")

    print("\nSYNTHETIC PIPELINE PROFILES")

    print(
        pd.DataFrame(
            synthetic_profiles
        ).to_string(index=False)
    )

    print("\nRESEARCH STATUS")

    statuses = [
        ("Guarded primary model runner", "IMPLEMENTED"),

        ("Original pipeline reproduction", "PASS"),

        ("Complete primary prediction schema", "VALIDATED"),

        ("Persistent prediction checksums", "VALIDATED"),

        ("Prediction overwrite protection", "IMPLEMENTED"),

        ("Operational gold exclusion", "PRESERVED"),

        ("Empirical inference", "NOT PERFORMED"),

        ("Secondary E00 integration", "PENDING"),

        ("Empirical calibration execution", "PENDING"),

        ("Formal hypothesis testing", "BLOCKED"),

        ("Primary hypotheses H1/H2/H3", "UNTESTED"),

        ("Reserved calibration access", "BLOCKED"),

        ("Outer test access", "BLOCKED"),

        ("Frozen artifacts modified", "NO")
    ]

    for name, status in statuses:

        print(f"{name:37s}: {status}")

    print("\n" + "=" * 72)
    print("10A | GUARDED MODEL INFERENCE COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
