from pathlib import Path
from tempfile import TemporaryDirectory
import ast
import hashlib
import importlib.util
import json
import sys
import warnings

import numpy as np
import pandas as pd

from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning


ROOT = Path.cwd()
WORK = ROOT / "experiments/independent_evaluation"

SCRIPTS = WORK / "scripts"
CONFIG = WORK / "configs"
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

KEYS = [
    "requirementID",
    "projectID",
    "leakage_group"
]

EPSILON = 1e-6
MINIMUM_RECORDS = 30

SECONDARY_POLICIES = {
    "S01": "E00_probability",
    "S02": "E03_probability",
    "S03": "E04_probability",
    "AR01_FINE_ONLY": "AR01",
    "AR03_FINE_ONLY": "AR03"
}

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
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ) + "\n"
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


def json_safe(value):

    if isinstance(value, dict):

        return {
            key: json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, list):

        return [
            json_safe(item)
            for item in value
        ]

    if isinstance(value, np.generic):

        return json_safe(value.item())

    if isinstance(value, float):

        return value if np.isfinite(value) else None

    return value


def write_exclusive_json(path, content):

    with Path(path).open("x") as handle:

        json.dump(
            json_safe(content),
            handle,
            indent=2,
            allow_nan=False
        )


# ----------------------------------------------------------
# 2. Recover validated modules
# ----------------------------------------------------------

def recover_modules():

    contract10A = read_json(
        CONFIG /
        "10A_guarded_model_inference_contract.json"
    )

    runner_path = (
        SCRIPTS /
        "10A_guarded_model_inference.py"
    )

    check(
        "Primary inference runner integrity",

        sha256(runner_path)
        == contract10A["runner_source_sha256"]
    )

    primary = load_module(
        "dshc_primary_inference_runner",
        runner_path
    )

    loader = primary.recover_loader_module()

    return primary, loader


# ----------------------------------------------------------
# 3. Cache authorized operational inputs
# ----------------------------------------------------------

class CachedInputs:

    def __init__(self, loader, fold, role):

        self.loader = loader
        self.fold = fold
        self.role = role
        self.cached = None

    def __getattr__(self, name):

        return getattr(
            self.loader,
            name
        )

    def load_operational(self, fold, role):

        if (
            fold != self.fold
            or role != self.role
        ):

            raise PermissionError(
                "Cached partition mismatch"
            )

        self.loader.authorize(
            fold,
            role,
            "operational_inputs"
        )

        if self.cached is None:

            self.cached = (
                self.loader.load_operational(
                    fold,
                    role
                )
            )

        return self.cached


# ----------------------------------------------------------
# 4. Secondary inference runner
# ----------------------------------------------------------

class SecondaryInferenceRunner:

    def __init__(self, primary_module):

        self.primary_module = primary_module

        self.primary = (
            primary_module.PrimaryInferenceRunner()
        )

        self.secondary_contract = read_json(
            CONFIG /
            "05A_secondary_selective_policy_contract.json"
        )

        self.calibration_contract = read_json(
            CONFIG /
            "05C_final_calibration_protocol.json"
        )

        if (
            self.calibration_contract["approval_status"]
            != "APPROVED"
        ):

            raise PermissionError(
                "Calibration protocol not approved"
            )

        self.e00_registry = {
            "registered_models": [
                {
                    **record,
                    "model_id": "E00"
                }
                for record in self.secondary_contract[
                    "E00_model_registry"
                ]
            ]
        }

    def predict(self, loader, fold, role):

        loader.authorize(
            fold,
            role,
            "operational_inputs"
        )

        cached = CachedInputs(
            loader,
            fold,
            role
        )

        frame = self.primary.predict(
            cached,
            fold,
            role
        )

        primary_columns = list(
            frame.columns
        )

        batch = cached.load_operational(
            fold,
            role
        )

        labels = loader.classification_columns

        # Reconstruct the same registered feature matrix
        # using the actual operational predictions.

        probabilities = frame[[
            f"prob__{label}"
            for label in labels
        ]].to_numpy(dtype=float)

        trainable = frame[[
            f"trainable__{label}"
            for label in labels
        ]].to_numpy(dtype=int)

        prevalence = frame[[
            f"prevalence__{label}"
            for label in labels
        ]].to_numpy(dtype=float)

        raw = self.primary.operational.build_features(
            probabilities=probabilities,
            trainable=trainable,
            prevalence=prevalence,

            linguistic=batch[
                "linguistic_features"
            ].to_numpy(dtype=float),

            defect_probability=frame[
                "D02_probability"
            ].to_numpy(),

            target_names=labels,

            linguistic_names=loader.linguistic_columns,

            parent_count=9
        )

        e03_record, = [
            item
            for item in self.primary.error_contract[
                "registered_models"
            ]
            if item["outer_fold"] == fold
            and item["estimator"] == "E03"
        ]

        conventional = (
            self.primary.canonical.canonicalize(
                raw["E03"],
                e03_record["feature_columns"]
            )
        )

        e00, e00_record = self.primary.load_model(
            self.e00_registry,
            "E00",
            fold,
            "model_id"
        )

        column = e00_record["feature"]

        if column != "child_mean_binary_entropy":

            raise RuntimeError(
                "Unexpected E00 feature"
            )

        e00_features = conventional[
            [column]
        ].copy()

        frame["E00_probability"] = (
            self.primary.predict_error(
                e00,
                e00_features,
                [column],
                fold,
                loader.mode == "SYNTHETIC"
            )
        )

        # Child-only policies must not use the mixed
        # hierarchical FINE candidate.

        children = [
            label
            for label in labels
            if label.startswith("child__")
        ]

        child_candidates = []

        for _, row in frame.iterrows():

            selected = [
                label.split("__", 1)[1]
                for label in children
                if row[f"pred__{label}"] == 1
            ]

            child_candidates.append(
                json.dumps(sorted(selected))
            )

        frame["CHILD_ONLY_candidate"] = (
            child_candidates
        )

        fine_eligible = frame[
            "fine_eligible"
        ].to_numpy(dtype=bool)

        for policy, source in SECONDARY_POLICIES.items():

            score = frame[source].to_numpy(
                dtype=float
            )

            risk = np.full(
                len(frame),
                np.nan
            )

            risk[fine_eligible] = (
                score[fine_eligible]
            )

            frame[f"{policy}_action"] = np.where(
                fine_eligible,
                "FINE",
                "REVIEW"
            )

            frame[f"{policy}_risk"] = risk

        # S00 is a nonselective reference, including
        # empty child predictions.

        frame["S00_action"] = "NONSELECTIVE"

        self.primary.validate_prediction_schema(
            frame[primary_columns],
            loader,
            fold,
            role
        )

        self.validate_secondary_schema(
            frame,
            fine_eligible
        )

        return frame

    def validate_secondary_schema(
        self,
        frame,
        fine_eligible
    ):

        self.primary_module.probability_array(
            frame["E00_probability"].to_numpy(),
            (len(frame),)
        )

        for i, candidate in enumerate(
            frame["CHILD_ONLY_candidate"]
        ):

            labels = json.loads(candidate)

            if bool(labels) != bool(fine_eligible[i]):

                raise ValueError(
                    "Child-only eligibility mismatch"
                )

        expected_actions = np.where(
            fine_eligible,
            "FINE",
            "REVIEW"
        )

        for policy, source in SECONDARY_POLICIES.items():

            actions = frame[
                f"{policy}_action"
            ].to_numpy()

            risks = frame[
                f"{policy}_risk"
            ].to_numpy()

            if not np.array_equal(
                actions,
                expected_actions
            ):

                raise ValueError(
                    f"Secondary action mismatch: {policy}"
                )

            if not np.isnan(
                risks[~fine_eligible]
            ).all():

                raise ValueError(
                    f"Ineligible secondary risk: {policy}"
                )

            if not np.array_equal(
                risks[fine_eligible],

                frame[source].to_numpy()[
                    fine_eligible
                ]
            ):

                raise ValueError(
                    f"Secondary score mismatch: {policy}"
                )

            if not np.all(
                (risks[fine_eligible] >= 0)
                & (risks[fine_eligible] <= 1)
            ):

                raise ValueError(
                    f"Invalid secondary risk: {policy}"
                )

        return True

    def predict_and_lock(self, loader, fold, role):

        # Reuse the previously validated persistent
        # prediction artifact and locking method.

        return (
            self.primary_module.PrimaryInferenceRunner
            .predict_and_lock(
                self,
                loader,
                fold,
                role
            )
        )


# ----------------------------------------------------------
# 5. Secondary sigmoid recalibration
# ----------------------------------------------------------

def probability_logits(probabilities):

    p = np.asarray(
        probabilities,
        dtype=float
    )

    if (
        p.ndim != 1
        or len(p) == 0
        or not np.isfinite(p).all()
        or not np.all((p >= 0) & (p <= 1))
    ):

        raise ValueError(
            "Invalid probability input"
        )

    clipped = np.clip(
        p,
        EPSILON,
        1 - EPSILON
    )

    return np.log(
        clipped / (1 - clipped)
    ).reshape(-1, 1)


def fit_sigmoid(probabilities, outcomes):

    x = probability_logits(
        probabilities
    )

    y = np.asarray(outcomes)

    result = {
        "status": "NOT_FITTED",

        "records": len(y),

        "slope": None,

        "intercept": None
    }

    if (
        y.shape != (len(x),)
        or not np.isin(y, [0, 1]).all()
    ):

        raise ValueError(
            "Invalid calibration supervision"
        )

    if len(y) < MINIMUM_RECORDS:

        result["status"] = (
            "INFEASIBLE_INSUFFICIENT_SUPPORT"
        )

        return result

    if len(np.unique(y)) < 2:

        result["status"] = (
            "INFEASIBLE_SINGLE_CLASS"
        )

        return result

    if np.ptp(x) == 0:

        result["status"] = (
            "INFEASIBLE_CONSTANT_SCORES"
        )

        return result

    candidate = LogisticRegression(
        C=1.0,
        l1_ratio=0.0,
        solver="lbfgs",
        max_iter=2000,
        class_weight=None,
        random_state=42
    )

    with warnings.catch_warnings(record=True) as captured:

        warnings.simplefilter("always")

        candidate.fit(x, y)

    if any(
        issubclass(
            item.category,
            ConvergenceWarning
        )
        for item in captured
    ):

        result["status"] = (
            "INFEASIBLE_NONCONVERGENCE"
        )

        return result

    slope = float(
        candidate.coef_[0, 0]
    )

    intercept = float(
        candidate.intercept_[0]
    )

    if not np.isfinite([
        slope,
        intercept
    ]).all():

        result["status"] = (
            "INFEASIBLE_NONFINITE_MODEL"
        )

        return result

    if slope <= 0:

        result["status"] = (
            "INFEASIBLE_NONMONOTONIC_MAPPING"
        )

        return result

    result.update({
        "status": "FITTED",

        "slope": slope,

        "intercept": intercept
    })

    return result


def apply_sigmoid(probabilities, parameters):

    if parameters["status"] != "FITTED":

        return np.full(
            len(probabilities),
            np.nan
        )

    x = probability_logits(
        probabilities
    ).ravel()

    return expit(
        parameters["intercept"]
        + parameters["slope"] * x
    )


# ----------------------------------------------------------
# 6. Threshold transfer
# ----------------------------------------------------------

def apply_locked_threshold(
    scores,
    eligible,
    result
):

    scores = np.asarray(
        scores,
        dtype=float
    )

    eligible = np.asarray(
        eligible
    )

    if (
        scores.shape != eligible.shape
        or eligible.dtype != bool
        or not np.isfinite(scores[eligible]).all()
    ):

        raise ValueError(
            "Invalid threshold transfer input"
        )

    if not result["feasible"]:

        return {
            "selection_valid": False,

            "retained": np.zeros(
                len(scores),
                dtype=bool
            ),

            "coverage": np.nan
        }

    retained = eligible & (
        scores <= result["threshold"]
    )

    return {
        "selection_valid": True,

        "retained": retained,

        "coverage": float(
            retained.mean()
        )
    }


# ----------------------------------------------------------
# 7. Recover frozen loss and threshold utilities
# ----------------------------------------------------------

def recover_calibration_utilities(
    primary_module
):

    selective = primary_module.import_utility(
        FREEZE,
        "dshc_selective_policy.py"
    )

    matches = []

    for path in FREEZE.rglob("*.py"):

        tree = ast.parse(path.read_text())

        if any(
            isinstance(node, ast.FunctionDef)

            and node.name == "hierarchical_decision_loss"

            for node in tree.body
        ):

            matches.append(path)

    check(
        "Frozen hierarchical loss recovery",
        len(matches) == 1
    )

    loss_module = primary_module.import_utility(
        FREEZE,
        matches[0].name
    )

    return (
        selective.select_empirical_risk_threshold,

        loss_module.hierarchical_decision_loss
    )


def loss_value(
    hierarchical_loss,
    gold,
    prediction,
    child_to_parent
):

    result = hierarchical_loss(
        gold,
        prediction,
        child_to_parent
    )

    if isinstance(result, dict):

        result = result["loss"]

    value = float(result)

    if not np.isfinite(value) or not 0 <= value <= 1:

        raise ValueError(
            "Invalid hierarchical loss"
        )

    return value


# ----------------------------------------------------------
# 8. Authorized calibration-fold execution
# ----------------------------------------------------------

def calibrate_fold(
    loader,
    runner,
    fold,
    threshold_selector,
    hierarchical_loss
):

    role = "calibration"

    loader.authorize(
        fold,
        role,
        "operational_inputs"
    )

    loader.authorize(
        fold,
        role,
        "evaluation_targets"
    )

    auth = read_json(
        loader.authorization_path
    )

    if not (
        auth.get(
            "probability_recalibration_authorized"
        ) is True

        and auth.get(
            "empirical_threshold_calibration_authorized"
        ) is True
    ):

        raise PermissionError(
            "Calibration-specific authorization absent"
        )

    # All model outputs must be locked before
    # labels are loaded.

    predictions, receipt = (
        runner.predict_and_lock(
            loader,
            fold,
            role
        )
    )

    targets = loader.load_targets(
        fold,
        role
    )

    if not targets["metadata"].equals(
        predictions[KEYS]
    ):

        raise PermissionError(
            "Calibration outcome alignment mismatch"
        )

    child_columns = [
        name
        for name in loader.classification_columns
        if name.startswith("child__")
    ]

    gold = targets[
        "classification_targets"
    ][child_columns].to_numpy()

    predicted = predictions[[
        f"pred__{name}"
        for name in child_columns
    ]].to_numpy()

    outcomes = np.any(
        predicted != gold,
        axis=1
    ).astype(int)

    recalibrators = {}

    for estimator in ["E03", "E04"]:

        result = fit_sigmoid(
            predictions[
                f"{estimator}_probability"
            ].to_numpy(),

            outcomes
        )

        recalibrators[estimator] = {
            "outer_fold": fold,
            "estimator": estimator,
            **result
        }

    taxonomy_path, = FREEZE.rglob(
        "03_hierarchical_taxonomy.json"
    )

    child_to_parent = read_json(
        taxonomy_path
    )["child_to_parent"]

    gold_sets = []

    for row in gold:

        gold_sets.append({
            name.split("__", 1)[1]
            for name, value in zip(
                child_columns,
                row
            )
            if value == 1
        })

    thresholds = []

    for policy in ["S04", "S05"]:

        scores = predictions[
            f"{policy}_risk"
        ].to_numpy()

        eligible = predictions[
            "automated_eligible"
        ].to_numpy(dtype=bool)

        losses = np.full(
            len(predictions),
            np.nan
        )

        for i in np.flatnonzero(eligible):

            action = predictions.loc[
                i,
                f"{policy}_action"
            ]

            if action == "FINE":

                candidate = predictions.loc[
                    i,
                    "FINE_candidate"
                ]

            elif action == "PARENT":

                candidate = predictions.loc[
                    i,
                    "PARENT_candidate"
                ]

            else:

                raise RuntimeError(
                    "Unexpected eligible action"
                )

            losses[i] = loss_value(
                hierarchical_loss,
                gold_sets[i],
                set(json.loads(candidate)),
                child_to_parent
            )

        for target in [0.25, 0.50, 0.75]:

            result = threshold_selector(
                scores,
                losses,
                eligible,
                target_risk=target,
                minimum_retained=MINIMUM_RECORDS
            )

            thresholds.append({
                "outer_fold": fold,

                "policy": policy,

                "target_risk": target,

                **result
            })

    nonselective_losses = []

    for i in range(len(predictions)):

        labels = set(
            json.loads(
                predictions.loc[
                    i,
                    "CHILD_ONLY_candidate"
                ]
            )
        )

        nonselective_losses.append(
            loss_value(
                hierarchical_loss,
                gold_sets[i],
                labels,
                child_to_parent
            )
        )

    if (
        sha256(receipt["path"])
        != receipt["sha256"]
    ):

        raise PermissionError(
            "Predictions changed during calibration"
        )

    return {
        "outer_fold": fold,

        "records": len(predictions),

        "prediction_columns":
            len(predictions.columns),

        "prediction_receipt": receipt,

        "recalibrators": recalibrators,

        "thresholds": thresholds,

        "S00_mean_loss": float(
            np.mean(nonselective_losses)
        ),

        "primary_probabilities_modified": False,

        "primary_action_risks_modified": False
    }


# ----------------------------------------------------------
# 9. Complete calibration execution and locking
# ----------------------------------------------------------

def execute_calibration(
    loader,
    runner,
    threshold_selector,
    hierarchical_loss,
    artifact_directory,
    completion_path
):

    artifact_directory = Path(
        artifact_directory
    )

    completion_path = Path(
        completion_path
    )

    if completion_path.exists():

        raise PermissionError(
            "Calibration completion already recorded"
        )

    # Verify all three folds before opening content.

    for fold in [1, 2, 3]:

        loader.authorize(
            fold,
            "calibration",
            "operational_inputs"
        )

        loader.authorize(
            fold,
            "calibration",
            "evaluation_targets"
        )

    if loader.mode == "EMPIRICAL":

        auth = read_json(
            loader.authorization_path
        )

        if (
            auth.get("calibration_runner_sha256")
            != sha256(Path(__file__))
        ):

            raise PermissionError(
                "Unapproved calibration runner"
            )

        expected_completion_path = (
            VALIDATED /
            "phase10_calibration_completion_manifest.json"
        )

        if (
            completion_path.resolve()
            != expected_completion_path.resolve()
        ):

            raise PermissionError(
                "Invalid empirical completion path"
            )

    artifact_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    exported = []

    for fold in [1, 2, 3]:

        result = calibrate_fold(
            loader,
            runner,
            fold,
            threshold_selector,
            hierarchical_loss
        )

        results.append(result)

        parameter_path = (
            artifact_directory /
            f"calibration_outer_{fold:02d}_parameters.json"
        )

        write_exclusive_json(
            parameter_path,
            result
        )

        prediction_path = Path(
            result["prediction_receipt"]["path"]
        )

        receipt_path = (
            prediction_path.parent /
            f"calibration_outer_{fold:02d}_receipt.json"
        )

        for path in [
            parameter_path,
            prediction_path,
            receipt_path
        ]:

            exported.append({
                "path": str(path.resolve()),

                "sha256": sha256(path)
            })

        print(
            f"Calibration fold {fold} | "
            f"Records={result['records']} | Locked"
        )

    manifest = {
        "research_name": "DSHC",

        "mode": loader.mode,

        "status": "CALIBRATION_LOCKED",

        "completed_outer_folds": [1, 2, 3],

        "records": sum(
            item["records"]
            for item in results
        ),

        "exported_artifacts": exported,

        "outer_test_outcomes_loaded": False,

        "primary_probabilities_modified": False,

        "primary_action_risks_modified": False,

        "formal_risk_guarantee": False
    }

    write_exclusive_json(
        completion_path,
        manifest
    )

    return results, manifest


# ----------------------------------------------------------
# 10. Controlled recalibration validation
# ----------------------------------------------------------

def validate_recalibration():

    source_path = (
        SCRIPTS /
        "05C_probability_recalibration_protocol.py"
    )

    tree = ast.parse(
        source_path.read_text()
    )

    node, = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "ProbabilityRecalibrator"
    ]

    module = ast.Module(
        body=[node],
        type_ignores=[]
    )

    namespace = {
        "np": np,
        "EPSILON": EPSILON,
        "MINIMUM_RECORDS": MINIMUM_RECORDS,
        "LogisticRegression": LogisticRegression
    }

    exec(
        compile(
            ast.fix_missing_locations(module),
            str(source_path),
            "exec"
        ),
        namespace
    )

    p = np.linspace(
        0.05,
        0.95,
        60
    )

    y = (p >= 0.5).astype(int)

    reference = namespace[
        "ProbabilityRecalibrator"
    ]("E03", 1)

    reference.fit(
        p,
        y,
        "synthetic_calibration",
        1
    )

    result = fit_sigmoid(p, y)

    check(
        "Controlled sigmoid available",
        result["status"] == "FITTED"
    )

    check(
        "Approved sigmoid slope reproduced",
        np.isclose(
            result["slope"],
            reference.model.coef_[0, 0],
            atol=1e-10,
            rtol=0
        )
    )

    check(
        "Approved sigmoid probabilities reproduced",

        np.allclose(
            apply_sigmoid(p, result),

            reference.predict(
                p,
                "synthetic_evaluation",
                1
            ),

            atol=1e-10,
            rtol=0
        )
    )

    cases = [
        (
            p[:10],
            y[:10],
            "INFEASIBLE_INSUFFICIENT_SUPPORT"
        ),
        (
            p,
            np.zeros(len(p)),
            "INFEASIBLE_SINGLE_CLASS"
        ),
        (
            np.full(len(p), 0.5),
            y,
            "INFEASIBLE_CONSTANT_SCORES"
        ),
        (
            p,
            1 - y,
            "INFEASIBLE_NONMONOTONIC_MAPPING"
        )
    ]

    for scores, outcomes, expected in cases:

        check(
            f"Recalibration failure handling: {expected}",

            fit_sigmoid(
                scores,
                outcomes
            )["status"] == expected
        )

    return result


# ----------------------------------------------------------
# 11. Main validation
# ----------------------------------------------------------

def main():

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
    print("10B | SECONDARY AND CALIBRATION INTEGRATION")
    print("=" * 72)

    primary_module, loader_module = recover_modules()

    inventory = loader_module.verify_frozen()

    (
        _,
        _,
        classification_columns,
        linguistic_columns,
        _
    ) = loader_module.recover_empirical_registry(
        inventory
    )

    secondary_contract = read_json(
        CONFIG /
        "05A_secondary_selective_policy_contract.json"
    )

    calibration_contract = read_json(
        CONFIG /
        "05C_final_calibration_protocol.json"
    )

    for contract in [
        secondary_contract,
        calibration_contract
    ]:

        for path, expected in contract[
            "source_artifacts"
        ].items():

            check(
                f"Inherited source checksum: {path}",

                sha256(ROOT / path) == expected
            )

    manifest10A = read_json(
        VALIDATED /
        "10A_guarded_model_inference_manifest.json"
    )

    for item in manifest10A["exported_artifacts"]:

        check(
            f"10A artifact checksum: {item['path']}",

            sha256(ROOT / item["path"])
            == item["sha256"]
        )

    runner = SecondaryInferenceRunner(
        primary_module
    )

    threshold_selector, hierarchical_loss = (
        recover_calibration_utilities(
            primary_module
        )
    )

    validate_recalibration()

    # Actual loader remains unauthorized.

    empirical = loader_module.build_empirical_loader(
        "calibration",
        None
    )

    check(
        "Empirical secondary runner blocked",

        rejected(
            lambda: runner.predict(
                empirical,
                1,
                "calibration"
            )
        )
    )

    check(
        "Empirical calibration execution blocked",

        rejected(
            lambda: execute_calibration(
                empirical,
                runner,
                threshold_selector,
                hierarchical_loss,
                VALIDATED / "calibration",
                VALIDATED /
                "phase10_calibration_completion_manifest.json"
            )
        )
    )

    check(
        "No empirical content reads",
        empirical.content_reads == 0
    )

    check(
        "No models loaded under denied authorization",
        runner.primary.models_loaded == 0
    )

    # ------------------------------------------------------
    # Build synthetic calibration fixtures.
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
        "Original synthetic fixture recovery",
        len(fixtures) == 8
    )

    taxonomy_path, = FREEZE.rglob(
        "03_hierarchical_taxonomy.json"
    )

    child_to_parent = read_json(
        taxonomy_path
    )["child_to_parent"]

    with TemporaryDirectory(
        prefix="dshc_10B_calibration_"
    ) as temporary:

        directory = Path(temporary)

        metadata_rows = []

        texts = []

        features = []

        classification = []

        defects = []

        for fold in [1, 2, 3]:

            for i in range(40):

                fixture = fixtures[i % 8]

                identity = (
                    f"SYN10B_{fold}_{i:03d}"
                )

                metadata = {
                    "requirementID": identity,

                    "projectID":
                        f"SYN_CAL_{fold}_{i // 8}",

                    "leakage_group":
                        f"SYN_COMPONENT_{fold}_{i // 8}"
                }

                metadata_rows.append({
                    **metadata,

                    "outer_fold": fold
                })

                texts.append({
                    **metadata,

                    "requirementText": fixture["text"]
                })

                linguistic = {
                    name: 0.0
                    for name in linguistic_columns
                }

                linguistic["word_count"] = len(
                    fixture["text"].split()
                )

                linguistic["character_count"] = len(
                    fixture["text"]
                )

                features.append({
                    "requirementID": identity,

                    **linguistic
                })

                labels = {
                    name: 0
                    for name in classification_columns
                }

                for child in fixture["gold"]:

                    labels[f"child__{child}"] = 1

                    parent = child_to_parent[child]

                    labels[f"parent__{parent}"] = 1

                classification.append({
                    "requirementID": identity,

                    "projectID": metadata["projectID"],

                    **labels
                })

                defects.append({
                    "requirementID": identity,

                    "projectID": metadata["projectID"],

                    "non_conformance":
                        fixture["non_conformance"]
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

        for name, values in [
            ("text", texts),

            ("features", features),

            ("classification", classification),

            ("defect", defects)
        ]:

            path = directory / f"{name}.csv"

            pd.DataFrame(values).to_csv(
                path,
                index=False
            )

            registry[name] = {
                "path": str(path),

                "sha256": sha256(path)
            }

        mock_contract = directory / "guard.json"

        mock_contract.write_text(
            json.dumps({
                "mode": "SYNTHETIC"
            })
        )

        mock_authorization = directory / "authorization.json"

        mock_authorization.write_text(
            json.dumps({
                "research_name": "DSHC",

                "mode": "SYNTHETIC",

                "access_kind": "CALIBRATION_ONLY",

                "researcher_explicit_approval": True,

                "independent_prediction_authorized": True,

                "additional_model_training_authorized": False,

                "probability_recalibration_authorized": True,

                "empirical_threshold_calibration_authorized": True,

                "permitted_roles": ["calibration"],

                "permitted_outer_folds": [1, 2, 3],

                "operations": {
                    "operational_inputs": True,

                    "evaluation_targets": True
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

        completion_path = (
            directory /
            "synthetic_calibration_completion.json"
        )

        results, completion = execute_calibration(
            synthetic_loader,

            runner,

            threshold_selector,

            hierarchical_loss,

            directory / "calibration",

            completion_path
        )

        check(
            "All 27 registered models executed",
            runner.primary.models_loaded == 27
        )

        check(
            "Synthetic calibration completed",
            completion["records"] == 120

            and completion["completed_outer_folds"]
            == [1, 2, 3]
        )

        for artifact in completion[
            "exported_artifacts"
        ]:

            check(
                "Locked calibration artifact integrity",

                sha256(artifact["path"])
                == artifact["sha256"]
            )

        check(
            "Repeated calibration execution blocked",

            rejected(
                lambda: execute_calibration(
                    synthetic_loader,

                    runner,

                    threshold_selector,

                    hierarchical_loss,

                    directory / "calibration",

                    completion_path
                )
            )
        )

        recalibration_profiles = []

        threshold_profiles = []

        fold_profiles = []

        for result in results:

            fold_profiles.append({
                "outer_fold":
                    result["outer_fold"],

                "records":
                    result["records"],

                "prediction_columns":
                    result["prediction_columns"],

                "S00_mean_loss":
                    result["S00_mean_loss"]
            })

            recalibration_profiles.extend(
                result["recalibrators"].values()
            )

            threshold_profiles.extend(
                result["thresholds"]
            )

    check(
        "Registered recalibration jobs",
        len(recalibration_profiles) == 6
    )

    check(
        "Registered threshold jobs",
        len(threshold_profiles) == 18
    )

    # ------------------------------------------------------
    # 12. Controlled threshold transfer
    # ------------------------------------------------------

    scores = np.linspace(
        0.01,
        0.99,
        60
    )

    losses = np.linspace(
        0.0,
        1.0,
        60
    )

    eligible = np.ones(
        60,
        dtype=bool
    )

    threshold = threshold_selector(
        scores,

        losses,

        eligible,

        target_risk=0.50,

        minimum_retained=30
    )

    check(
        "Controlled calibration threshold feasible",
        threshold["feasible"]
    )

    transferred = apply_locked_threshold(
        np.array([0.1, 0.6, 0.9]),

        np.ones(3, dtype=bool),

        threshold
    )

    check(
        "Frozen threshold transfer",

        np.array_equal(
            transferred["retained"],

            np.array([0.1, 0.6, 0.9])
            <= threshold["threshold"]
        )
    )

    # ------------------------------------------------------
    # 13. Save integration artifacts
    # ------------------------------------------------------

    save_csv(
        TABLES /
        "10B_synthetic_calibration_profiles.csv",

        pd.DataFrame(fold_profiles)
    )

    save_csv(
        TABLES /
        "10B_synthetic_probability_recalibration.csv",

        pd.DataFrame(recalibration_profiles)
    )

    save_csv(
        TABLES /
        "10B_synthetic_calibration_thresholds.csv",

        pd.DataFrame(threshold_profiles)
    )

    contract = {
        "research_name": "DSHC",

        "phase": 9,

        "script": "10B",

        "calibration_runner_sha256":
            sha256(Path(__file__)),

        "registered_models_validated": 27,

        "secondary_E00_inference":
            "SYNTHETIC_VALIDATED",

        "registered_strategies": [
            "S00", "S01", "S02",
            "S03", "S04", "S05"
        ],

        "additional_ablations": [
            "AR01_FINE_ONLY",
            "AR03_FINE_ONLY"
        ],

        "secondary_prediction_lock":
            "SYNTHETIC_VALIDATED",

        "secondary_probability_recalibration":
            "SYNTHETIC_VALIDATED",

        "threshold_calibration_policies": [
            "S04", "S05"
        ],

        "calibration_thresholds_role":
            "SECONDARY_EXPLORATORY",

        "calibration_risk_targets": [
            0.25, 0.5, 0.75
        ],

        "minimum_calibration_records": 30,

        "calibration_execution_implemented": True,

        "calibration_completion_lock_validated": True,

        "primary_H2_probabilities_modified": False,

        "primary_action_risks_modified": False,

        "empirical_calibration_performed": False,

        "empirical_content_reads": 0,

        "reserved_calibration_access_authorized": False,

        "outer_test_access_authorized": False,

        "formal_risk_guarantee": False,

        "primary_hypotheses_tested": False
    }

    save_json(
        CONFIG /
        "10B_secondary_calibration_contract.json",

        contract
    )

    for item in inventory:

        check(
            f"Final frozen checksum: {item['path']}",

            sha256(
                FREEZE / item["path"]
            ) == item["sha256"]
        )

    for record in secondary_contract[
        "E00_model_registry"
    ]:

        check(
            f"Final E00 checksum: {record['outer_fold']}",

            sha256(ROOT / record["model_path"])
            == record["model_sha256"]
        )

    save_csv(
        VALIDATED /
        "10B_secondary_calibration_validation_checks.csv",

        pd.DataFrame(CHECKS)
    )

    save_json(
        VALIDATED /
        "10B_secondary_calibration_manifest.json",

        {
            "phase": 9,

            "script": "10B",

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
    # 14. Final summary
    # ------------------------------------------------------

    print("\n" + "=" * 72)
    print("10B | FINAL SECONDARY CALIBRATION SUMMARY")
    print("=" * 72)

    print(
        f"Frozen artifacts verified    : {len(inventory)}"
    )

    print(
        f"Registered models executed   : {runner.primary.models_loaded}"
    )

    print("Synthetic calibration records: 120")
    print("Registered selective policies: 6")
    print("Additional ablations         : 2")
    print("Recalibration jobs           : 6")
    print("Threshold calibration jobs   : 18")

    print(
        "Available recalibrators       :",
        sum(
            item["status"] == "FITTED"
            for item in recalibration_profiles
        )
    )

    print(
        "Feasible thresholds           :",
        sum(
            item["feasible"]
            for item in threshold_profiles
        )
    )

    print(
        f"Empirical content reads      : {empirical.content_reads}"
    )

    print(
        f"Validation checks            : {len(CHECKS)}"
    )

    print("Failed validation checks     : 0")

    print("\nSYNTHETIC RECALIBRATION PROFILES")

    print(
        pd.DataFrame(
            recalibration_profiles
        )[[
            "outer_fold",
            "estimator",
            "status",
            "records",
            "slope"
        ]].to_string(index=False)
    )

    print("\nRESEARCH STATUS")

    statuses = [
        ("Secondary E00 inference", "VALIDATED"),

        ("All selective strategy definitions", "INTEGRATED"),

        ("FINE-only ablations", "INTEGRATED"),

        ("Secondary probability recalibration", "SYNTHETIC VALIDATED"),

        ("Calibration threshold selection", "SYNTHETIC VALIDATED"),

        ("Calibration completion locking", "VALIDATED"),

        ("Empirical calibration runner", "IMPLEMENTED"),

        ("Primary H2 probabilities", "PRESERVED"),

        ("Primary action-risk estimates", "PRESERVED"),

        ("Empirical calibration execution", "NOT PERFORMED"),

        ("Primary hypotheses H1/H2/H3", "UNTESTED"),

        ("Reserved calibration access", "BLOCKED"),

        ("Outer test access", "BLOCKED"),

        ("Frozen artifacts modified", "NO")
    ]

    for name, status in statuses:

        print(f"{name:38s}: {status}")

    print("\n" + "=" * 72)
    print("10B | SECONDARY CALIBRATION INTEGRATION COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
