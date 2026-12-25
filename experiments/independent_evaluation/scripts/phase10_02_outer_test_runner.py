from pathlib import Path
from fractions import Fraction

import argparse
import hashlib
import importlib.util
import json
import math
import sys

import numpy as np
import pandas as pd


ROOT = Path.cwd()

WORK = ROOT / "experiments/independent_evaluation"

SCRIPTS = WORK / "scripts"
CONFIGS = WORK / "configs"
VALIDATED = WORK / "outputs/validated"
TABLES = WORK / "outputs/tables"

LOCKED = WORK / "outputs/predictions/locked"

COMPLETION = (
    VALIDATED /
    "phase10_calibration_completion_manifest.json"
)

TRANSFER = (
    CONFIGS /
    "phase10_01_calibration_transfer_contract.json"
)

CONTRACT = (
    CONFIGS /
    "phase10_02_outer_test_runner_contract.json"
)

TEST_AUTH = (
    CONFIGS /
    "11_test_execution_authorization.json"
)

TEST_COMPLETION = (
    VALIDATED /
    "phase10_outer_test_prediction_manifest.json"
)

CALIBRATION_AUTH = (
    CONFIGS /
    "11_calibration_execution_authorization.json"
)

CALIBRATION_SOURCE = (
    SCRIPTS /
    "10B_secondary_calibration_integration.py"
)

EXPECTED_CALIBRATION_HASH = (
    "8669410f218aba125d5475984eba9420bd"
    "8c96673f667739cc0c522c44860d35"
)

EXPECTED_TEST_COUNTS = {
    1: 562,
    2: 507,
    3: 657
}

KEYS = [
    "requirementID",
    "projectID",
    "leakage_group"
]

POLICIES = [
    "S01",
    "S02",
    "S03",
    "S04",
    "S05",
    "AR01_FINE_ONLY",
    "AR03_FINE_ONLY"
]

REGISTERED_COVERAGE_GRID = [
    0.6, 0.7, 0.8, 0.9, 1.0
]

DESCRIPTIVE_COVERAGE_GRID = [
    0.1, 0.2, 0.3, 0.4, 0.5
]

COVERAGE_GRID = sorted(
    REGISTERED_COVERAGE_GRID
    + DESCRIPTIVE_COVERAGE_GRID
)

RISK_TARGETS = [
    0.25, 0.50, 0.75
]

OPERATIONAL_COVARIATES = [
    "word_count",
    "contains_mandatory_modal",
    "contains_weak_modal",
    "contains_and"
]

CHECKS = []


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed
    })

    if not passed:
        raise RuntimeError(name)


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def resolve_path(path):

    path = Path(path)

    if not path.is_absolute():
        path = ROOT / path

    return path.resolve()


def relative(path):

    return str(
        Path(path).resolve().relative_to(ROOT)
    )


def save_exclusive_json(path, value):

    with Path(path).open("x", encoding="utf-8") as handle:

        json.dump(
            value,
            handle,
            indent=2,
            allow_nan=False
        )


def save_exclusive_csv(path, frame):

    with Path(path).open("x", encoding="utf-8") as handle:

        frame.to_csv(handle, index=False)


def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module


# ==========================================================
# Calibration integrity and registered parameter recovery
# ==========================================================

def recover_calibration():

    check(
        "Calibration completion unchanged",
        sha256(COMPLETION) == EXPECTED_CALIBRATION_HASH
    )

    completion = read_json(COMPLETION)

    transfer = read_json(TRANSFER)

    check(
        "Calibration completion locked",
        completion["status"] == "CALIBRATION_LOCKED"
    )

    check(
        "Calibration transfer registered",
        transfer["transfer_locked_parameters_without_refitting"]
        is True
    )

    check(
        "Transfer bound to calibration completion",
        transfer["calibration_completion_sha256"]
        == EXPECTED_CALIBRATION_HASH
    )

    check(
        "Primary coverage unchanged",
        transfer["primary_coverage"] == 0.8
    )

    inventory = {}

    for item in completion["exported_artifacts"]:

        path = resolve_path(item["path"])

        check(
            f"Calibration artifact verified: {path.name}",
            sha256(path) == item["sha256"]
        )

        inventory[path] = item["sha256"]

    check(
        "Nine calibration artifacts verified",
        len(inventory) == 9
    )

    for raw, digest in transfer["source_artifacts"].items():

        path = resolve_path(raw)

        check(
            f"Transfer source verified: {path.name}",
            inventory.get(path) == digest
            and sha256(path) == digest
        )

    for raw, digest in transfer["generated_artifacts"].items():

        path = resolve_path(raw)

        check(
            f"Assessment artifact verified: {path.name}",
            sha256(path) == digest
        )

    parameters = {}

    predictions = {}

    for fold in [1, 2, 3]:

        for filename, destination in [
            (
                f"calibration_outer_{fold:02d}_parameters.json",
                parameters
            ),
            (
                f"calibration_outer_{fold:02d}_predictions.csv",
                predictions
            )
        ]:

            matches = [
                path for path in inventory
                if path.name == filename
            ]

            check(
                f"Registered calibration file: {filename}",
                len(matches) == 1
            )

            destination[fold] = matches[0]

    return parameters, predictions


# ==========================================================
# Reuse verified Phase 9 numerical utilities
# ==========================================================

def recover_modules():

    authorization = read_json(CALIBRATION_AUTH)

    check(
        "Original calibration implementation verified",
        sha256(CALIBRATION_SOURCE)
        == authorization["calibration_runner_sha256"]
    )

    sys.path.insert(0, str(SCRIPTS))

    calibration = load_module(
        "dshc_phase10_secondary_runner",
        CALIBRATION_SOURCE
    )

    primary, loader_module = (
        calibration.recover_modules()
    )

    return calibration, primary, loader_module


# ==========================================================
# Fixed-coverage selection
# ==========================================================

def fixed_budget_selection(scores, eligible, ids, coverage):

    scores = np.asarray(scores, dtype=float)

    eligible = np.asarray(eligible, dtype=bool)

    ids = np.asarray(ids, dtype=str)

    n = len(ids)

    if n == 0:
        raise ValueError("Empty evaluation population")

    if len(set(ids)) != n:
        raise ValueError("Duplicate requirement identifiers")

    if scores.shape != (n,) or eligible.shape != (n,):
        raise ValueError("Selection shape mismatch")

    budget = Fraction(str(coverage))

    if not 0 < budget <= 1:
        raise ValueError("Invalid coverage budget")

    if not np.isfinite(scores[eligible]).all():
        raise ValueError("Nonfinite eligible scores")

    if not np.isnan(scores[~eligible]).all():
        raise ValueError("Ineligible scores must be unavailable")

    if not (
        (scores[eligible] >= 0)
        & (scores[eligible] <= 1)
    ).all():
        raise ValueError("Risk outside registered range")

    required = math.ceil(budget * n)

    indices = np.flatnonzero(eligible)

    retained = np.zeros(n, dtype=bool)

    feasible = len(indices) >= required

    if feasible:

        order = np.lexsort((
            ids[indices],
            scores[indices]
        ))

        retained[indices[order[:required]]] = True

    return {
        "selection_valid": feasible,
        "retained": retained,
        "required_records": required,
        "eligible_records": len(indices),
        "coverage": (
            float(retained.mean())
            if feasible else np.nan
        )
    }


def policy_arrays(frame, policy):

    scores = frame[
        f"{policy}_risk"
    ].to_numpy(dtype=float)

    actions = frame[
        f"{policy}_action"
    ].astype(str).to_numpy()

    eligible = actions != "REVIEW"

    check(
        f"{policy}: valid preferred actions",
        np.isin(
            actions,
            ["FINE", "PARENT", "REVIEW"]
        ).all()
    )

    check(
        f"{policy}: eligible risk alignment",
        np.array_equal(
            eligible,
            np.isfinite(scores)
        )
    )

    check(
        f"{policy}: unavailable risks are NaN",
        np.isnan(scores[~eligible]).all()
    )

    check(
        f"{policy}: bounded eligible risks",
        (
            (scores[eligible] >= 0)
            & (scores[eligible] <= 1)
        ).all()
    )

    return scores, actions, eligible


# ==========================================================
# Build predetermined decisions before loading outcomes
# ==========================================================

def build_decisions(frame, parameters, calibration):

    ids = frame["requirementID"].astype(str).to_numpy()

    fold = int(frame["outer_fold"].iloc[0])

    n = len(frame)

    jobs = []
    decisions = []

    _, _, eligible04 = policy_arrays(frame, "S04")
    _, _, eligible05 = policy_arrays(frame, "S05")

    check(
        f"Fold {fold}: matched primary eligibility",
        np.array_equal(eligible04, eligible05)
    )

    def record_job(policy, mode, target, result, actions):

        valid = bool(result["selection_valid"])

        retained = np.asarray(
            result["retained"],
            dtype=bool
        )

        final_actions = np.where(
            retained,
            actions,
            "REVIEW"
        )

        check(
            f"Fold {fold}/{policy}/{mode}/{target}: "
            "invalid budget retains no records",
            valid or not retained.any()
        )

        job_id = (
            f"{fold}_{policy}_{mode}_{target:.2f}"
        )

        jobs.append({
            "job_id": job_id,
            "outer_fold": fold,
            "policy": policy,
            "mode": mode,
            "target": target,
            "population": n,
            "selection_valid": valid,
            "retained_records": int(retained.sum()),
            "actual_coverage": result["coverage"]
        })

        detail = frame[KEYS].copy()

        detail["outer_fold"] = fold

        detail["job_id"] = job_id
        detail["policy"] = policy
        detail["mode"] = mode
        detail["target"] = target
        detail["selection_valid"] = valid
        detail["retained"] = retained.astype(int)
        detail["final_action"] = final_actions

        decisions.append(detail)

    # S00 is the nonselective child-only reference.
    record_job(
        "S00",
        "NONSELECTIVE_REFERENCE",
        1.0,
        {
            "selection_valid": True,
            "retained": np.ones(n, dtype=bool),
            "coverage": 1.0
        },
        np.full(n, "NONSELECTIVE")
    )

    # Fixed-coverage decisions.
    for policy in POLICIES:

        scores, actions, eligible = policy_arrays(
            frame,
            policy
        )

        for coverage in COVERAGE_GRID:

            result = fixed_budget_selection(
                scores,
                eligible,
                ids,
                coverage
            )

            if result["selection_valid"]:

                check(
                    f"Exact retained count: "
                    f"{fold}/{policy}/{coverage}",
                    result["retained"].sum()
                    == result["required_records"]
                )

            mode = (
                "REGISTERED_FIXED_COVERAGE"
                if coverage in REGISTERED_COVERAGE_GRID
                else "DESCRIPTIVE_FIXED_COVERAGE"
            )

            record_job(
                policy,
                mode,
                coverage,
                result,
                actions
            )

    # Locked empirical threshold transfer.
    for item in parameters["thresholds"]:

        policy = item["policy"]
        target = float(item["target_risk"])

        scores, actions, eligible = policy_arrays(
            frame,
            policy
        )

        result = calibration.apply_locked_threshold(
            scores,
            eligible,
            item
        )

        record_job(
            policy,
            "CALIBRATION_THRESHOLD_TRANSFER",
            target,
            result,
            actions
        )

    # Secondary recalibrated probabilities.
    recalibrated = frame[KEYS].copy()

    recalibrated["outer_fold"] = fold

    for estimator in ["E03", "E04"]:

        original = frame[
            f"{estimator}_probability"
        ].to_numpy(dtype=float)

        probability = calibration.apply_sigmoid(
            original,
            parameters["recalibrators"][estimator]
        )

        check(
            f"Fold {fold}/{estimator}: "
            "valid recalibrated probabilities",
            probability.shape == (n,)
            and np.isfinite(probability).all()
            and np.all(
                (probability >= 0)
                & (probability <= 1)
            )
        )

        recalibrated[
            f"{estimator}_recalibrated_probability"
        ] = probability

    job_frame = pd.DataFrame(jobs)

    check(
        f"Fold {fold}: unique policy jobs",
        job_frame["job_id"].is_unique
    )

    check(
        f"Fold {fold}: complete policy jobs",
        len(job_frame) == 77
    )

    return (
        job_frame,
        pd.concat(decisions, ignore_index=True),
        recalibrated
    )


# ==========================================================
# Capture operational H1 adjustment covariates
# ==========================================================

def capture_covariates(batch, frame):

    metadata = batch["metadata"].reset_index(drop=True)

    expected = frame[KEYS].reset_index(drop=True)

    check(
        "Operational metadata aligned",
        metadata[KEYS].astype(str).equals(
            expected.astype(str)
        )
    )

    linguistic = batch[
        "linguistic_features"
    ].reset_index(drop=True)

    check(
        "Required H1 operational features available",
        set(OPERATIONAL_COVARIATES).issubset(
            linguistic.columns
        )
    )

    features = linguistic[
        OPERATIONAL_COVARIATES
    ].copy()

    check(
        "Operational covariates finite",
        np.isfinite(
            features.to_numpy(dtype=float)
        ).all()
    )

    check(
        "Word count positive",
        features["word_count"].gt(0).all()
    )

    for column in OPERATIONAL_COVARIATES[1:]:

        check(
            f"Binary linguistic covariate: {column}",
            features[column].isin([0, 1]).all()
        )

    output = expected.copy()

    output["outer_fold"] = int(
        frame["outer_fold"].iloc[0]
    )

    for column in OPERATIONAL_COVARIATES:

        output[column] = features[column]

    output["log_word_count"] = np.log1p(
        output["word_count"]
    )

    return output


# ==========================================================
# Validate controlled fixtures
# ==========================================================

def validate_fixtures():

    ids = ["B", "A", "C", "D"]

    scores = np.array([
        0.1, 0.1, 0.2, np.nan
    ])

    eligible = np.array([
        True, True, True, False
    ])

    result = fixed_budget_selection(
        scores,
        eligible,
        ids,
        0.25
    )

    check(
        "Deterministic lexical tie-breaking",
        result["retained"].tolist()
        == [False, True, False, False]
    )

    result = fixed_budget_selection(
        scores,
        eligible,
        ids,
        0.75
    )

    check(
        "Exact feasible budget",
        result["selection_valid"]
        and result["retained"].sum() == 3
    )

    result = fixed_budget_selection(
        scores,
        eligible,
        ids,
        0.8
    )

    check(
        "Infeasible primary budget preserved",
        not result["selection_valid"]
        and np.isnan(result["coverage"])
        and not result["retained"].any()
    )

    fixture = pd.DataFrame({
        "requirementID": ["A", "B"],
        "projectID": ["P01", "P02"],
        "leakage_group": ["G01", "G02"],
        "outer_fold": [1, 1]
    })

    features = pd.DataFrame({
        "word_count": [10, 30],
        "contains_mandatory_modal": [1, 0],
        "contains_weak_modal": [0, 1],
        "contains_and": [1, 1]
    })

    output = capture_covariates(
        {
            "metadata": fixture[KEYS].copy(),
            "linguistic_features": features
        },
        fixture
    )

    check(
        "H1 log word count transformation",
        np.allclose(
            output["log_word_count"],
            np.log1p([10, 30])
        )
    )


# ==========================================================
# Replay locked calibration predictions
# ==========================================================

def validate_calibration_replay(
    parameter_paths,
    prediction_paths,
    calibration
):

    all_jobs = []

    for fold in [1, 2, 3]:

        frame = pd.read_csv(
            prediction_paths[fold],
            dtype={key: str for key in KEYS}
        )

        parameters = read_json(parameter_paths[fold])

        jobs, decisions, _ = build_decisions(
            frame,
            parameters,
            calibration
        )

        transferred = jobs.loc[
            jobs["mode"].eq(
                "CALIBRATION_THRESHOLD_TRANSFER"
            )
        ]

        for item in parameters["thresholds"]:

            matched = transferred.loc[
                transferred["policy"].eq(item["policy"])
                & transferred["target"].eq(
                    item["target_risk"]
                )
            ]

            check(
                f"Fold {fold}: unique transfer replay",
                len(matched) == 1
            )

            observed = matched.iloc[0]

            check(
                f"Fold {fold}/{item['policy']}/"
                f"{item['target_risk']}: "
                "locked threshold coverage reproduced",
                int(observed["retained_records"])
                == item["records"]
                and np.isclose(
                    observed["actual_coverage"],
                    item["coverage"],
                    atol=1e-12,
                    rtol=0
                )
            )

        check(
            f"Fold {fold}: complete decision records",
            len(decisions) == len(frame) * len(jobs)
        )

        all_jobs.append(jobs)

        print(
            f"Calibration replay fold {fold}: PASS | "
            f"Policy jobs={len(jobs)}"
        )

    return pd.concat(
        all_jobs,
        ignore_index=True
    )


# ==========================================================
# Future empirical test execution
# Not authorized during Step 02 validation
# ==========================================================

def execute_outer_test(
    authorization_hash,
    parameter_paths,
    calibration,
    primary,
    loader_module
):

    check(
        "Explicit outer test authorization supplied",
        authorization_hash is not None
    )

    check(
        "Outer test authorization checksum verified",
        sha256(TEST_AUTH) == authorization_hash
    )

    authorization = read_json(TEST_AUTH)

    check(
        "Researcher explicitly authorized outer test",
        authorization["researcher_explicit_approval"]
        is True
        and authorization["outer_test_access_authorized"]
        is True
    )

    check(
        "Only outer test role authorized",
        authorization["permitted_roles"] == ["test"]
    )

    check(
        "Runner implementation bound to authorization",
        authorization["outer_test_runner_sha256"]
        == sha256(Path(__file__))
    )

    check(
        "Runner contract bound to authorization",
        authorization["outer_test_runner_contract_sha256"]
        == sha256(CONTRACT)
    )

    check(
        "Calibration completion bound to authorization",
        authorization["calibration_completion_sha256"]
        == EXPECTED_CALIBRATION_HASH
    )

    check(
        "No previous outer test execution",
        not TEST_COMPLETION.exists()
        and not list(LOCKED.glob("test_outer_*"))
    )

    contract = read_json(CONTRACT)

    for path, digest in contract["source_artifacts"].items():

        check(
            f"Runner source integrity: {path}",
            sha256(resolve_path(path)) == digest
        )

    loader = loader_module.build_empirical_loader(
        "test",
        authorization_hash
    )

    runner = calibration.SecondaryInferenceRunner(
        primary
    )

    # Preflight all folds before predicting.
    for fold in EXPECTED_TEST_COUNTS:

        loader.authorize(
            fold,
            "test",
            "operational_inputs"
        )

        check(
            f"Fold {fold}: exact registered test population",
            len(loader.partitions[(fold, "test")])
            == EXPECTED_TEST_COUNTS[fold]
        )

    check(
        "Required linguistic schema registered",
        set(OPERATIONAL_COVARIATES).issubset(
            loader.linguistic_columns
        )
    )

    artifacts = []

    total_records = 0

    for fold, expected in EXPECTED_TEST_COUNTS.items():

        frame, receipt = runner.predict_and_lock(
            loader,
            fold,
            "test"
        )

        check(
            f"Fold {fold}: exact prediction population",
            len(frame) == expected
        )

        # Operational-only load.
        # No target-loading method is called.
        batch = loader.load_operational(
            fold,
            "test"
        )

        covariates = capture_covariates(
            batch,
            frame
        )

        parameters = read_json(
            parameter_paths[fold]
        )

        jobs, decisions, recalibrated = build_decisions(
            frame,
            parameters,
            calibration
        )

        outputs = {
            "operational_covariates": covariates,
            "policy_jobs": jobs,
            "policy_decisions": decisions,
            "recalibrated_probabilities": recalibrated
        }

        for suffix, data in outputs.items():

            path = (
                LOCKED /
                f"test_outer_{fold:02d}_{suffix}.csv"
            )

            save_exclusive_csv(path, data)

            artifacts.append({
                "path": relative(path),
                "sha256": sha256(path)
            })

        prediction_path = Path(receipt["path"])

        receipt_path = (
            LOCKED /
            f"test_outer_{fold:02d}_receipt.json"
        )

        check(
            f"Fold {fold}: original predictions unchanged",
            sha256(prediction_path) == receipt["sha256"]
        )

        for path in [
            prediction_path,
            receipt_path
        ]:

            artifacts.append({
                "path": relative(path),
                "sha256": sha256(path)
            })

        total_records += len(frame)

        print(
            f"Outer test fold {fold}: "
            f"{len(frame)} predictions locked"
        )

    check(
        "Exact total outer test population",
        total_records == 1726
    )

    for artifact in artifacts:

        check(
            "Final locked artifact verified",
            sha256(
                resolve_path(artifact["path"])
            ) == artifact["sha256"]
        )

    check(
        "All 18 prediction-related artifacts registered",
        len(artifacts) == 18
    )

    completion = {
        "research_name": "DSHC",
        "status": "OUTER_TEST_PREDICTIONS_LOCKED",
        "completed_outer_folds": [1, 2, 3],
        "records": total_records,
        "outer_test_outcomes_loaded": False,
        "primary_probabilities_modified": False,
        "primary_action_risks_modified": False,
        "additional_model_training_performed": False,
        "calibration_completion_sha256":
            EXPECTED_CALIBRATION_HASH,
        "authorization_sha256": authorization_hash,
        "runner_contract_sha256": sha256(CONTRACT),
        "exported_artifacts": artifacts
    }

    save_exclusive_json(
        TEST_COMPLETION,
        completion
    )

    print("\nAll outer test predictions locked.")
    print("Outer test outcomes loaded: NO")
    print("Completion checksum:", sha256(TEST_COMPLETION))


# ==========================================================
# Main
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--execute",
        action="store_true"
    )

    parser.add_argument(
        "--authorization-sha256"
    )

    args = parser.parse_args()

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 10 | INDEPENDENT EMPIRICAL EVALUATION")
    print("02 | FINAL OUTER TEST RUNNER")
    print("=" * 72)

    if not args.execute:

        check(
            "Outer test authorization absent",
            not TEST_AUTH.exists()
        )

        check(
            "Outer test predictions absent",
            not TEST_COMPLETION.exists()
            and not list(LOCKED.glob("test_outer_*"))
        )

    parameters, predictions = recover_calibration()

    calibration, primary, loader_module = recover_modules()

    if args.execute:

        execute_outer_test(
            args.authorization_sha256,
            parameters,
            calibration,
            primary,
            loader_module
        )

        return

    validate_fixtures()

    jobs = validate_calibration_replay(
        parameters,
        predictions,
        calibration
    )

    check(
        "All calibration replay jobs completed",
        len(jobs) == 231
    )

    primary_replay = jobs.loc[
        jobs["policy"].isin(["S04", "S05"])
        & jobs["mode"].eq(
            "REGISTERED_FIXED_COVERAGE"
        )
        & jobs["target"].eq(0.8)
    ]

    check(
        "Six primary feasibility profiles",
        len(primary_replay) == 6
    )

    jobs.to_csv(
        TABLES /
        "phase10_02_calibration_policy_replay.csv",
        index=False
    )

    pd.DataFrame(CHECKS).to_csv(
        VALIDATED /
        "phase10_02_runner_validation_checks.csv",
        index=False
    )

    sources = [
        Path(__file__),
        TRANSFER,
        COMPLETION,
        CALIBRATION_AUTH,
        CALIBRATION_SOURCE,

        SCRIPTS /
        "10A_guarded_model_inference.py",

        SCRIPTS /
        "10_guarded_empirical_inference.py",

        CONFIGS /
        "10_guarded_empirical_inference_contract.json",

        CONFIGS /
        "11_final_readiness_contract.json"
    ]

    contract = {
        "research_name": "DSHC",
        "phase": 10,
        "step": "02",

        "outer_test_runner_implemented": True,
        "calibration_replay_validated": True,
        "synthetic_selection_validated": True,

        "expected_outer_test_counts": EXPECTED_TEST_COUNTS,
        "expected_total_records": 1726,

        "primary_coverage": 0.8,
        "primary_comparison": ["S04", "S05"],

        "registered_coverage_grid":
            REGISTERED_COVERAGE_GRID,

        "additional_descriptive_coverage_grid":
            DESCRIPTIVE_COVERAGE_GRID,

        "risk_targets": RISK_TARGETS,

        "operational_covariates":
            OPERATIONAL_COVARIATES,

        "calibration_completion_sha256":
            EXPECTED_CALIBRATION_HASH,

        "prediction_before_outcome_locking": True,
        "secondary_probability_transfer_only": True,
        "empirical_threshold_transfer_without_refitting": True,
        "primary_estimates_preserved": True,

        "outcome_evaluator_implemented": False,
        "complete_scientific_evaluation_ready": False,
        "outer_test_access_authorized": False,
        "formal_hypothesis_testing_authorized": False,
        "outer_test_outcomes_loaded": False,

        "source_artifacts": {
            relative(path): sha256(path)
            for path in sources
        }
    }

    CONTRACT.write_text(
        json.dumps(contract, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 72)
    print("02 | FINAL OUTER TEST RUNNER SUMMARY")
    print("=" * 72)

    print("Calibration artifacts verified : 9")
    print("Calibration replay records     : 879")
    print("Replay policy jobs             :", len(jobs))
    print("Registered fixed coverage      : 5")
    print("Descriptive coverage levels    : 5")
    print("Locked threshold transfer jobs : 18")
    print("Expected test records          : 1726")
    print("Validation checks              :", len(CHECKS))
    print("Failed validation checks       : 0")

    print("\nPRIMARY COVERAGE REPLAY")

    print(
        primary_replay[
            [
                "outer_fold",
                "policy",
                "target",
                "selection_valid",
                "actual_coverage"
            ]
        ].to_string(index=False)
    )

    print("\nRESEARCH STATUS")
    print("Outer test prediction runner   : IMPLEMENTED")
    print("Calibration transfer           : VALIDATED")
    print("Fixed-coverage selection       : VALIDATED")
    print("Prediction locking             : IMPLEMENTED")
    print("Operational covariates         : SYNTHETIC VALIDATED")
    print("Outcome evaluation runner      : PENDING")
    print("Primary specifications         : PRESERVED")
    print("Additional model training      : NO")
    print("Outer test data accessed       : NO")
    print("Outer test access              : BLOCKED")
    print("Primary hypotheses H1/H2/H3    : UNTESTED")

    print("\n" + "=" * 72)
    print("02 | OUTER TEST RUNNER VALIDATION COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
