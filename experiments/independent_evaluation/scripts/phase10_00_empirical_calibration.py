from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import sys
import time


ROOT = Path.cwd()

WORK = ROOT / "experiments/independent_evaluation"
SCRIPTS = WORK / "scripts"
CONFIGS = WORK / "configs"
VALIDATED = WORK / "outputs/validated"

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

RELEASE = FREEZE / "DSHC_v1_release_manifest.json"

READINESS = CONFIGS / "11_final_readiness_contract.json"

READINESS_MANIFEST = (
    VALIDATED / "11_final_readiness_manifest.json"
)

AUTHORIZATION = (
    CONFIGS / "11_calibration_execution_authorization.json"
)

TEST_AUTHORIZATION = (
    CONFIGS / "11_test_execution_authorization.json"
)

GUARD = CONFIGS / "10_guarded_empirical_inference_contract.json"

PRIMARY_RUNNER = (
    SCRIPTS / "10A_guarded_model_inference.py"
)

CALIBRATION_RUNNER = (
    SCRIPTS / "10B_secondary_calibration_integration.py"
)

CALIBRATION_DIR = VALIDATED / "calibration"

PREDICTIONS = WORK / "outputs/predictions/locked"

COMPLETION = (
    VALIDATED / "phase10_calibration_completion_manifest.json"
)

EXPECTED_COUNTS = {
    1: 304,
    2: 285,
    3: 290
}

EXPECTED_RELEASE_HASH = (
    "a109f60d8e1aec0cf51440acf0724379a"
    "b0724a81796bf8dbb37790d8d81511b"
)

EXPECTED_INVENTORY_HASH = (
    "997450fc6371ff41f943bcbb92c83179e"
    "4f4b807f105fc480d20169e9e5e38e9"
)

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

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def resolve_path(path):

    path = Path(path)

    if path.is_absolute():
        return path.resolve()

    return (ROOT / path).resolve()


def verify_frozen():

    check(
        "Frozen release manifest checksum",
        sha256(RELEASE) == EXPECTED_RELEASE_HASH
    )

    release = read_json(RELEASE)

    check(
        "Correct frozen release",
        release["release_id"] == "DSHC_v1"
        and release["dataset_frozen"] is True
    )

    artifacts = release["artifacts"]

    inventory_digest = hashlib.sha256(
        json.dumps(
            artifacts,
            sort_keys=True,
            ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()

    check(
        "Frozen inventory checksum",
        inventory_digest == EXPECTED_INVENTORY_HASH
    )

    check(
        "Frozen artifact count",
        len(artifacts) == 422
    )

    for item in artifacts:

        path = FREEZE / item["path"]

        check(
            f"Frozen artifact exists: {item['path']}",
            path.is_file()
        )

        check(
            f"Frozen artifact verified: {item['path']}",
            sha256(path) == item["sha256"]
        )

    return len(artifacts)


def verify_manifest(path):

    manifest = read_json(path)

    artifacts = manifest["exported_artifacts"]

    check(
        f"Nonempty manifest: {path.name}",
        len(artifacts) > 0
    )

    verified = {}

    for artifact in artifacts:

        source = resolve_path(artifact["path"])

        check(
            f"Registered artifact exists: {source.name}",
            source.is_file()
        )

        check(
            f"Registered checksum: {source.name}",
            sha256(source) == artifact["sha256"]
        )

        if source in verified:

            check(
                f"Consistent duplicate registration: {source.name}",
                verified[source] == artifact["sha256"]
            )

        verified[source] = artifact["sha256"]

    return verified


def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module


def verify_authorization():

    check(
        "Calibration approval exists",
        AUTHORIZATION.is_file()
    )

    check(
        "Outer test authorization absent",
        not TEST_AUTHORIZATION.exists()
    )

    check(
        "Calibration not previously completed",
        not COMPLETION.exists()
    )

    registered = verify_manifest(READINESS_MANIFEST)

    check(
        "Readiness contract registered",
        READINESS.resolve() in registered
    )

    check(
        "Explicit authorization registered",
        AUTHORIZATION.resolve() in registered
    )

    approved_hash = registered[
        AUTHORIZATION.resolve()
    ]

    readiness = read_json(READINESS)
    authorization = read_json(AUTHORIZATION)

    required_readiness = {
        "calibration_execution_ready": True,
        "calibration_execution_approved": True,
        "outer_test_access_authorized": False,
        "formal_hypothesis_testing_authorized": False
    }

    for key, expected in required_readiness.items():

        check(
            f"Readiness condition: {key}",
            readiness.get(key) is expected
        )

    required_authorization = {
        "research_name": "DSHC",
        "mode": "EMPIRICAL",
        "access_kind": "CALIBRATION_ONLY",
        "researcher_explicit_approval": True,
        "independent_prediction_authorized": True,
        "reserved_calibration_access_authorized": True,
        "additional_model_training_authorized": False,
        "probability_recalibration_authorized": True,
        "empirical_threshold_calibration_authorized": True,
        "outer_test_access_authorized": False,
        "formal_hypothesis_testing_authorized": False
    }

    for key, expected in required_authorization.items():

        check(
            f"Authorization condition: {key}",
            authorization.get(key) == expected
        )

    check(
        "Only calibration role authorized",
        authorization["permitted_roles"] == [
            "calibration"
        ]
    )

    check(
        "Authorized outer folds",
        sorted(
            authorization["permitted_outer_folds"]
        ) == [1, 2, 3]
    )

    for operation in [
        "operational_inputs",
        "evaluation_targets"
    ]:

        check(
            f"Operation authorized: {operation}",
            authorization["operations"].get(
                operation
            ) is True
        )

    check(
        "Readiness checksum bound to authorization",
        authorization["readiness_contract_sha256"]
        == sha256(READINESS)
    )

    check(
        "Guard checksum bound to authorization",
        authorization["guard_contract_sha256"]
        == sha256(GUARD)
    )

    check(
        "Primary runner checksum bound",
        authorization["primary_runner_sha256"]
        == sha256(PRIMARY_RUNNER)
    )

    check(
        "Calibration runner checksum bound",
        authorization["calibration_runner_sha256"]
        == sha256(CALIBRATION_RUNNER)
    )

    check(
        "Frozen release bound to authorization",
        authorization["frozen_release_sha256"]
        == EXPECTED_RELEASE_HASH
    )

    sources = readiness["source_artifacts"]

    for path, expected_hash in sources.items():

        source = resolve_path(path)

        check(
            f"Inherited checksum: {source.name}",
            source.is_file()
            and sha256(source) == expected_hash
        )

    return approved_hash


def verify_no_previous_execution():

    for fold in EXPECTED_COUNTS:

        paths = [
            PREDICTIONS /
            f"calibration_outer_{fold:02d}_predictions.csv",

            PREDICTIONS /
            f"calibration_outer_{fold:02d}_receipt.json",

            CALIBRATION_DIR /
            f"calibration_outer_{fold:02d}_parameters.json"
        ]

        for path in paths:

            check(
                f"No previous execution: {path.name}",
                not path.exists()
            )

    for path in PREDICTIONS.glob("test_*"):

        raise RuntimeError(
            f"Unexpected outer test artifact: {path}"
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--execute",
        action="store_true"
    )

    args = parser.parse_args()

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 10 | INDEPENDENT EMPIRICAL EVALUATION")
    print("00 | RESERVED CALIBRATION EXECUTION")
    print("=" * 72)

    start = time.perf_counter()

    frozen_count = verify_frozen()

    approved_hash = verify_authorization()

    verify_no_previous_execution()

    print("\nPREFLIGHT PASSED")
    print("Frozen artifacts verified:", frozen_count)
    print("Calibration authorization: VERIFIED")
    print("Outer test authorization : ABSENT")
    print("Expected calibration slots: 879")

    if not args.execute:

        print("\nEmpirical execution not requested.")
        print("Use --execute to begin calibration.")

        return

    sys.path.insert(0, str(SCRIPTS))

    calibration = load_module(
        "dshc_phase10_calibration_runner",
        CALIBRATION_RUNNER
    )

    primary_module, loader_module = (
        calibration.recover_modules()
    )

    loader = loader_module.build_empirical_loader(
        "calibration",
        approved_hash
    )

    runner = calibration.SecondaryInferenceRunner(
        primary_module
    )

    threshold_selector, hierarchical_loss = (
        calibration.recover_calibration_utilities(
            primary_module
        )
    )

    CALIBRATION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nEMPIRICAL CALIBRATION STARTED\n")

    calibration.execute_calibration(
        loader,
        runner,
        threshold_selector,
        hierarchical_loss,
        artifact_directory=CALIBRATION_DIR,
        completion_path=COMPLETION
    )

    check(
        "Completion manifest created",
        COMPLETION.is_file()
    )

    completion = read_json(COMPLETION)

    check(
        "Calibration completion locked",
        completion["status"] == "CALIBRATION_LOCKED"
    )

    check(
        "All calibration folds completed",
        sorted(
            completion["completed_outer_folds"]
        ) == [1, 2, 3]
    )

    check(
        "Outer test outcomes remain protected",
        completion["outer_test_outcomes_loaded"] is False
    )

    check(
        "Primary probabilities unchanged",
        completion["primary_probabilities_modified"] is False
    )

    check(
        "Primary action risks unchanged",
        completion["primary_action_risks_modified"] is False
    )

    locked_artifacts = verify_manifest(COMPLETION)

    total_records = 0
    recalibration_jobs = 0
    available_recalibrators = 0
    threshold_jobs = 0
    feasible_thresholds = 0

    print("\nEMPIRICAL CALIBRATION RESULTS")

    for fold, expected in EXPECTED_COUNTS.items():

        path = (
            CALIBRATION_DIR /
            f"calibration_outer_{fold:02d}_parameters.json"
        )

        check(
            f"Fold {fold}: parameters registered",
            path.resolve() in locked_artifacts
        )

        result = read_json(path)

        check(
            f"Fold {fold}: exact calibration population",
            result["records"] == expected
        )

        total_records += result["records"]

        recalibrators = result["recalibrators"]

        check(
            f"Fold {fold}: matched recalibration jobs",
            set(recalibrators) == {"E03", "E04"}
        )

        for estimator, parameters in recalibrators.items():

            recalibration_jobs += 1

            if parameters["status"] == "FITTED":
                available_recalibrators += 1

            print(
                f"Fold {fold} | {estimator} | "
                f"{parameters['status']} | "
                f"Slope={parameters.get('slope')}"
            )

        thresholds = result["thresholds"]

        check(
            f"Fold {fold}: six threshold jobs",
            len(thresholds) == 6
        )

        for threshold in thresholds:

            threshold_jobs += 1

            if threshold["feasible"]:
                feasible_thresholds += 1

            print(
                f"Fold {fold} | "
                f"{threshold['policy']} | "
                f"Target={threshold['target_risk']} | "
                f"Feasible={threshold['feasible']} | "
                f"Coverage={threshold.get('coverage')}"
            )

    check(
        "Exact total calibration population",
        total_records == 879
    )

    check(
        "All six recalibration jobs evaluated",
        recalibration_jobs == 6
    )

    check(
        "All eighteen threshold jobs evaluated",
        threshold_jobs == 18
    )

    check(
        "Outer test authorization still absent",
        not TEST_AUTHORIZATION.exists()
    )

    verify_frozen()

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 72)
    print("00 | FINAL EMPIRICAL CALIBRATION SUMMARY")
    print("=" * 72)

    print(f"Frozen artifacts verified     : {frozen_count}")
    print(f"Calibration folds completed   : 3/3")
    print(f"Calibration records           : {total_records}")
    print(f"Recalibration jobs            : {recalibration_jobs}")
    print(f"Available recalibrators       : {available_recalibrators}")
    print(f"Threshold calibration jobs    : {threshold_jobs}")
    print(f"Feasible thresholds           : {feasible_thresholds}")
    print(f"Locked artifacts verified     : {len(locked_artifacts)}")
    print(f"Execution seconds             : {elapsed:.2f}")
    print(f"Validation checks             : {len(CHECKS)}")

    failed = sum(
        not item["passed"]
        for item in CHECKS
    )

    print(f"Failed validation checks      : {failed}")

    print("\nCALIBRATION COMPLETION CHECKSUM")
    print(sha256(COMPLETION))

    print("\nRESEARCH STATUS")
    print("Reserved calibration execution : COMPLETED")
    print("Calibration parameters         : LOCKED")
    print("Primary model retraining       : NO")
    print("Primary H2 probabilities       : PRESERVED")
    print("Primary action-risk scores     : PRESERVED")
    print("Formal risk guarantee          : NOT ESTABLISHED")
    print("Outer test runner              : PENDING")
    print("Outer test access              : BLOCKED")
    print("Primary hypotheses H1/H2/H3    : UNTESTED")
    print("Formal hypothesis testing      : BLOCKED")
    print("Frozen artifacts modified      : NO")

    print("\n" + "=" * 72)
    print("00 | EMPIRICAL CALIBRATION COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
