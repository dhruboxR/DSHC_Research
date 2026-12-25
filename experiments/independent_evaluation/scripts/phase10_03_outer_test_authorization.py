from pathlib import Path
import argparse
import hashlib
import json

import pandas as pd


WORK = Path("experiments/independent_evaluation")
CONFIGS = WORK / "configs"
SCRIPTS = WORK / "scripts"
VALIDATED = WORK / "outputs/validated"
TABLES = WORK / "outputs/tables"

FREEZE = Path("dataset/preparation/outputs/frozen/DSHC_v1")
RELEASE = FREEZE / "DSHC_v1_release_manifest.json"

EXPECTED_INVENTORY_HASH = (
    "997450fc6371ff41f943bcbb92c83179"
    "e4f4b807f105fc480d20169e9e5e38e9"
)

EXPECTED_CALIBRATION_HASH = (
    "8669410f218aba125d5475984eba9420bd"
    "8c96673f667739cc0c522c44860d35"
)

CALIBRATION = (
    VALIDATED / "phase10_calibration_completion_manifest.json"
)

AUTHORIZATION = CONFIGS / "11_test_execution_authorization.json"

READINESS = (
    CONFIGS / "phase10_03_outer_test_readiness_contract.json"
)

APPROVAL = (
    CONFIGS / "phase10_02E_exploratory_scope_approval.json"
)

CHECKS = []

RUNNERS = {
    "outer_test_runner": (
        "phase10_02_outer_test_runner.py",
        "phase10_02_outer_test_runner_contract.json"
    ),
    "outcome_runner": (
        "phase10_02A_outcome_evaluator.py",
        "phase10_02A_outcome_evaluation_contract.json"
    ),
    "statistical_runner": (
        "phase10_02B_statistical_inference.py",
        "phase10_02B_statistical_inference_contract.json"
    ),
    "secondary_runner": (
        "phase10_02C_secondary_evaluation.py",
        "phase10_02C_secondary_evaluation_contract.json"
    ),
    "sensitivity_runner": (
        "phase10_02D_sensitivity_evaluation.py",
        "phase10_02D_sensitivity_evaluation_contract.json"
    ),
    "association_sensitivity_runner": (
        "phase10_02E_association_sensitivity.py",
        "phase10_02E_association_sensitivity_contract.json"
    )
}

VALIDATION_FILES = {
    "phase10_01_calibration_validation_checks.csv": 185,
    "phase10_02_runner_validation_checks.csv": 579,
    "phase10_02A_outcome_validation_checks.csv": 99,
    "phase10_02B_synthetic_validation_checks.csv": 35,
    "phase10_02C_synthetic_validation_checks.csv": 179,
    "phase10_02D_synthetic_validation_checks.csv": 26,
    "phase10_02E_synthetic_validation_checks.csv": 65
}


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

    return json.loads(Path(path).read_text())


def save_json(path, data):

    path.parent.mkdir(parents=True, exist_ok=True)

    content = json.dumps(
        data, indent=2, sort_keys=True
    ) + "\n"

    if path.exists():

        check(
            f"Existing artifact unchanged: {path}",
            path.read_text() == content
        )
        return

    with path.open("x") as handle:
        handle.write(content)


def verify_artifacts(records, root=Path(".")):

    for record in records:

        path = root / record["path"]

        check(
            f"Artifact checksum: {path}",
            path.is_file()
            and sha256(path) == record["sha256"]
        )


def verify_source_map(mapping):

    for name, digest in mapping.items():

        path = Path(name)

        check(
            f"Source checksum: {path}",
            path.is_file()
            and sha256(path) == digest
        )


def verify_validation_file(path, expected_rows):

    check(
        f"Validation artifact available: {path.name}",
        path.is_file()
    )

    frame = pd.read_csv(path)

    check(
        f"Validation count: {path.name}",
        len(frame) == expected_rows
    )

    candidates = [
        "passed",
        "status",
        "result",
        "pass",
        "validation_passed"
    ]

    column = next(
        (name for name in candidates if name in frame),
        None
    )

    check(
        f"Validation status schema: {path.name}",
        column is not None
    )

    values = (
        frame[column]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    check(
        f"All validations passed: {path.name}",
        values.isin(
            ["TRUE", "PASS", "PASSED", "1", "1.0"]
        ).all()
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--approve-test",
        action="store_true"
    )

    args = parser.parse_args()

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 10 | INDEPENDENT EMPIRICAL EVALUATION")
    print("03 | FINAL OUTER TEST READINESS AND AUTHORIZATION")
    print("=" * 72)

    # Frozen release integrity.

    release = read_json(RELEASE)

    check(
        "Frozen release identity",
        release["release_id"] == "DSHC_v1"
        and release["dataset_frozen"] is True
    )

    inventory_hash = hashlib.sha256(
        json.dumps(
            release["artifacts"],
            sort_keys=True,
            ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()

    check(
        "Canonical frozen inventory checksum",
        inventory_hash == EXPECTED_INVENTORY_HASH
    )

    check(
        "Frozen artifact count",
        len(release["artifacts"]) == 422
    )

    verify_artifacts(release["artifacts"], FREEZE)

    print("Frozen release integrity: PASS")

    # Phase 9 inherited readiness.

    phase9_manifest = (
        VALIDATED / "11_final_readiness_manifest.json"
    )

    phase9 = read_json(phase9_manifest)

    verify_artifacts(phase9["exported_artifacts"])

    guard = CONFIGS / "10_guarded_empirical_inference_contract.json"

    phase9_readiness = (
        CONFIGS / "11_final_readiness_contract.json"
    )

    calibration_auth_path = (
        CONFIGS / "11_calibration_execution_authorization.json"
    )

    calibration_auth = read_json(calibration_auth_path)

    check(
        "Original calibration authorization scope",
        calibration_auth["access_kind"] == "CALIBRATION_ONLY"
        and calibration_auth["permitted_roles"] == ["calibration"]
        and calibration_auth["outer_test_access_authorized"] is False
    )

    check(
        "Frozen release matches calibration authorization",
        sha256(RELEASE)
        == calibration_auth["frozen_release_sha256"]
    )

    check(
        "Guard contract matches original authorization",
        sha256(guard)
        == calibration_auth["guard_contract_sha256"]
    )

    # Locked empirical calibration.

    check(
        "Calibration completion checksum",
        sha256(CALIBRATION) == EXPECTED_CALIBRATION_HASH
    )

    calibration = read_json(CALIBRATION)

    check(
        "Calibration completion status",
        calibration["status"] == "CALIBRATION_LOCKED"
        and calibration["completed_outer_folds"] == [1, 2, 3]
        and calibration["outer_test_outcomes_loaded"] is False
    )

    check(
        "Locked calibration artifact count",
        len(calibration["exported_artifacts"]) == 9
    )

    verify_artifacts(calibration["exported_artifacts"])

    print("Locked calibration artifacts: PASS")

    # Evaluation runner integrity.

    sources = {
        str(RELEASE): sha256(RELEASE),
        str(CALIBRATION): sha256(CALIBRATION),
        str(guard): sha256(guard),
        str(phase9_manifest): sha256(phase9_manifest),
        str(phase9_readiness): sha256(phase9_readiness),
        str(calibration_auth_path): sha256(calibration_auth_path)
    }

    runner_hashes = {}

    for name, (script_name, contract_name) in RUNNERS.items():

        script_path = SCRIPTS / script_name
        contract_path = CONFIGS / contract_name

        check(
            f"Registered runner available: {name}",
            script_path.is_file()
            and contract_path.is_file()
        )

        contract = read_json(contract_path)

        verify_source_map(contract["source_artifacts"])

        sources[str(script_path)] = sha256(script_path)
        sources[str(contract_path)] = sha256(contract_path)

        runner_hashes[f"{name}_sha256"] = sha256(script_path)

        runner_hashes[
            f"{name}_contract_sha256"
        ] = sha256(contract_path)

        print(f"{name}: VERIFIED")

    transfer = (
        CONFIGS / "phase10_01_calibration_transfer_contract.json"
    )

    transfer_contract = read_json(transfer)

    verify_source_map(transfer_contract["source_artifacts"])

    sources[str(transfer)] = sha256(transfer)

    for filename, count in VALIDATION_FILES.items():

        path = (
            TABLES / filename
            if filename.startswith("phase10_02E_")
            else VALIDATED / filename
        )

        verify_validation_file(path, count)

        sources[str(path)] = sha256(path)

    # Approved exploratory scope.

    approval = read_json(APPROVAL)

    check(
        "Exploratory scope explicitly approved",
        approval["approved"] is True
        and approval["A04_exploratory_evaluation_approved"] is True
        and approval["primary_model_changed"] is False
    )

    check(
        "Approved deferred extensions",
        set(approval["deferred_extensions_accepted"])
        == {"SA05", "SA09", "SA11", "SA12"}
        and approval["deferred_extensions_completed"] is False
    )

    check(
        "Approved exploratory contract checksum",
        approval["contract_sha256"]
        == sha256(CONFIGS / RUNNERS[
            "association_sensitivity_runner"
        ][1])
    )

    sources[str(APPROVAL)] = sha256(APPROVAL)

    # Confirm that outer-test execution has not begun.

    check(
        "No existing outer test authorization",
        not AUTHORIZATION.exists()
    )

    for filename in [
        "phase10_outer_test_prediction_manifest.json",
        "phase10_outer_test_outcome_manifest.json"
    ]:

        check(
            f"No prior empirical execution: {filename}",
            not (VALIDATED / filename).exists()
        )

    prior_test_files = [
        path for path in WORK.rglob("test_outer_*")
        if path.is_file()
        and "synthetic" not in str(path).lower()
    ]

    check(
        "No prior outer test result files",
        not prior_test_files
    )

    # Final readiness registration.

    script = SCRIPTS / Path(__file__).name
    sources[str(script)] = sha256(script)

    readiness = {
        "research_name": "DSHC",
        "status": "READY_FOR_OUTER_TEST",
        "primary_classifier": "B02",
        "primary_defect_predictor": "D02",
        "primary_association_model": "A02",
        "primary_error_comparison": ["E03", "E04"],
        "primary_selective_comparison": ["S04", "S05"],
        "primary_coverage": 0.8,
        "primary_hypotheses": ["H1", "H2", "H3"],
        "expected_test_records": 1726,
        "expected_fold_records": {
            "1": 562,
            "2": 507,
            "3": 657
        },
        "bootstrap_replicates": 10000,
        "bootstrap_seed": 2026,
        "ordinary_confidence": 0.95,
        "adjusted_confidence": 1 - 0.05 / 3,
        "minimum_valid_bootstrap_fraction": 0.95,
        "calibration_completion_sha256": sha256(CALIBRATION),
        "frozen_release_sha256": sha256(RELEASE),
        "deferred_extensions": ["SA05", "SA09", "SA11", "SA12"],
        "prediction_before_outcomes_required": True,
        "primary_model_retraining_allowed": False,
        "prior_outer_test_execution": False,
        "source_artifacts": sources
    }

    if args.approve_test:

        check(
            "Readiness review already registered",
            READINESS.is_file()
        )

    save_json(READINESS, readiness)

    if args.approve_test:

        authorization = {
            "research_name": "DSHC",
            "mode": "EMPIRICAL",
            "access_kind": "OUTER_TEST_ONLY",
            "researcher_explicit_approval": True,
            "independent_prediction_authorized": True,
            "outer_test_access_authorized": True,
            "reserved_calibration_access_authorized": False,
            "formal_hypothesis_testing_authorized": True,
            "additional_model_training_authorized": False,
            "primary_model_retraining_authorized": False,
            "probability_recalibration_authorized": False,
            "empirical_threshold_calibration_authorized": False,
            "primary_action_risk_recalibration_authorized": False,
            "permitted_roles": ["test"],
            "permitted_outer_folds": [1, 2, 3],
            "operations": {
                "operational_inputs": True,
                "evaluation_targets": True
            },
            "prediction_lock_required": True,
            "guard_contract_sha256": sha256(guard),
            "frozen_release_sha256": sha256(RELEASE),
            "calibration_completion_sha256": sha256(CALIBRATION),
            "readiness_contract_sha256": sha256(phase9_readiness),
            "outer_test_readiness_contract_sha256": sha256(READINESS),
            "primary_runner_sha256": sha256(
                SCRIPTS / "10A_guarded_model_inference.py"
            ),
            "calibration_runner_sha256": sha256(
                SCRIPTS / "10B_secondary_calibration_integration.py"
            ),
            "exploratory_scope_approval_sha256": sha256(APPROVAL),
            **runner_hashes
        }

        save_json(AUTHORIZATION, authorization)

    TABLES.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(CHECKS).to_csv(
        TABLES / "phase10_03_outer_test_validation_checks.csv",
        index=False
    )

    print("\n" + "=" * 72)
    print("03 | FINAL OUTER TEST READINESS SUMMARY")
    print("=" * 72)

    print("Frozen artifacts verified    : 422")
    print("Locked calibration artifacts : 9")
    print("Evaluation runners verified  : 6")
    print("Inherited validation reports : 7")
    print("Expected outer test records  : 1726")
    print("Outer test folds             : 3")
    print("Registered bootstrap samples : 10000")
    print("Deferred sensitivity studies : 4")
    print(f"Validation checks            : {len(CHECKS)}")
    print("Failed validation checks     : 0")

    print("\nREADINESS CONTRACT CHECKSUM")
    print(sha256(READINESS))

    if args.approve_test:

        print("\nOUTER TEST AUTHORIZATION CHECKSUM")
        print(sha256(AUTHORIZATION))

    print("\nRESEARCH STATUS")
    print("Frozen release integrity       : PASS")
    print("Calibration parameters         : LOCKED")
    print("Evaluation architecture        : VALIDATED")
    print("Primary specifications         : PRESERVED")
    print("Outer test readiness           : READY")

    print(
        "Outer test authorization       : "
        + (
            "APPROVED" if args.approve_test
            else "PENDING APPROVAL"
        )
    )

    print("Prediction execution           : NOT PERFORMED")
    print("Outer test outcomes loaded     : NO")
    print("Additional predictive training : NO")
    print("Primary hypotheses H1/H2/H3     : UNTESTED")
    print("Frozen artifacts modified      : NO")

    print("\n" + "=" * 72)
    print("03 | FINAL OUTER TEST READINESS COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
