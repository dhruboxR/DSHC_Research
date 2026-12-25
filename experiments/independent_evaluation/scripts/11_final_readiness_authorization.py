from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json

import pandas as pd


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

RELEASE_HASH = (
    "a109f60d8e1aec0cf51440acf0724379"
    "ab0724a81796bf8dbb37790d8d81511b"
)

CHECKS = []
GATES = []
SOURCES = {}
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


def gate(name, condition):

    check(name, condition)

    GATES.append({
        "readiness_gate": name,
        "status": "PASS"
    })


def register(path):

    path = Path(path)

    check(
        f"Source exists: {path.name}",
        path.is_file()
    )

    SOURCES[
        str(path.relative_to(ROOT))
    ] = sha256(path)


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

    frame.to_csv(
        path,
        index=False
    )

    SAVED.append(path)


def verify_manifest(path):

    manifest = read_json(path)

    register(path)

    if "failed_checks" in manifest:

        check(
            f"No inherited validation failures: {path.name}",
            manifest["failed_checks"] == 0
        )

    artifacts = manifest["exported_artifacts"]

    for item in artifacts:

        artifact = ROOT / item["path"]

        check(
            f"Inherited artifact: {item['path']}",

            artifact.is_file()
            and sha256(artifact) == item["sha256"]
        )

        register(artifact)

    return len(artifacts)


# ----------------------------------------------------------
# 2. Main readiness assessment
# ----------------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--approve-calibration",
        action="store_true",
        help="Authorize reserved calibration only."
    )

    args = parser.parse_args()

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
    print("11 | FINAL READINESS AND STAGED AUTHORIZATION")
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

    calibration_auth_path = (
        CONFIG /
        "11_calibration_execution_authorization.json"
    )

    test_auth_path = (
        CONFIG /
        "11_test_execution_authorization.json"
    )

    completion_path = (
        VALIDATED /
        "phase10_calibration_completion_manifest.json"
    )

    check(
        "Existing calibration authorization absent",
        not calibration_auth_path.exists()
    )

    check(
        "Outer test authorization absent",
        not test_auth_path.exists()
    )

    check(
        "Empirical calibration completion absent",
        not completion_path.exists()
    )

    # ------------------------------------------------------
    # 3. Verify the frozen release
    # ------------------------------------------------------

    release_path = (
        FREEZE /
        "DSHC_v1_release_manifest.json"
    )

    check(
        "Frozen release manifest checksum",
        sha256(release_path) == RELEASE_HASH
    )

    inventory = read_json(
        release_path
    )["artifacts"]

    check(
        "Frozen inventory count",
        len(inventory) == 422
    )

    for item in inventory:

        path = FREEZE / item["path"]

        check(
            f"Frozen artifact: {item['path']}",

            path.is_file()

            and sha256(path) == item["sha256"]
        )

    register(release_path)

    gate(
        "G01_Frozen_release_integrity",
        True
    )

    # ------------------------------------------------------
    # 4. Recover all primary contracts
    # ------------------------------------------------------

    contract_names = {
        "authorization":
            "00_phase9_authorization.json",

        "partition":
            "01A_final_partition_contract.json",

        "scientific":
            "01B_practical_effect_calibration_contract.json",

        "base":
            "02A_reconciled_final_base_model_contract.json",

        "partition_bound":
            "02C_partition_bound_inference_contract.json",

        "error":
            "03_error_estimator_inference_contract.json",

        "action":
            "04_action_risk_inference_contract.json",

        "secondary":
            "05A_secondary_selective_policy_contract.json",

        "calibration":
            "05C_final_calibration_protocol.json",

        "association":
            "07_independent_association_contract.json",

        "weighting":
            "08B_weighted_association_sensitivity_contract.json",

        "pipeline":
            "09_end_to_end_synthetic_validation_contract.json",

        "loader":
            "10_guarded_empirical_inference_contract.json",

        "runner":
            "10A_guarded_model_inference_contract.json",

        "calibration_runner":
            "10B_secondary_calibration_contract.json"
    }

    contracts = {}

    for identity, filename in contract_names.items():

        path = CONFIG / filename

        register(path)

        contracts[identity] = read_json(path)

        for source, expected in contracts[
            identity
        ].get("source_artifacts", {}).items():

            source_path = ROOT / source

            check(
                f"Contract provenance: {source}",

                source_path.is_file()

                and sha256(source_path) == expected
            )

            register(source_path)

    # ------------------------------------------------------
    # 5. Original authorization remains unchanged
    # ------------------------------------------------------

    original = contracts["authorization"]

    for key in [
        "additional_model_training_authorized",

        "independent_prediction_authorized",

        "reserved_calibration_access_authorized",

        "outer_test_access_authorized",

        "formal_hypothesis_testing_authorized"
    ]:

        check(
            f"Original authorization unchanged: {key}",

            original[key] is False
        )

    gate(
        "G02_Original_partition_protection",
        True
    )

    # ------------------------------------------------------
    # 6. Verify inherited integration manifests
    # ------------------------------------------------------

    manifest_names = [
        "08A_equal_component_decision_manifest.json",

        "08B_weighted_association_manifest.json",

        "09_end_to_end_synthetic_validation_manifest.json",

        "10_guarded_empirical_inference_manifest.json",

        "10A_guarded_model_inference_manifest.json",

        "10B_secondary_calibration_manifest.json"
    ]

    inherited_artifact_count = 0

    for filename in manifest_names:

        inherited_artifact_count += verify_manifest(
            VALIDATED / filename
        )

    gate(
        "G03_Inherited_integration_integrity",
        True
    )

    # ------------------------------------------------------
    # 7. Registered primary population
    # ------------------------------------------------------

    partition = contracts["partition"]

    gate(
        "G04_Partition_identity_and_isolation",

        partition["partition_mapping_reconciled"]

        and partition["project_isolation_validated"]

        and partition["component_isolation_validated"]

        and partition["primary_population"] == 1726

        and partition["primary_development_slots"] == 2573

        and partition["primary_calibration_slots"] == 879

        and partition["primary_outer_test_slots"] == 1726
    )

    # ------------------------------------------------------
    # 8. Scientific protocol approval
    # ------------------------------------------------------

    scientific = contracts["scientific"]

    criteria = scientific[
        "scientific_criteria"
    ]

    gate(
        "G05_Scientific_criteria_approved",

        scientific["researcher_explicit_approval"]

        and scientific["reconciliation_status"] == "APPROVED"

        and criteria["thresholds_approved"]

        and criteria["H1_minimum_adjusted_risk_difference"]
        == 0.03

        and criteria["H2_minimum_average_precision_gain"]
        == 0.03

        and criteria["H3_minimum_hierarchical_risk_reduction"]
        == 0.02

        and criteria["H3_maximum_specificity_loss"]
        == 0.05

        and criteria["H3_maximum_correct_child_recall_loss"]
        == 0.02

        and criteria["H3_primary_coverage"]
        == 0.8

        and criteria[
            "change_after_test_evaluation_allowed"
        ] is False
    )

    check(
        "Primary bootstrap configuration preserved",

        scientific["bootstrap_policy"]["replicates"]
        == 10000

        and scientific["bootstrap_policy"]["seed"]
        == 2026

        and scientific["bootstrap_policy"][
            "minimum_valid_replicate_fraction"
        ] == 0.95
    )

    # ------------------------------------------------------
    # 9. Preserve primary comparisons
    # ------------------------------------------------------

    gate(
        "G06_Primary_comparisons_preserved",

        original["primary_classifier"] == "B02"

        and original["primary_defect_predictor"] == "D02"

        and original["primary_error_comparison"]
        == ["E03", "E04"]

        and original["primary_selective_comparison"]
        == ["S04", "S05"]

        and original["classification_threshold"]
        == 0.5

        and original["primary_coverage"]
        == 0.8

        and contracts["association"]["primary_model"]
        == "A02"

        and contracts["weighting"]["primary_weighting"]
        == "REQUIREMENT"
    )

    # ------------------------------------------------------
    # 10. Verify all 27 model artifacts
    # ------------------------------------------------------

    model_profiles = []

    model_records = []

    for identity in [
        "base",
        "error",
        "action"
    ]:

        for record in contracts[
            identity
        ]["registered_models"]:

            model_records.append({
                "model": record.get(
                    "model_id",
                    record.get("estimator")
                ),

                **record
            })

    for record in contracts[
        "secondary"
    ]["E00_model_registry"]:

        model_records.append({
            "model": "E00",

            **record
        })

    check(
        "Registered model count",
        len(model_records) == 27
    )

    for record in model_records:

        path = ROOT / record["model_path"]

        check(
            f"Model artifact integrity: {record['model_path']}",

            path.is_file()

            and sha256(path) == record["model_sha256"]
        )

        register(path)

        model_profiles.append({
            "model": record["model"],

            "outer_fold": record["outer_fold"],

            "model_path": record["model_path"],

            "checksum_verified": True
        })

    model_frame = pd.DataFrame(
        model_profiles
    )

    check(
        "Nine models registered per outer fold",

        model_frame.groupby(
            "outer_fold"
        ).size().to_dict()
        == {
            1: 9,
            2: 9,
            3: 9
        }
    )

    check(
        "Unique model-fold registrations",

        not model_frame.duplicated(
            ["model", "outer_fold"]
        ).any()
    )

    gate(
        "G07_All_registered_models_verified",
        True
    )

    # ------------------------------------------------------
    # 11. Synthetic inference integration
    # ------------------------------------------------------

    pipeline = contracts["pipeline"]

    gate(
        "G08_End_to_end_inference_validated",

        pipeline["end_to_end_primary_pipeline"]
        == "SYNTHETIC_VALIDATED"

        and pipeline["registered_models_loaded"]
        == 24

        and pipeline["gold_operational_inputs"]
        is False

        and contracts[
            "runner"
        ]["synthetic_pipeline_reproduction"]

        and contracts[
            "runner"
        ]["complete_primary_prediction_schema_validated"]
    )

    # ------------------------------------------------------
    # 12. Approved calibration and sensitivity protocols
    # ------------------------------------------------------

    calibration = contracts["calibration"]

    gate(
        "G09_Calibration_protocol_approved",

        calibration["researcher_explicit_approval"]

        and calibration["approval_status"]
        == "APPROVED"

        and calibration["probability_recalibration"][
            "approved"
        ]

        and calibration["empirical_threshold_calibration"][
            "approved"
        ]

        and calibration[
            "primary_action_risk_recalibration"
        ] is False

        and calibration[
            "primary_error_probability_source"
        ] == "Original uncalibrated probabilities"
    )

    gate(
        "G10_Equal_component_sensitivity_approved",

        contracts["weighting"][
            "sensitivity_convention_approved"
        ] is True

        and contracts["weighting"][
            "primary_specifications_modified"
        ] is False
    )

    # ------------------------------------------------------
    # 13. Verify guarded execution source
    # ------------------------------------------------------

    guarded_sources = [
        (
            SCRIPTS /
            "10_guarded_empirical_inference.py",

            contracts["loader"][
                "loader_source_sha256"
            ]
        ),

        (
            SCRIPTS /
            "10A_guarded_model_inference.py",

            contracts["runner"][
                "runner_source_sha256"
            ]
        ),

        (
            SCRIPTS /
            "10B_secondary_calibration_integration.py",

            contracts["calibration_runner"][
                "calibration_runner_sha256"
            ]
        )
    ]

    for path, expected in guarded_sources:

        check(
            f"Execution source integrity: {path.name}",

            sha256(path) == expected
        )

        register(path)

    gate(
        "G11_Guarded_access_and_prediction_locking",

        contracts["loader"]["loader_implemented"]

        and contracts["loader"][
            "prediction_lock_required_for_gold_access"
        ]

        and contracts["loader"][
            "outer_test_requires_locked_calibration"
        ]

        and contracts["runner"][
            "persistent_prediction_lock_validated"
        ]

        and contracts["runner"][
            "prediction_overwrite_allowed"
        ] is False
    )

    gate(
        "G12_Calibration_runner_validated",

        contracts["calibration_runner"][
            "calibration_execution_implemented"
        ]

        and contracts["calibration_runner"][
            "calibration_completion_lock_validated"
        ]

        and contracts["calibration_runner"][
            "registered_models_validated"
        ] == 27

        and contracts["calibration_runner"][
            "primary_H2_probabilities_modified"
        ] is False

        and contracts["calibration_runner"][
            "primary_action_risks_modified"
        ] is False
    )

    # ------------------------------------------------------
    # 14. No empirical execution has occurred
    # ------------------------------------------------------

    gate(
        "G13_No_prior_empirical_execution",

        contracts["loader"][
            "empirical_content_reads"
        ] == 0

        and contracts["runner"][
            "empirical_content_reads"
        ] == 0

        and contracts["calibration_runner"][
            "empirical_content_reads"
        ] == 0

        and contracts["calibration_runner"][
            "empirical_calibration_performed"
        ] is False

        and contracts["calibration_runner"][
            "primary_hypotheses_tested"
        ] is False
    )

    # ------------------------------------------------------
    # 15. Outstanding independent evaluation requirements
    # ------------------------------------------------------

    requirements = [
        {
            "requirement":
                "Empirical calibration execution",

            "status":
                "PENDING_AUTHORIZATION"
        },

        {
            "requirement":
                "Independent outer-test execution runner",

            "status":
                "PENDING_IMPLEMENTATION"
        },

        {
            "requirement":
                "H1 empirical association and bootstrap",

            "status":
                "PENDING_EXECUTION"
        },

        {
            "requirement":
                "H2 independent error detection comparison",

            "status":
                "PENDING_EXECUTION"
        },

        {
            "requirement":
                "H3 matched selective risk and full success constraints",

            "status":
                "PENDING_EMPIRICAL_INTEGRATION"
        },

        {
            "requirement":
                "Independent sensitivity analyses SA01-SA12",

            "status":
                "PARTIALLY_IMPLEMENTED_REQUIRES_RECONCILIATION"
        },

        {
            "requirement":
                "Interrupted-run recovery protocol",

            "status":
                "PENDING"
        },

        {
            "requirement":
                "Separate outer test authorization",

            "status":
                "BLOCKED"
        }
    ]

    check(
        "Calibration readiness gates passed",

        len(GATES) == 13

        and all(
            item["status"] == "PASS"
            for item in GATES
        )
    )

    # ------------------------------------------------------
    # 16. Save readiness evidence
    # ------------------------------------------------------

    readiness_path = (
        CONFIG /
        "11_final_readiness_contract.json"
    )

    readiness = {
        "research_name": "DSHC",

        "phase": 9,

        "script": "11",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "readiness_gates_passed":
            len(GATES),

        "registered_models":
            len(model_records),

        "frozen_artifacts_verified":
            len(inventory),

        "primary_classifier": "B02",

        "primary_defect_predictor": "D02",

        "primary_association_model": "A02",

        "primary_error_comparison": [
            "E03", "E04"
        ],

        "primary_selective_comparison": [
            "S04", "S05"
        ],

        "classification_threshold": 0.5,

        "primary_coverage": 0.8,

        "calibration_slots": 879,

        "outer_test_slots": 1726,

        "calibration_execution_ready": True,

        "calibration_execution_approved":
            bool(args.approve_calibration),

        "outer_test_execution_ready": False,

        "outer_test_access_authorized": False,

        "formal_hypothesis_testing_authorized": False,

        "primary_hypotheses_tested": False,

        "complete_scientific_evaluation_ready": False,

        "empirical_calibration_performed": False,

        "additional_primary_model_training_authorized": False,

        "remaining_requirements": requirements,

        "source_artifacts": SOURCES,

        "frozen_release_manifest_sha256":
            RELEASE_HASH,

        "approval_scope":
            "CALIBRATION_ONLY"
            if args.approve_calibration
            else "READINESS_REVIEW_ONLY"
    }

    save_json(
        readiness_path,
        readiness
    )

    save_csv(
        TABLES /
        "11_calibration_readiness_gates.csv",

        pd.DataFrame(GATES)
    )

    save_csv(
        TABLES /
        "11_verified_model_registry.csv",

        model_frame
    )

    save_csv(
        TABLES /
        "11_remaining_evaluation_requirements.csv",

        pd.DataFrame(requirements)
    )

    # ------------------------------------------------------
    # 17. Explicit calibration-only authorization
    # ------------------------------------------------------

    if args.approve_calibration:

        authorization = {
            "research_name": "DSHC",

            "mode": "EMPIRICAL",

            "access_kind": "CALIBRATION_ONLY",

            "approved_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "researcher_explicit_approval": True,

            "approval_method":
                "EXPLICIT_CLI_APPROVAL",

            "independent_prediction_authorized": True,

            "reserved_calibration_access_authorized": True,

            "permitted_roles": [
                "calibration"
            ],

            "permitted_outer_folds": [
                1, 2, 3
            ],

            "operations": {
                "operational_inputs": True,

                "evaluation_targets": True
            },

            "additional_model_training_authorized": False,

            "probability_recalibration_authorized": True,

            "empirical_threshold_calibration_authorized": True,

            "primary_model_retraining_authorized": False,

            "primary_action_risk_recalibration_authorized": False,

            "outer_test_access_authorized": False,

            "formal_hypothesis_testing_authorized": False,

            "guard_contract_sha256": sha256(
                CONFIG /
                "10_guarded_empirical_inference_contract.json"
            ),

            "calibration_runner_sha256": sha256(
                SCRIPTS /
                "10B_secondary_calibration_integration.py"
            ),

            "primary_runner_sha256": sha256(
                SCRIPTS /
                "10A_guarded_model_inference.py"
            ),

            "readiness_contract_sha256":
                sha256(readiness_path),

            "frozen_release_sha256":
                RELEASE_HASH
        }

        with calibration_auth_path.open("x") as handle:

            json.dump(
                authorization,
                handle,
                indent=2
            )

        SAVED.append(
            calibration_auth_path
        )

    # ------------------------------------------------------
    # 18. Final integrity checks
    # ------------------------------------------------------

    for item in inventory:

        check(
            f"Final frozen artifact: {item['path']}",

            sha256(
                FREEZE / item["path"]
            ) == item["sha256"]
        )

    check(
        "Final frozen release checksum",

        sha256(release_path)
        == RELEASE_HASH
    )

    check(
        "No outer test authorization issued",

        not test_auth_path.exists()
    )

    check(
        "No empirical calibration execution",

        not completion_path.exists()
    )

    save_csv(
        VALIDATED /
        "11_final_readiness_validation_checks.csv",

        pd.DataFrame(CHECKS)
    )

    save_json(
        VALIDATED /
        "11_final_readiness_manifest.json",

        {
            "phase": 9,

            "script": "11",

            "validation_checks":
                len(CHECKS),

            "failed_checks": 0,

            "calibration_execution_approved":
                bool(args.approve_calibration),

            "outer_test_access_authorized": False,

            "empirical_evaluation_performed": False,

            "exported_artifacts": [
                {
                    "path": str(
                        path.relative_to(ROOT)
                    ),

                    "sha256": sha256(path)
                }

                for path in SAVED
            ]
        }
    )

    # ------------------------------------------------------
    # 19. Final summary
    # ------------------------------------------------------

    print("\n" + "=" * 72)
    print("11 | FINAL CALIBRATION READINESS SUMMARY")
    print("=" * 72)

    print(
        f"Frozen artifacts verified    : {len(inventory)}"
    )

    print(
        f"Inherited artifacts verified : {inherited_artifact_count}"
    )

    print(
        f"Registered model artifacts   : {len(model_records)}"
    )

    print(
        f"Readiness gates passed       : {len(GATES)}/13"
    )

    print("Primary calibration slots    : 879")

    print("Primary outer test slots     : 1726")

    print(
        f"Outstanding requirements     : {len(requirements)}"
    )

    print(
        f"Validation checks            : {len(CHECKS)}"
    )

    print("Failed validation checks     : 0")

    print("\nCALIBRATION READINESS GATES")

    print(
        pd.DataFrame(GATES).to_string(
            index=False
        )
    )

    approval_status = (
        "APPROVED"

        if args.approve_calibration

        else "PENDING APPROVAL"
    )

    print("\nRESEARCH STATUS")

    statuses = [
        ("Frozen release integrity", "PASS"),

        ("Primary specification", "PRESERVED"),

        ("Primary model artifacts", "VERIFIED"),

        ("Synthetic inference integration", "COMPLETED"),

        ("Calibration runner readiness", "READY"),

        ("Reserved calibration approval", approval_status),

        ("Empirical calibration execution", "NOT PERFORMED"),

        ("Outer test runner", "PENDING"),

        ("Outer test access", "BLOCKED"),

        ("Formal hypothesis testing", "BLOCKED"),

        ("Primary hypotheses H1/H2/H3", "UNTESTED"),

        ("Complete scientific evaluation", "PENDING"),

        ("Frozen artifacts modified", "NO")
    ]

    for name, status in statuses:

        print(f"{name:38s}: {status}")

    if args.approve_calibration:

        print("\nCALIBRATION AUTHORIZATION")

        print(
            "Authorization file:",
            calibration_auth_path.relative_to(ROOT)
        )

        print(
            "Authorization SHA256:",
            sha256(calibration_auth_path)
        )

        print("Authorized roles: calibration")
        print("Authorized folds: 1, 2, 3")
        print("Outer test authorization: NO")

    print("\n" + "=" * 72)
    print("11 | CALIBRATION READINESS REVIEW COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
