from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

WORK = ROOT / "experiments/robustness"

OUT = WORK / "outputs"
V = OUT / "validated"
T = OUT / "tables"
M = OUT / "metrics"
R = OUT / "reports"
C = WORK / "configs"

ERROR = ROOT / "experiments/error_prediction"

FREEZE = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

CHECKS, VERIFIED, SAVED = [], {}, []

CONFIGURATIONS = [
    "B02", "R-B01", "R-B02", "R-B03"
]

ESTIMATORS = ["E03", "E04"]

METADATA = [
    "requirementID",
    "projectID",
    "leakage_group",
    "outer_fold",
    "crossfit_fold"
]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--approve-training",
    action="store_true"
)

args = parser.parse_args()


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL"
    })

    if not passed:
        raise RuntimeError(name)


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1048576),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, value):

    path.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False
        )
    )

    SAVED.append(path)


def save_csv(path, value):

    pd.DataFrame(value).to_csv(
        path,
        index=False
    )

    SAVED.append(path)


def verified_file(path):

    relative = str(path.relative_to(ROOT))

    check(
        f"Verified artifact: {relative}",

        relative in VERIFIED

        and sha256(path) == VERIFIED[relative]
    )

    return path


def read_csv(path):

    return pd.read_csv(
        verified_file(path),

        dtype={
            "requirementID": str,
            "projectID": str,
            "leakage_group": str
        }
    )


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 8 | ABLATION AND ROBUSTNESS EVALUATION")
print("07 | ROBUSTNESS ERROR ESTIMATOR PROTOCOL")
print("=" * 72)


# ============================================================
# 1. INHERITED ARTIFACT INTEGRITY
# ============================================================

directories = [
    ROOT / "experiments/baselines/outputs/validated",

    ROOT / (
        "experiments/defect_error_association/"
        "outputs/validated"
    ),

    ERROR / "outputs/validated",

    ROOT / (
        "experiments/selective_classification/"
        "outputs/validated"
    ),

    V
]

for directory in directories:

    for path in sorted(
        directory.glob("*manifest.json")
    ):

        if (
            directory == V

            and path.name.startswith("07_")
        ):
            continue

        manifest = read_json(path)

        if "exported_artifacts" not in manifest:
            continue

        check(
            f"Inherited validation: {path.name}",

            manifest.get(
                "all_validation_checks_passed",

                manifest.get(
                    "validation_passed",
                    False
                )
            ) is True
        )

        exported = manifest["exported_artifacts"]

        entries = (
            exported.items()

            if isinstance(exported, dict)

            else [
                (
                    item["path"],
                    item["sha256"]
                )
                for item in exported
            ]
        )

        for relative, expected in entries:

            artifact = (ROOT / relative).resolve()

            check(
                f"Inherited integrity: {relative}",

                artifact.is_relative_to(
                    ROOT.resolve()
                )

                and artifact.is_file()

                and sha256(artifact) == expected
            )

            if relative in VERIFIED:

                check(
                    "Consistent inherited checksum",
                    VERIFIED[relative] == expected
                )

            VERIFIED[relative] = expected


previous_path = (
    V / "06A_threshold_aware_features_manifest.json"
)

previous = read_json(
    previous_path
)

check(
    "Threshold-aware features completed",

    previous[
        "threshold_aware_feature_reconstruction_completed"
    ]

    and previous[
        "original_B02_features_reproduced"
    ]

    and previous[
        "D02_alignment_validated"
    ]
)

check(
    "Original B02 feature reproduction passed",

    previous[
        "maximum_B02_feature_difference"
    ] <= 1e-10
)

release_path = (
    FREEZE / "DSHC_v1_release_manifest.json"
)

release = read_json(release_path)

release_hash = sha256(release_path)

check(
    "Frozen release unchanged",

    release_hash

    == previous[
        "frozen_release_manifest_sha256"
    ]
)

inventory = {
    artifact["path"]: artifact["sha256"]
    for artifact in release["artifacts"]
}

check(
    "Frozen artifact count",

    len(inventory) == 422
)

for relative, expected in inventory.items():

    path = (FREEZE / relative).resolve()

    check(
        f"Frozen integrity: {relative}",

        path.is_relative_to(FREEZE.resolve())

        and path.is_file()

        and sha256(path) == expected
    )


# ============================================================
# 2. RECOVER ORIGINAL PHASE 6 IMPLEMENTATION
# ============================================================

source_audit = read_csv(
    T / "06_feature_implementation_source_audit.csv"
)

original_sources = [
    ERROR / "scripts/02_error_estimator_implementation.py",

    ERROR / "scripts/04_primary_error_estimators.py"
]

source_fingerprints = {}

for path in original_sources:

    relative = str(path.relative_to(ROOT))

    rows = source_audit.loc[
        source_audit["source"].eq(relative)
    ]

    check(
        f"Unique original source fingerprint: {path.name}",
        len(rows) == 1
    )

    expected = rows.iloc[0]["sha256"]

    check(
        f"Original Phase 6 source preserved: {path.name}",

        sha256(path) == expected
    )

    source_fingerprints[
        relative
    ] = expected


# Recover the reusable utilities that were exported
# and verified during Phase 6.

utilities = []

for relative, expected in VERIFIED.items():

    path = ROOT / relative

    if (
        path.parent == ERROR / "scripts"

        and path.suffix == ".py"

        and path.name.startswith("dshc_")
    ):

        utilities.append(relative)

        source_fingerprints[
            relative
        ] = expected

check(
    "Original reusable error estimator utility recovered",
    len(utilities) >= 1
)

primary_manifests = sorted(
    (
        ERROR / "outputs/validated"
    ).glob("04*manifest.json")
)

check(
    "Unique original primary estimator manifest",
    len(primary_manifests) == 1
)

primary_manifest = primary_manifests[0]

original = read_json(
    primary_manifest
)

check(
    "Original primary estimator validation passed",

    original.get(
        "all_validation_checks_passed",

        original.get(
            "validation_passed",
            False
        )
    ) is True
)

source_fingerprints[
    str(primary_manifest.relative_to(ROOT))
] = sha256(primary_manifest)


# ============================================================
# 3. VALIDATE ROBUSTNESS TRAINING INPUTS
# ============================================================

profiles = read_csv(
    T / "06A_robustness_feature_profiles.csv"
)

supervision = read_csv(
    M / "06_robustness_error_supervision.csv"
)

check(
    "Twenty-four registered feature matrices",
    len(profiles) == 24
)

check(
    "Unique feature matrix identities",

    not profiles.duplicated(
        [
            "configuration",
            "outer_fold",
            "estimator"
        ]
    ).any()
)

check(
    "Complete error supervision population",
    len(supervision) == 10292
)

keys = [
    "outer_fold",
    "crossfit_fold",
    "requirementID"
]

check(
    "Unique error supervision slots",

    not supervision.duplicated(
        keys + ["configuration"]
    ).any()
)

check(
    "Binary error supervision",

    np.isin(
        supervision[
            "child_exact_set_error"
        ],
        [0, 1]
    ).all()
)

check(
    "Supervision kept outside operational features",

    supervision[
        "supervision_only"
    ].all()

    and not supervision[
        "operational_feature_eligible"
    ].any()
)

training_plan = []

for configuration in CONFIGURATIONS:

    for outer in [1, 2, 3]:

        target = supervision.loc[
            supervision[
                "configuration"
            ].eq(configuration)

            & supervision[
                "outer_fold"
            ].eq(outer)
        ].copy()

        positives = int(
            target[
                "child_exact_set_error"
            ].sum()
        )

        negatives = (
            len(target) - positives
        )

        check(
            "Both error outcome classes represented",

            positives > 0

            and negatives > 0
        )

        matrices = {}

        for estimator in ESTIMATORS:

            row = profiles.loc[
                profiles[
                    "configuration"
                ].eq(configuration)

                & profiles[
                    "outer_fold"
                ].eq(outer)

                & profiles[
                    "estimator"
                ].eq(estimator)
            ]

            check(
                "Unique registered feature source",
                len(row) == 1
            )

            row = row.iloc[0]

            path = ROOT / row["source"]

            frame = read_csv(path)

            features = [
                column

                for column in frame.columns

                if column not in METADATA
            ]

            dimensions = (
                155

                if estimator == "E03"

                else 156
            )

            check(
                "Registered feature dimensions preserved",
                len(features) == dimensions
            )

            check(
                "Finite feature matrix",

                np.isfinite(
                    frame[
                        features
                    ].to_numpy(dtype=float)
                ).all()
            )

            check(
                "Unique feature identifiers",
                not frame.duplicated(keys).any()
            )

            check(
                "Matched feature and supervision identifiers",

                len(frame) == len(target)

                and set(
                    frame[keys].itertuples(
                        index=False,
                        name=None
                    )
                )

                == set(
                    target[keys].itertuples(
                        index=False,
                        name=None
                    )
                )
            )

            check(
                "Error outcome excluded from feature matrix",

                "child_exact_set_error"

                not in features

                and not any(
                    column.startswith("gold__")

                    for column in features
                )
            )

            matrices[estimator] = frame

            training_plan.append({
                "configuration": configuration,

                "outer_fold": outer,

                "estimator": estimator,

                "records": len(frame),

                "feature_dimensions": dimensions,

                "error_records": positives,

                "correct_records": negatives,

                "error_prevalence":
                    positives / len(frame),

                "constant_features": int(
                    (
                        frame[features].nunique() == 1
                    ).sum()
                ),

                "scheduled_model_fits": 1,

                "feature_source":
                    str(path.relative_to(ROOT)),

                "feature_sha256": sha256(path),

                "score_role":
                    "IN_SAMPLE_TRAINING_DIAGNOSTIC_ONLY"
            })

        check(
            "Matched E03/E04 operational features",

            matrices["E03"].equals(
                matrices["E04"][
                    matrices["E03"].columns
                ]
            )
        )

        check(
            "Only one additional E04 feature",

            list(matrices["E04"].columns)

            == list(matrices["E03"].columns)

            + [
                "predicted_non_conformance_probability"
            ]
        )

training_plan = pd.DataFrame(
    training_plan
)

check(
    "Twenty-four planned error estimator fits",

    len(training_plan) == 24

    and training_plan[
        "scheduled_model_fits"
    ].sum() == 24
)

check(
    "Complete 20,584 feature records",

    training_plan["records"].sum()
    == 20584
)

check(
    "Original B02 error supervision preserved",

    training_plan.loc[
        training_plan["configuration"].eq("B02")

        & training_plan["estimator"].eq("E03"),

        "error_records"
    ].sum() == 2191
)


# ============================================================
# 4. REGISTER CONTROLLED TRAINING PROTOCOL
# ============================================================

authorization_path = (
    C / "07_robustness_error_estimator_authorization.json"
)

check(
    "No later error estimator execution overwritten",

    not any(
        V.glob("07A*manifest.json")
    )

    and not any(
        V.glob("08*manifest.json")
    )
)

if authorization_path.exists():

    existing = read_json(
        authorization_path
    )

    check(
        "Existing authorization is not revoked",

        not existing.get(
            "error_estimator_training_authorized",
            False
        )

        or args.approve_training
    )

authorization = {
    "research_name": "DSHC",

    "phase": 8,

    "protocol_id":
        "DSHC_v1_Robustness_Error_Estimation_01",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "researcher_explicit_approval":
        args.approve_training,

    "error_estimator_training_authorized":
        args.approve_training,

    "classifier_configurations":
        CONFIGURATIONS,

    "estimators": ESTIMATORS,

    "outer_folds": [1, 2, 3],

    "primary_classifier": "B02",

    "primary_defect_predictor": "D02",

    "primary_comparison":
        ["E03", "E04"],

    "error_target":
        "child_exact_set_error",

    "estimator_configuration":
        "EXACT_ORIGINAL_PHASE6_CONFIGURATION",

    "hyperparameter_tuning_allowed": False,

    "training_scope":
        "CURRENT_OUTER_DEVELOPMENT_OOF_ONLY",

    "matched_feature_scaling_required": True,

    "B02_original_score_reproduction_required":
        True,

    "gold_defect_operational_inputs": False,

    "planned_model_fits": 24,

    "maximum_model_fits": 24,

    "proposed_runtime_ceiling_seconds": 600,

    "cpu_threads": 1,

    "score_role":
        "IN_SAMPLE_TRAINING_DIAGNOSTIC_ONLY",

    "in_sample_scores_as_independent_evaluation":
        False,

    "independent_meta_evaluation_authorized":
        False,

    "action_risk_training_authorized": False,

    "empirical_policy_selection_authorized": False,

    "reserved_calibration_access_authorized": False,

    "outer_test_access_authorized": False,

    "formal_hypothesis_testing_authorized": False,

    "primary_classifier_changed": False,

    "primary_hypotheses_changed": False,

    "additional_model_training_performed": False,

    "source_fingerprints": source_fingerprints,

    "feature_manifest_sha256":
        sha256(previous_path)
}


# ============================================================
# 5. FINAL INTEGRITY AND ARTIFACT EXPORT
# ============================================================

for relative, expected in VERIFIED.items():

    check(
        f"Inherited preservation: {relative}",

        sha256(ROOT / relative) == expected
    )

for relative, expected in inventory.items():

    check(
        f"Frozen preservation: {relative}",

        sha256(FREEZE / relative) == expected
    )

for relative, expected in (
    source_fingerprints.items()
):

    check(
        f"Original implementation preserved: {relative}",

        sha256(ROOT / relative) == expected
    )

check(
    "Frozen release preserved",

    sha256(release_path) == release_hash
)

save_csv(
    T / "07_robustness_error_estimator_training_plan.csv",
    training_plan
)

save_csv(
    T / "07_original_error_estimator_sources.csv",

    [
        {
            "source": relative,
            "sha256": expected
        }

        for relative, expected in (
            source_fingerprints.items()
        )
    ]
)

save_json(
    authorization_path,
    authorization
)

save_csv(
    T / "07_error_estimator_protocol_validation_checks.csv",
    CHECKS
)

status = (
    "AUTHORIZED"

    if args.approve_training

    else "PENDING APPROVAL"
)

report = f"""
========================================================================
07 | FINAL ROBUSTNESS ERROR ESTIMATOR PROTOCOL SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Classifier configurations    : 4
Estimator configurations     : 2
Outer development folds      : 3
Feature matrices validated   : 24
Feature records              : 20584
Original sources recovered   : {len(source_fingerprints)}
Reusable utilities recovered : {len(utilities)}
Planned model fits           : 24
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

RESEARCH STATUS
Error estimator protocol      : REGISTERED
Original Phase 6 implementation: RECOVERED
Matched E03/E04 features       : VALIDATED
Error supervision              : VALIDATED
Error estimator training       : {status}
Actual model training          : NO
Independent evaluation         : NOT PERFORMED
Action-risk training           : BLOCKED
Primary classifier             : B02 PRESERVED
Primary hypotheses H1/H2/H3     : UNTESTED
Formal hypothesis testing      : BLOCKED
Reserved calibration access    : BLOCKED
Outer test access               : BLOCKED
Frozen artifacts modified       : NO
"""

report_path = (
    R / "07_error_estimator_protocol_report.txt"
)

report_path.write_text(report)

SAVED.append(report_path)

save_json(
    V / "07_error_estimator_protocol_manifest.json",
    {
        "research_name": "DSHC",

        "phase": 8,

        "script": "07",

        "all_validation_checks_passed": True,

        "error_estimator_protocol_registered": True,

        "error_estimator_training_authorized":
            args.approve_training,

        "frozen_artifacts_verified": 422,

        "frozen_release_manifest_sha256":
            release_hash,

        "verified_inherited_artifacts": len(VERIFIED),

        "planned_model_fits": 24,

        "feature_matrices_validated": 24,

        "additional_model_training_performed": False,

        "formal_hypothesis_testing_performed": False,

        "reserved_calibration_accessed": False,

        "outer_test_accessed": False,

        "frozen_artifacts_modified": False,

        "validation_checks": len(CHECKS),

        "exported_artifacts": [
            {
                "path": str(path.relative_to(ROOT)),

                "sha256": sha256(path)
            }

            for path in SAVED
        ]
    }
)

print(report)

print("RECOVERED ESTIMATOR UTILITIES")

for utility in utilities:

    print(utility)

print("=" * 72)
print("07 | ERROR ESTIMATOR PROTOCOL COMPLETED")
print("=" * 72)
