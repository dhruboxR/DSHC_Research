from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
BASE = ROOT / "experiments/baselines"
ASSOC = ROOT / "experiments/defect_error_association"
WORK = ROOT / "experiments/error_prediction"
OUT = WORK / "outputs"

V = OUT / "validated"
T = OUT / "tables"
C = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

META = [
    "outer_fold",
    "crossfit_fold",
    "requirementID",
    "projectID",
    "leakage_group"
]

TARGET = "child_exact_set_error"

ESTIMATORS = ["E00", "E01", "E02", "E03", "E04"]

CHECKS = []
SAVED = []
VERIFIED = {}


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    return pd.read_csv(
        path,
        dtype={
            "requirementID": str,
            "projectID": str,
            "leakage_group": str
        },
        keep_default_na=False
    )


def check(name, condition):
    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL"
    })

    if not passed:
        raise RuntimeError(name)


def save_csv(path, data):
    pd.DataFrame(data).to_csv(path, index=False)
    SAVED.append(path)


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False)
    )
    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 6 | DEFECT-INFORMED ERROR PREDICTION")
print("01 | ERROR PREDICTION DATASET VALIDATION")
print("=" * 72)

# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

for directory in [
    BASE / "outputs/validated",
    ASSOC / "outputs/validated",
    V
]:

    for path in sorted(directory.glob("*manifest.json")):

        if directory == V and path.name.startswith("01_"):
            continue

        manifest = read_json(path)

        if "exported_artifacts" not in manifest:
            continue

        check(
            path.name,
            manifest["all_validation_checks_passed"]
        )

        for artifact in manifest["exported_artifacts"]:

            relative = artifact["path"]
            expected = artifact["sha256"]

            if sha256(ROOT / relative) != expected:
                raise RuntimeError(
                    f"Checksum mismatch: {relative}"
                )

            if relative in VERIFIED:
                assert VERIFIED[relative] == expected

            VERIFIED[relative] = expected

release_path = FREEZE / "DSHC_v1_release_manifest.json"
release = read_json(release_path)
release_hash = sha256(release_path)

initial = read_json(
    V / "00_phase6_workspace_manifest.json"
)

check(
    "Original frozen release unchanged",
    release_hash == initial["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check(
    "Frozen artifact count",
    len(release["artifacts"]) == 422
)

# ============================================================
# 2. AUTHORIZATION AND FEATURE CONTRACT
# ============================================================

auth = read_json(C / "00_phase6_authorization.json")

check(
    "Development implementation authorized",
    auth["development_implementation_allowed"]
    and auth["development_error_estimator_fitting_allowed"]
)

check(
    "Reserved partitions and formal testing blocked",
    not auth["formal_hypothesis_testing_allowed"]
    and not auth["reserved_calibration_access_allowed"]
    and not auth["outer_test_access_allowed"]
)

check(
    "Gold operational inputs prohibited",
    not auth["gold_defects_allowed_as_operational_inputs"]
)

contract = read_json(
    BASE / "configs/13A_canonical_feature_contract.json"
)

FEATURES = contract["feature_columns"]

check(
    "Primary feature comparison preserved",
    FEATURES["E04"] == FEATURES["E03"] + [
        "predicted_non_conformance_probability"
    ]
)

check(
    "Primary error target preserved",
    contract["primary_error_target"] == TARGET
)

# ============================================================
# 3. DATASET CONSTRUCTION AND VALIDATION
# ============================================================

profiles = []
support = []
slot_frames = []

for fold, expected in {1: 860, 2: 934, 3: 779}.items():

    targets = read_csv(
        BASE / "outputs/metrics/error_targets" /
        f"fold_{fold}/12_development_error_targets.csv"
    ).sort_values(META[:3]).reset_index(drop=True)

    operational = read_csv(
        BASE / "outputs/predictions/integrated" /
        f"fold_{fold}/06_traditional_operational_predictions.csv"
    ).sort_values(META[:3]).reset_index(drop=True)

    check(
        f"Fold {fold}: complete supervision",
        len(targets) == expected
        and targets["requirementID"].is_unique
        and targets["outer_fold"].eq(fold).all()
        and targets[TARGET].isin([0, 1]).all()
        and targets[TARGET].nunique() == 2
    )

    check(
        f"Fold {fold}: operational metadata alignment",
        targets[META].equals(operational[META])
    )

    y = targets[TARGET].to_numpy(dtype=int)

    directory = V / f"fold_{fold}"
    directory.mkdir(parents=True, exist_ok=True)

    supervision = targets[META + [TARGET]].copy()

    save_csv(
        directory / "01_error_supervision.csv",
        supervision
    )

    slot_frames.append(supervision)

    matrices = {}

    for estimator in ESTIMATORS:

        columns = FEATURES[estimator]

        frame = read_csv(
            BASE / "outputs/canonical_features" /
            f"fold_{fold}/13A_{estimator}_features.csv"
        ).sort_values(META[:3]).reset_index(drop=True)

        prefix = f"Fold {fold}/{estimator}"

        check(
            f"{prefix}: exact feature schema",
            frame.columns.tolist() == META + columns
        )

        check(
            f"{prefix}: metadata alignment",
            frame[META].equals(targets[META])
        )

        check(
            f"{prefix}: unique feature names",
            len(columns) == len(set(columns))
        )

        values = frame[columns].to_numpy(dtype=float)

        check(
            f"{prefix}: finite feature values",
            np.isfinite(values).all()
            and values.shape == (expected, len(columns))
        )

        prohibited = {
            TARGET,
            "gold_non_conformance",
            "non_conformance",
            "non_singularity",
            "ambiguity_cue_present",
            "gold_child_cardinality",
            "child_omission",
            "child_commission",
            "parent_exact_set_error",
            "empty_child_prediction"
        }

        check(
            f"{prefix}: prohibited variables excluded",
            not set(columns).intersection(prohibited)
        )

        constant = np.ptp(values, axis=0) == 0

        profiles.append({
            "outer_fold": fold,
            "estimator": estimator,
            "records": expected,
            "features": len(columns),
            "variable_features": int((~constant).sum()),
            "constant_features": int(constant.sum()),
            "error_records": int(y.sum()),
            "correct_records": int((y == 0).sum()),
            "error_prevalence": float(y.mean())
        })

        save_csv(
            directory / f"01_{estimator}_training_features.csv",
            frame
        )

        matrices[estimator] = frame

    # Reconcile primary matched comparison.

    check(
        f"Fold {fold}: identical E03/E04 shared features",
        np.array_equal(
            matrices["E03"][FEATURES["E03"]].to_numpy(),
            matrices["E04"][FEATURES["E03"]].to_numpy()
        )
    )

    defect_probability = matrices["E04"][
        "predicted_non_conformance_probability"
    ].to_numpy(dtype=float)

    original_probability = operational[
        "D02__prob__non_conformance"
    ].to_numpy(dtype=float)

    check(
        f"Fold {fold}: D02 probabilities reconciled",
        np.allclose(
            defect_probability,
            original_probability,
            atol=1e-12,
            rtol=0
        )
    )

    check(
        f"Fold {fold}: valid defect probability range",
        ((defect_probability >= 0)
         & (defect_probability <= 1)).all()
    )

    # Supervision support by outcome and crossfit partition.

    for crossfit, part in targets.groupby("crossfit_fold"):

        for outcome in [0, 1]:

            subset = part.loc[part[TARGET].eq(outcome)]

            support.append({
                "outer_fold": fold,
                "crossfit_fold": int(crossfit),
                "error_outcome": outcome,
                "records": len(subset),
                "projects": subset["projectID"].nunique(),
                "leakage_components":
                    subset["leakage_group"].nunique()
            })

# ============================================================
# 4. CROSS-FOLD RECONCILIATION
# ============================================================

profile = pd.DataFrame(profiles)
support = pd.DataFrame(support)

slots = pd.concat(slot_frames, ignore_index=True)

check(
    "Fifteen feature matrices prepared",
    len(profile) == 15
)

check(
    "Development slots reconciled",
    len(slots) == 2573
)

check(
    "Unique outer-fold requirement slots",
    not slots.duplicated(
        ["outer_fold", "requirementID"]
    ).any()
)

check(
    "Error and correct counts reconciled",
    slots[TARGET].sum() == 2191
    and slots[TARGET].eq(0).sum() == 382
)

check(
    "Crossfit support reconciled",
    len(support) == 18
    and support["records"].sum() == 2573
)

multiplicity = (
    slots.groupby("requirementID")
    .size()
    .value_counts()
    .sort_index()
    .rename_axis("development_slot_multiplicity")
    .reset_index(name="unique_requirements")
)

save_csv(
    T / "01_development_slot_multiplicity.csv",
    multiplicity
)

save_csv(
    T / "01_error_estimator_dataset_profiles.csv",
    profile
)

save_csv(
    T / "01_crossfit_error_outcome_support.csv",
    support
)

# ============================================================
# 5. TRAINING DATASET CONTRACT
# ============================================================

dataset_contract = {
    "research_name": "DSHC",
    "research_question": "RQ2",
    "primary_classifier": "B02",
    "primary_defect_predictor": "D02",
    "primary_target": TARGET,
    "primary_comparison": ["E03", "E04"],

    "implemented_estimators": ESTIMATORS,
    "pending_estimators": [
        "E05", "E06", "E07", "E08", "E09"
    ],

    "feature_columns": {
        estimator: FEATURES[estimator]
        for estimator in ESTIMATORS
    },

    "metadata_columns": META,
    "metadata_used_as_predictors": False,
    "supervision_stored_separately": True,
    "gold_defects_as_operational_features": False,

    "training_scope":
        "Separate outer-development OOF datasets",

    "pooled_cross_fold_training_allowed": False,
    "in_sample_evaluation_claims_allowed": False,
    "naive_meta_cross_validation_allowed": False,

    "feature_scaling_fitted": False,
    "error_estimators_trained": False,
    "formal_hypothesis_testing_performed": False,
    "outer_test_access": False,
    "reserved_calibration_access": False
}

save_json(
    C / "01_error_prediction_dataset_contract.json",
    dataset_contract
)

# ============================================================
# 6. ARTIFACT PRESERVATION
# ============================================================

for relative, expected in VERIFIED.items():

    assert sha256(ROOT / relative) == expected

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check(
    "Frozen release preserved",
    sha256(release_path) == release_hash
)

check("Inherited artifacts preserved", True)

save_csv(
    T / "01_dataset_validation_checks.csv",
    CHECKS
)

# ============================================================
# 7. COMPACT REPORT AND MANIFEST
# ============================================================

display = profile.loc[
    profile["estimator"].isin(["E03", "E04"]),
    [
        "outer_fold",
        "estimator",
        "records",
        "features",
        "variable_features",
        "constant_features"
    ]
]

report = f"""
========================================================================
01 | FINAL ERROR PREDICTION DATASET SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Feature matrices prepared    : 15
Supervision datasets         : 3
Development OOF slots        : {len(slots)}
Unique development IDs       : {slots["requirementID"].nunique()}
Classification error slots   : 2191
Correct classification slots: 382
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

PRIMARY FEATURE PROFILES
{display.to_string(index=False)}

RESEARCH STATUS
Training datasets            : VALIDATED
E03/E04 shared features       : IDENTICAL
D02 defect probabilities      : RECONCILED
Supervision separation       : VALIDATED
Feature scaling              : NOT STARTED
Error estimator training     : NOT STARTED
Formal hypothesis testing    : BLOCKED
Reserved calibration access  : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

report_path = OUT / "reports/01_dataset_validation_report.txt"
report_path.write_text(report)
SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 6,
    "script": "01",
    "created_at": datetime.now(timezone.utc).isoformat(),

    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,
    "feature_matrices_prepared": 15,
    "supervision_datasets_prepared": 3,
    "development_oof_slots": len(slots),
    "unique_development_requirements":
        int(slots["requirementID"].nunique()),

    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,
    "training_datasets_validated": True,
    "primary_shared_features_reconciled": True,
    "defect_probabilities_reconciled": True,
    "supervision_stored_separately": True,

    "error_estimator_training_performed": False,
    "empirical_hypotheses_tested": False,
    "outer_test_execution_authorized": False,
    "reserved_calibration_access_authorized": False,
    "frozen_artifacts_modified": False,

    "exported_artifacts": [
        {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]
}

save_json(
    V / "01_error_prediction_dataset_manifest.json",
    manifest
)

print(report)
