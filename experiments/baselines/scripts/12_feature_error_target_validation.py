from pathlib import Path
from datetime import datetime
import hashlib
import json

import numpy as np
import pandas as pd

from dshc_dataset_loader import FrozenDatasetLoader
from dshc_operational_features import build_features


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
WORK = ROOT / "experiments/baselines"
OUT = WORK / "outputs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

VALIDATED = OUT / "validated"
TABLES = OUT / "tables"
METRICS = OUT / "metrics"
FEATURES = OUT / "features"
REPORTS = OUT / "reports"
CONFIGS = WORK / "configs"

META = [
    "outer_fold",
    "crossfit_fold",
    "requirementID",
    "projectID",
    "leakage_group"
]

DIMENSIONS = {
    "E00": 1,
    "E01": 116,
    "E02": 126,
    "E03": 155,
    "E04": 156
}

COUNTS = {1: 860, 2: 934, 3: 779}

REPORT = []
CHECKS = []
SAVED = []


def log(message=""):
    print(message, flush=True)
    REPORT.append(str(message))


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    return pd.read_csv(
        path,
        dtype={
            "requirementID": str,
            "projectID": str,
            "leakage_group": str
        }
    )


def save_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)
    SAVED.append(path)


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False)
    )
    SAVED.append(path)


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL"
    })

    log(f"{name:65s}: {'PASS' if passed else 'FAIL'}")

    if not passed:
        raise RuntimeError(name)


log("=" * 78)
log("DSHC RESEARCH")
log("PHASE 4 | BASELINE IMPLEMENTATION")
log("12 | FEATURE CONTRACT AND ERROR TARGET VALIDATION")
log("=" * 78)
log(f"Execution time: {datetime.now().isoformat()}")


# ============================================================
# 1. ARTIFACT INTEGRITY
# ============================================================

log("\n1. ARTIFACT INTEGRITY")

verified = {}
completed = set()

for path in sorted(VALIDATED.glob("*manifest.json")):

    if path.name.startswith("12_"):
        continue

    manifest = read_json(path)

    if "exported_artifacts" not in manifest:
        continue

    assert manifest["all_validation_checks_passed"]

    completed.add(str(manifest["script"]))

    for artifact in manifest["exported_artifacts"]:

        relative = artifact["path"]
        expected = artifact["sha256"]

        assert sha256(ROOT / relative) == expected

        if relative in verified:
            assert verified[relative] == expected

        verified[relative] = expected

required = {
    "00", "01", "02", "03", "04", "05",
    "06", "07", "08", "08A", "08B",
    "08C", "08D", "09", "10", "11"
}

check("All sixteen prerequisite scripts verified",
      required <= completed)

release_path = FREEZE / "DSHC_v1_release_manifest.json"
release = read_json(release_path)
release_hash = sha256(release_path)

initialization = read_json(
    VALIDATED /
    "00_baseline_workspace_initialization_manifest.json"
)

check(
    "Frozen release manifest unchanged",
    release_hash ==
    initialization["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check(
    "All frozen artifacts verified",
    len(release["artifacts"]) == 422
)

approval = read_json(
    VALIDATED /
    "10_scientific_baseline_approval_manifest.json"
)

check(
    "Approved baseline amendment preserved",
    sha256(ROOT / approval["approved_amendment_path"])
    == approval["approved_amendment_sha256"]
)

check(
    "Development feature work authorized",
    approval["researcher_explicit_approval"]
    and approval["development_feature_implementation_authorized"]
)

check(
    "Reserved partitions remain blocked",
    not approval["outer_test_execution_authorized"]
    and not approval["reserved_calibration_access_authorized"]
)

log(f"Inherited artifacts verified: {len(verified)}")


# ============================================================
# 2. FROZEN FEATURE SPECIFICATION REVIEW
# ============================================================

log("\n2. FROZEN FEATURE SPECIFICATION REVIEW")

specification_names = [
    "07_error_estimator_feature_sets.json",
    "07_error_estimator_configuration.json",
    "07_feature_numerical_policy.json",
    "07_text_feature_definition.json",
    "08_model_selection_metric_policy.json"
]

specification_records = []
specifications = {}

for filename in specification_names:

    matches = list(FREEZE.rglob(filename))

    check(
        f"Unique frozen specification: {filename}",
        len(matches) == 1
    )

    path = matches[0]
    specifications[filename] = read_json(path)

    specification_records.append({
        "filename": filename,
        "frozen_path": str(path.relative_to(FREEZE)),
        "sha256": sha256(path)
    })

schema = read_json(
    CONFIGS / "11_operational_feature_schema.json"
)

check(
    "Registered E00-E04 dimensions preserved",
    schema["feature_dimensions"] == DIMENSIONS
)

check(
    "Metadata excluded from predictor schema",
    schema["metadata_used_as_predictors"] is False
)

check(
    "Original prediction threshold preserved",
    schema["threshold"] == 0.5
)

check(
    "E04 adds exactly one defect feature",
    schema["feature_columns"]["E04"] ==
    schema["feature_columns"]["E03"] +
    ["predicted_non_conformance"]
)

# Preserve frozen specification contents for semantic review.
# Their exact internal JSON schema is not assumed.

save_json(
    VALIDATED / "12_frozen_feature_specification_snapshot.json",
    specifications
)

save_csv(
    TABLES / "12_frozen_specification_register.csv",
    specification_records
)


# ============================================================
# 3. FEATURE AND ERROR TARGET VALIDATION
# ============================================================

log("\n3. FEATURE AND ERROR TARGET VALIDATION")

loader = FrozenDatasetLoader()

TARGETS = loader.classification_columns
PARENTS = loader.taxonomy["parent_target_columns"]
CHILDREN = loader.taxonomy["child_target_columns"]
LINGUISTIC = loader.feature_columns

assert TARGETS == PARENTS + CHILDREN

support_rows = []
feature_rows = []
all_outcomes = []

historical_errors = read_csv(
    METRICS /
    "06_development_classification_error_diagnostics.csv"
)


def error_support(frame, target, fold, scope, crossfit=None):

    positive = frame[target].eq(1)
    negative = frame[target].eq(0)

    positive_groups = set(
        frame.loc[positive, "leakage_group"]
    )

    negative_groups = set(
        frame.loc[negative, "leakage_group"]
    )

    return {
        "outer_fold": fold,
        "crossfit_fold": crossfit,
        "scope": scope,
        "target": target,
        "records": len(frame),
        "positive_records": int(positive.sum()),
        "negative_records": int(negative.sum()),
        "positive_prevalence": float(positive.mean()),
        "positive_components": len(positive_groups),
        "negative_components": len(negative_groups),
        "mixed_components": len(
            positive_groups & negative_groups
        ),
        "both_classes_available": bool(
            positive.any() and negative.any()
        )
    }


ERROR_TARGETS = [
    "child_exact_set_error",
    "child_omission",
    "child_commission",
    "parent_exact_set_error",
    "empty_child_prediction"
]

for fold in [1, 2, 3]:

    log(f"\nOUTER DEVELOPMENT FOLD {fold}")

    operational = read_csv(
        OUT / "predictions/integrated" /
        f"fold_{fold}/"
        "06_traditional_operational_predictions.csv"
    )

    gold = read_csv(
        METRICS / "integrated" /
        f"fold_{fold}/06_traditional_gold_outcomes.csv"
    )

    operational = operational.sort_values(
        META[:3]
    ).reset_index(drop=True)

    gold = gold.sort_values(
        META[:3]
    ).reset_index(drop=True)

    check(
        f"Fold {fold}: operational/gold metadata aligned",
        operational[META].equals(gold[META])
    )

    check(
        f"Fold {fold}: expected development population",
        len(gold) == COUNTS[fold]
        and gold["requirementID"].is_unique
    )

    feature_frames = {}

    for estimator, dimension in DIMENSIONS.items():

        frame = read_csv(
            FEATURES / f"fold_{fold}" /
            f"11_{estimator}_development_features.csv"
        ).sort_values(
            META[:3]
        ).reset_index(drop=True)

        columns = schema["feature_columns"][estimator]

        check(
            f"Fold {fold}/{estimator}: exact feature schema",
            list(frame.columns) == META + columns
            and len(columns) == dimension
        )

        check(
            f"Fold {fold}/{estimator}: metadata aligned",
            frame[META].equals(operational[META])
        )

        values = frame[columns].to_numpy(dtype=float)

        check(
            f"Fold {fold}/{estimator}: numerical validity",
            np.isfinite(values).all()
        )

        constant = np.ptp(values, axis=0) == 0

        feature_rows.append({
            "outer_fold": fold,
            "estimator": estimator,
            "records": len(frame),
            "dimensions": dimension,
            "constant_features": int(constant.sum()),
            "nonconstant_features": int((~constant).sum()),
            "constant_feature_names": ";".join(
                np.asarray(columns)[constant]
            )
        })

        feature_frames[estimator] = frame

    check(
        f"Fold {fold}: E03/E04 exact shared feature equality",
        feature_frames["E03"].equals(
            feature_frames["E04"].drop(
                columns="predicted_non_conformance"
            )
        )
    )

    outcomes = []

    for crossfit in [1, 2, 3]:

        context = {
            "outer_fold": fold,
            "crossfit_fold": crossfit,
            "stage": "crossfit"
        }

        fit = loader.load(
            **context,
            role="crossfit_fit"
        )

        holdout = loader.load(
            **context,
            role="crossfit_holdout"
        )

        defect_holdout = loader.load(
            **context,
            role="crossfit_holdout",
            task="defect"
        )

        fit.require_fit()

        ids = holdout.metadata["requirementID"]

        prefix = f"Outer {fold}/Crossfit {crossfit}"

        for column in [
            "requirementID",
            "projectID",
            "leakage_group"
        ]:

            assert set(fit.metadata[column]).isdisjoint(
                holdout.metadata[column]
            )

        def align(frame):

            subset = frame.loc[
                frame["crossfit_fold"].eq(crossfit)
            ]

            assert len(subset) == holdout.size
            assert subset["requirementID"].is_unique
            assert set(subset["requirementID"]) == set(ids)

            return (
                subset.set_index("requirementID")
                .loc[ids]
                .reset_index()
            )

        op = align(operational)
        g = align(gold)

        p = op[
            [f"B02__prob__{t}" for t in TARGETS]
        ].to_numpy(dtype=float)

        m = op[
            [f"B02__trainable__{t}" for t in TARGETS]
        ].to_numpy(dtype=int)

        v = op[
            [f"B02__prevalence__{t}" for t in TARGETS]
        ].to_numpy(dtype=float)

        d = op[
            "D02__prob__non_conformance"
        ].to_numpy(dtype=float)

        check(
            f"{prefix}: training-only prevalence",
            np.allclose(
                v,
                fit.targets[TARGETS].mean().to_numpy(),
                atol=1e-12,
                rtol=0
            )
        )

        rebuilt = build_features(
            probabilities=p,
            trainable=m,
            prevalence=v,
            linguistic=holdout.linguistic_features[
                LINGUISTIC
            ].to_numpy(dtype=float),
            defect_probability=d,
            target_names=TARGETS,
            linguistic_names=LINGUISTIC
        )

        for estimator, matrix in rebuilt.items():

            stored = align(
                feature_frames[estimator]
            )

            check(
                f"{prefix}/{estimator}: features reproduced",
                list(matrix.columns) ==
                schema["feature_columns"][estimator]
                and np.allclose(
                    matrix.to_numpy(dtype=float),
                    stored[matrix.columns].to_numpy(dtype=float),
                    rtol=1e-10,
                    atol=1e-12
                )
            )

        y = holdout.targets[TARGETS].to_numpy(dtype=int)

        check(
            f"{prefix}: classification gold reconciled",
            np.array_equal(
                y,
                g[TARGETS].to_numpy(dtype=int)
            )
        )

        assert defect_holdout.metadata[
            "requirementID"
        ].equals(ids)

        for target in [
            "non_conformance",
            "non_singularity",
            "ambiguity_cue_present"
        ]:

            assert np.array_equal(
                g[target].to_numpy(dtype=int),
                defect_holdout.targets[target].to_numpy(dtype=int)
            )

        prediction = (p >= 0.5).astype(int)

        check(
            f"{prefix}: stored classification decisions",
            np.array_equal(
                prediction,
                op[
                    [f"B02__pred__{t}" for t in TARGETS]
                ].to_numpy(dtype=int)
            )
        )

        yc = y[:, len(PARENTS):]
        pc = prediction[:, len(PARENTS):]

        yp = y[:, :len(PARENTS)]
        pp = prediction[:, :len(PARENTS)]

        result = op[META].copy()

        result["child_exact_set_error"] = np.any(
            yc != pc, axis=1
        ).astype(int)

        result["child_omission"] = np.any(
            (yc == 1) & (pc == 0),
            axis=1
        ).astype(int)

        result["child_commission"] = np.any(
            (yc == 0) & (pc == 1),
            axis=1
        ).astype(int)

        result["parent_exact_set_error"] = np.any(
            yp != pp, axis=1
        ).astype(int)

        result["empty_child_prediction"] = (
            pc.sum(axis=1) == 0
        ).astype(int)

        result["gold_child_cardinality"] = yc.sum(axis=1)
        result["predicted_child_cardinality"] = pc.sum(axis=1)

        check(
            f"{prefix}: exact error decomposition",
            np.array_equal(
                result["child_exact_set_error"].to_numpy(),
                np.maximum(
                    result["child_omission"],
                    result["child_commission"]
                )
            )
        )

        check(
            f"{prefix}: nonempty gold child sets",
            np.all(yc.sum(axis=1) > 0)
        )

        check(
            f"{prefix}: empty child implies exact error",
            result.loc[
                result["empty_child_prediction"].eq(1),
                "child_exact_set_error"
            ].eq(1).all()
        )

        for target in ERROR_TARGETS:

            support_rows.append(
                error_support(
                    result,
                    target,
                    fold,
                    "crossfit_holdout",
                    crossfit
                )
            )

        outcomes.append(result)

    fold_outcomes = pd.concat(
        outcomes, ignore_index=True
    ).sort_values(
        META[:3]
    ).reset_index(drop=True)

    historical = historical_errors.loc[
        historical_errors["outer_fold"].eq(fold)
    ].sort_values(
        META[:3]
    ).reset_index(drop=True)

    check(
        f"Fold {fold}: historical error metadata aligned",
        historical[META].equals(fold_outcomes[META])
    )

    mapping = {
        "child_exact_set_error": "B02__child_exact_set_error",
        "child_omission": "B02__omission",
        "child_commission": "B02__commission",
        "empty_child_prediction": "B02__empty_child"
    }

    for new_column, old_column in mapping.items():

        check(
            f"Fold {fold}: {new_column} reproduced",
            np.array_equal(
                fold_outcomes[new_column],
                historical[old_column]
            )
        )

    for target in ERROR_TARGETS:

        support_rows.append(
            error_support(
                fold_outcomes,
                target,
                fold,
                "outer_development_oof"
            )
        )

    check(
        f"Fold {fold}: primary error target trainable",
        fold_outcomes[
            "child_exact_set_error"
        ].nunique() == 2
    )

    directory = METRICS / "error_targets" / f"fold_{fold}"
    directory.mkdir(parents=True, exist_ok=True)

    save_csv(
        directory / "12_development_error_targets.csv",
        fold_outcomes
    )

    all_outcomes.append(fold_outcomes)


# ============================================================
# 4. ERROR TARGET SUPPORT ASSESSMENT
# ============================================================

log("\n4. ERROR TARGET SUPPORT ASSESSMENT")

support = pd.DataFrame(support_rows)

primary_support = support.loc[
    support["target"].eq("child_exact_set_error")
    & support["scope"].eq("outer_development_oof")
]

log(
    primary_support[[
        "outer_fold",
        "records",
        "positive_records",
        "negative_records",
        "positive_prevalence",
        "positive_components",
        "negative_components",
        "mixed_components"
    ]].round(4).to_string(index=False)
)

check(
    "Primary error target trainable in all outer folds",
    primary_support["both_classes_available"].all()
    and len(primary_support) == 3
)

check(
    "Expected error support profile count",
    len(support) == 60
)

combined = pd.concat(
    all_outcomes,
    ignore_index=True
)

check(
    "All 2573 development error targets reconstructed",
    len(combined) == 2573
    and not combined.duplicated(
        ["outer_fold", "requirementID"]
    ).any()
)

save_csv(
    TABLES / "12_error_target_support.csv",
    support
)

save_csv(
    TABLES / "12_primary_error_target_support.csv",
    primary_support
)


# ============================================================
# 5. FEATURE VARIABILITY DIAGNOSTICS
# ============================================================

log("\n5. FEATURE VARIABILITY DIAGNOSTICS")

variability = pd.DataFrame(feature_rows)

log(
    variability[[
        "outer_fold",
        "estimator",
        "dimensions",
        "constant_features",
        "nonconstant_features"
    ]].to_string(index=False)
)

save_csv(
    TABLES / "12_feature_variability_profiles.csv",
    variability
)

# Constant columns remain in the registered schema.
# No post-hoc feature removal is performed.


# ============================================================
# 6. DEVELOPMENT SUPERVISION CONTRACT
# ============================================================

contract = {
    "research_name": "DSHC",
    "primary_classifier": "B02",
    "primary_defect_predictor": "D02",
    "primary_error_target": "child_exact_set_error",
    "primary_error_estimators": ["E03", "E04"],
    "feature_dimensions": DIMENSIONS,
    "metadata_columns": META,
    "metadata_used_as_predictors": False,
    "error_targets_used_as_predictors": False,
    "gold_defect_annotations_used_as_predictors": False,
    "primary_error_target_both_classes_verified": True,
    "outer_fold_specific_training_required": True,
    "pooling_outer_development_folds_allowed": False,
    "constant_feature_removal_performed": False,
    "feature_scaling_performed": False,
    "frozen_specifications_located": True,
    "frozen_specification_semantic_review_pending": True,
    "same_data_meta_estimator_evaluation_is_unbiased": False,
    "error_estimator_training_performed": False,
    "formal_statistical_power_established": False,
    "outer_test_execution_authorized": False,
    "reserved_calibration_access_authorized": False
}

save_json(
    CONFIGS / "12_development_supervision_contract.json",
    contract
)


# ============================================================
# 7. FINAL ARTIFACT PRESERVATION
# ============================================================

log("\n7. ARTIFACT PRESERVATION")

for relative, expected in verified.items():

    assert sha256(ROOT / relative) == expected

check("Inherited artifacts preserved", True)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check("All 422 frozen artifacts preserved", True)

check(
    "Frozen release manifest preserved",
    sha256(release_path) == release_hash
)

save_csv(
    TABLES / "12_feature_error_validation_checks.csv",
    CHECKS
)


# ============================================================
# 8. FINAL MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",
    "phase": 4,
    "script": "12",
    "created_at": datetime.now().isoformat(),
    "verified_inherited_artifacts": len(verified),
    "frozen_artifacts_verified": 422,
    "development_oof_slots": len(combined),
    "feature_configurations_validated": 5,
    "feature_files_reconciled": 15,
    "error_target_files_generated": 3,
    "error_support_profiles": len(support),
    "feature_variability_profiles": len(variability),
    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,
    "operational_features_reproduced": True,
    "matched_E03_E04_contract_validated": True,
    "primary_error_targets_reconstructed": True,
    "primary_error_target_trainable_all_outer_folds": True,
    "frozen_specification_semantic_review_pending": True,
    "error_estimator_training_performed": False,
    "model_training_performed": False,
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
    VALIDATED /
    "12_feature_error_target_validation_manifest.json",
    manifest
)

log("\n" + "=" * 78)
log("12 | FINAL FEATURE AND ERROR TARGET SUMMARY")
log("=" * 78)

log(f"Inherited artifacts verified : {len(verified)}")
log("Frozen artifacts verified    : 422")
log(f"Development error targets    : {len(combined)}")
log("Feature configurations        : 5")
log("Feature files reconciled      : 15")
log("Error target files generated  : 3")
log(f"Error support profiles        : {len(support)}")
log(f"Validation checks            : {len(CHECKS)}")
log("Failed validation checks     : 0")

log("\nRESEARCH STATUS")

log("Operational feature reproduction : PASS")
log("Primary error target validation  : PASS")
log("Primary error target trainability: PASS")
log("E03/E04 matched contract         : PASS")
log("Frozen semantic review           : PENDING")
log("Error estimator training         : NOT STARTED")
log("Reserved calibration access      : BLOCKED")
log("Outer test access                : BLOCKED")
log("Research hypotheses tested       : NO")
log("Frozen artifacts modified        : NO")

log("\n12 | FEATURE AND ERROR TARGET VALIDATION COMPLETED")

(
    REPORTS / "12_feature_error_target_validation_report.txt"
).write_text("\n".join(REPORT) + "\n")
