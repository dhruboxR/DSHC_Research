from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sys

import numpy as np
import pandas as pd


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"

BASE = ROOT / "experiments/baselines"
WORK = ROOT / "experiments/defect_error_association"
OUT = WORK / "outputs"

V = OUT / "validated"
T = OUT / "tables"
C = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

sys.path.insert(0, str(BASE / "scripts"))

from dshc_dataset_loader import FrozenDatasetLoader

CHECKS = []
SAVED = []
VERIFIED = {}

META = [
    "outer_fold",
    "crossfit_fold",
    "requirementID",
    "projectID",
    "leakage_group"
]

DEFECTS = [
    "non_conformance",
    "non_singularity",
    "ambiguity_cue_present"
]

OUTCOMES = [
    "child_exact_set_error",
    "child_omission",
    "child_commission",
    "parent_exact_set_error",
    "empty_child_prediction"
]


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
print("PHASE 5 | DEFECT-ERROR ASSOCIATION")
print("01 | ASSOCIATION DATASET CONSTRUCTION")
print("=" * 72)

# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

for directory in [BASE / "outputs/validated", V]:

    for path in sorted(directory.glob("*manifest.json")):

        if path.name.startswith("01_") and directory == V:
            continue

        manifest = read_json(path)

        if "exported_artifacts" not in manifest:
            continue

        check(
            f"Inherited manifest: {path.name}",
            manifest["all_validation_checks_passed"]
        )

        for artifact in manifest["exported_artifacts"]:

            relative = artifact["path"]
            expected = artifact["sha256"]

            assert sha256(ROOT / relative) == expected

            if relative in VERIFIED:
                assert VERIFIED[relative] == expected

            VERIFIED[relative] = expected

release_path = FREEZE / "DSHC_v1_release_manifest.json"
release = read_json(release_path)
release_hash = sha256(release_path)

initial = read_json(V / "00_phase5_workspace_manifest.json")

check(
    "Frozen release unchanged",
    release_hash == initial["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check("Frozen artifact count", len(release["artifacts"]) == 422)

# ============================================================
# 2. AUTHORIZATION VALIDATION
# ============================================================

authorization = read_json(
    C / "00_phase5_authorization.json"
)

check(
    "Association analysis authorized",
    authorization["development_implementation_allowed"]
    and authorization["gold_defects_allowed_for_association_analysis"]
)

check(
    "Gold operational features prohibited",
    not authorization["gold_defects_allowed_as_operational_inputs"]
)

check(
    "Reserved partitions remain blocked",
    not authorization["outer_test_access_allowed"]
    and not authorization["reserved_calibration_access_allowed"]
)

check(
    "Formal hypothesis testing prohibited",
    not authorization["formal_hypothesis_testing_allowed"]
)

# ============================================================
# 3. ASSOCIATION DATASET CONSTRUCTION
# ============================================================

loader = FrozenDatasetLoader()

CHILDREN = loader.taxonomy["child_target_columns"]

LINGUISTIC = [
    "word_count",
    "character_count",
    "contains_mandatory_modal",
    "contains_weak_modal",
    "contains_and"
]

check(
    "Required linguistic controls available",
    set(LINGUISTIC) <= set(loader.feature_columns)
)

profiles = []
datasets = []

for outer, expected in {1: 860, 2: 934, 3: 779}.items():

    errors = read_csv(
        BASE / "outputs/metrics/error_targets" /
        f"fold_{outer}/12_development_error_targets.csv"
    )

    gold = read_csv(
        BASE / "outputs/metrics/integrated" /
        f"fold_{outer}/06_traditional_gold_outcomes.csv"
    )

    operational = read_csv(
        BASE / "outputs/predictions/integrated" /
        f"fold_{outer}/06_traditional_operational_predictions.csv"
    )

    features = read_csv(
        BASE / "outputs/canonical_features" /
        f"fold_{outer}/13A_E03_features.csv"
    )

    fold_parts = []

    for crossfit in [1, 2, 3]:

        context = {
            "outer_fold": outer,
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

        ids = holdout.metadata["requirementID"].tolist()

        def align(frame):

            part = frame.loc[
                frame["crossfit_fold"].eq(crossfit)
            ].copy()

            assert len(part) == len(ids)
            assert part["requirementID"].is_unique
            assert set(part["requirementID"]) == set(ids)

            return (
                part.set_index("requirementID")
                .loc[ids]
                .reset_index()
            )

        e = align(errors)
        g = align(gold)
        op = align(operational)
        x = align(features)

        prefix = f"Outer {outer}/Crossfit {crossfit}"

        check(
            f"{prefix}: metadata alignment",
            e[META].equals(g[META])
            and e[META].equals(op[META])
            and e[META].equals(x[META])
        )

        for column in [
            "requirementID",
            "projectID",
            "leakage_group"
        ]:

            check(
                f"{prefix}: loader alignment {column}",
                e[column].astype(str).tolist()
                == holdout.metadata[column].astype(str).tolist()
            )

            check(
                f"{prefix}: disjoint {column}",
                set(fit.metadata[column]).isdisjoint(
                    holdout.metadata[column]
                )
            )

        y = holdout.targets[CHILDREN].to_numpy(dtype=int)

        check(
            f"{prefix}: gold classification targets",
            np.array_equal(
                y,
                g[CHILDREN].to_numpy(dtype=int)
            )
        )

        check(
            f"{prefix}: defect identifier alignment",
            defect_holdout.metadata["requirementID"].tolist()
            == ids
        )

        for defect in DEFECTS:

            check(
                f"{prefix}: defect annotation {defect}",
                np.array_equal(
                    g[defect].to_numpy(dtype=int),
                    defect_holdout.targets[defect].to_numpy(dtype=int)
                )
            )

        # Reproduce classification errors.

        probabilities = op[
            [f"B02__prob__{c}" for c in CHILDREN]
        ].to_numpy(dtype=float)

        check(
            f"{prefix}: valid probabilities",
            np.isfinite(probabilities).all()
            and ((probabilities >= 0) &
                 (probabilities <= 1)).all()
        )

        predictions = (probabilities >= 0.5).astype(int)

        reconstructed_error = np.any(
            predictions != y,
            axis=1
        ).astype(int)

        check(
            f"{prefix}: error outcome reproduced",
            np.array_equal(
                reconstructed_error,
                e["child_exact_set_error"].to_numpy(dtype=int)
            )
        )

        # Training-only label prevalence.

        prevalence = (
            fit.targets[CHILDREN]
            .mean()
            .to_numpy(dtype=float)
        )

        stored_prevalence = op[
            [f"B02__prevalence__{c}" for c in CHILDREN]
        ].to_numpy(dtype=float)

        check(
            f"{prefix}: training-only prevalence",
            np.allclose(
                stored_prevalence,
                prevalence[None, :],
                atol=1e-12,
                rtol=0
            )
        )

        gold_cardinality = y.sum(axis=1)

        check(
            f"{prefix}: nonempty gold labels",
            (gold_cardinality > 0).all()
        )

        gold_label_frequency = (
            (y * prevalence[None, :]).sum(axis=1)
            / gold_cardinality
        )

        unseen_gold = np.any(
            (y == 1) & (prevalence[None, :] == 0),
            axis=1
        ).astype(int)

        # Association dataset.
        # Gold annotations are diagnostic variables only.

        result = e[META + OUTCOMES].copy()

        for defect in DEFECTS:
            result[defect] = g[defect].to_numpy(dtype=int)

        for feature in LINGUISTIC:

            values = x[feature].to_numpy(dtype=float)

            check(
                f"{prefix}: linguistic control {feature}",
                np.allclose(
                    values,
                    holdout.linguistic_features[
                        feature
                    ].to_numpy(dtype=float)
                )
            )

            result[feature] = values

        result["log_word_count"] = np.log1p(
            result["word_count"]
        )

        result["gold_child_cardinality"] = gold_cardinality

        result["predicted_child_cardinality"] = (
            predictions.sum(axis=1)
        )

        result["mean_gold_label_training_prevalence"] = (
            gold_label_frequency
        )

        result["any_training_absent_gold_label"] = unseen_gold

        numeric = result.drop(columns=META)

        check(
            f"{prefix}: finite association variables",
            np.isfinite(
                numeric.to_numpy(dtype=float)
            ).all()
        )

        for column in DEFECTS + OUTCOMES:

            check(
                f"{prefix}: binary {column}",
                result[column].isin([0, 1]).all()
            )

        fold_parts.append(result)

    fold = pd.concat(
        fold_parts,
        ignore_index=True
    ).sort_values(META[:3]).reset_index(drop=True)

    check(
        f"Fold {outer}: complete association dataset",
        len(fold) == expected
        and fold["requirementID"].is_unique
    )

    directory = V / f"fold_{outer}"
    directory.mkdir(parents=True, exist_ok=True)

    save_csv(
        directory / "01_association_dataset.csv",
        fold
    )

    profiles.append({
        "outer_fold": outer,
        "records": len(fold),
        "projects": fold["projectID"].nunique(),
        "leakage_components": fold["leakage_group"].nunique(),
        "classification_errors": int(
            fold["child_exact_set_error"].sum()
        ),
        "correct_classifications": int(
            fold["child_exact_set_error"].eq(0).sum()
        ),
        "non_conformance_records": int(
            fold["non_conformance"].sum()
        ),
        "non_singularity_records": int(
            fold["non_singularity"].sum()
        ),
        "ambiguity_records": int(
            fold["ambiguity_cue_present"].sum()
        ),
        "training_absent_gold_label_records": int(
            fold["any_training_absent_gold_label"].sum()
        ),
        "missing_values": int(fold.isna().sum().sum())
    })

    datasets.append(fold)

# ============================================================
# 4. DATASET RECONCILIATION
# ============================================================

combined = pd.concat(datasets, ignore_index=True)

check(
    "All 2573 development slots reconstructed",
    len(combined) == 2573
)

check(
    "Unique outer-fold requirement slots",
    not combined.duplicated(
        ["outer_fold", "requirementID"]
    ).any()
)

check(
    "Classification error count reconciled",
    combined["child_exact_set_error"].sum() == 2191
)

check(
    "Correct classification count reconciled",
    combined["child_exact_set_error"].eq(0).sum() == 382
)

check(
    "No missing association values",
    not combined.isna().any().any()
)

profile = pd.DataFrame(profiles)

save_csv(
    T / "01_association_dataset_profiles.csv",
    profile
)

# ============================================================
# 5. ASSOCIATION VARIABLE CONTRACT
# ============================================================

contract = {
    "research_question": "RQ1",
    "classifier": "B02",
    "population": "primary",
    "primary_outcome": "child_exact_set_error",
    "primary_exposure": "non_conformance",
    "secondary_exposure": "non_singularity",
    "exploratory_exposure": "ambiguity_cue_present",

    "candidate_adjustment_covariates": [
        "log_word_count",
        "gold_child_cardinality",
        "mean_gold_label_training_prevalence",
        "any_training_absent_gold_label",
        "outer_fold"
    ],

    "sensitivity_covariates": [
        "contains_mandatory_modal",
        "contains_weak_modal",
        "contains_and"
    ],

    "primary_estimand": "Adjusted marginal risk difference",
    "association_is_causal": False,
    "training_frequency_source": "Corresponding crossfit fit",
    "gold_annotations_diagnostic_only": True,
    "operational_prediction_input_eligible": False,
    "repeated_development_slots": True,
    "independent_record_pooling_allowed": False,
    "association_models_fitted": False,
    "formal_hypothesis_testing_performed": False,
    "outer_test_access": False,
    "reserved_calibration_access": False
}

save_json(
    C / "01_association_variable_contract.json",
    contract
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
    T / "01_association_dataset_validation_checks.csv",
    CHECKS
)

# ============================================================
# 7. FINAL MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",
    "phase": 5,
    "script": "01",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,
    "association_dataset_files": 3,
    "development_oof_slots": len(combined),
    "classification_error_slots": 2191,
    "correct_classification_slots": 382,
    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,
    "association_dataset_constructed": True,
    "association_models_fitted": False,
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
    V / "01_association_dataset_manifest.json",
    manifest
)

# ============================================================
# 8. COMPACT TERMINAL SUMMARY
# ============================================================

summary = f"""
========================================================================
01 | FINAL ASSOCIATION DATASET SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Association datasets         : 3
Development OOF slots        : {len(combined)}
Classification error slots   : 2191
Correct classification slots : 382
Missing values               : 0
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

FOLD PROFILES
{profile.to_string(index=False)}

RESEARCH STATUS
Association dataset          : CONSTRUCTED
Gold annotations             : DIAGNOSTIC ONLY
Training prevalence          : VALIDATED
Association model fitting    : NOT STARTED
Formal hypothesis testing    : BLOCKED
Reserved calibration access  : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

print(summary)

(
    OUT / "reports/01_association_dataset_construction_report.txt"
).write_text(summary)
