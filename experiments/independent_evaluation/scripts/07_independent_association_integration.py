import hashlib
import json
import sys

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path.cwd()

ASSOCIATION = ROOT / "experiments/defect_error_association"
WORK = ROOT / "experiments/independent_evaluation"

FROZEN = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

CONFIG = WORK / "configs"
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"

CHECKS = []
SOURCES = {}
SAVED = []

EXPOSURE = "non_conformance"
OUTCOME = "child_exact_set_error"

ABSENT = "any_training_absent_gold_label"


def check(name, condition):

    condition = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if condition else "FAIL"
    })

    if not condition:
        raise RuntimeError(name)


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1048576), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def relative(path):
    return str(path.relative_to(ROOT))


def register(path):

    check(
        f"Artifact available: {path.name}",
        path.is_file()
    )

    SOURCES[relative(path)] = sha256(path)


def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=2) + "\n"
    )

    SAVED.append(path)


def save_csv(path, data):

    pd.DataFrame(data).to_csv(
        path, index=False
    )

    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
print("07 | INDEPENDENT ASSOCIATION INTEGRATION")
print("=" * 72)


# ----------------------------------------------------------
# 1. Frozen artifact verification
# ----------------------------------------------------------

release_path = (
    FROZEN / "DSHC_v1_release_manifest.json"
)

check(
    "Frozen release manifest unchanged",
    sha256(release_path) ==
    "a109f60d8e1aec0cf51440acf0724379"
    "ab0724a81796bf8dbb37790d8d81511b"
)

release = json.loads(
    release_path.read_text()
)

check(
    "Frozen artifact count",
    len(release["artifacts"]) == 422
)

frozen_hashes = {}

for item in release["artifacts"]:

    path = FROZEN / item["path"]

    check(
        f"Frozen checksum: {item['path']}",
        path.is_file()
        and sha256(path) == item["sha256"]
    )

    frozen_hashes[path] = item["sha256"]


# ----------------------------------------------------------
# 2. Previous sensitivity integration contract
# ----------------------------------------------------------

prior_path = (
    CONFIG / "06A_annotation_subset_contract.json"
)

prior_manifest_path = (
    VALIDATED /
    "06A_annotation_sensitivity_integration_manifest.json"
)

register(prior_path)
register(prior_manifest_path)

prior = json.loads(prior_path.read_text())

prior_manifest = json.loads(
    prior_manifest_path.read_text()
)

inventory = {
    item["path"]: item["sha256"]
    for item in prior_manifest["artifacts"]
}

check(
    "Previous sensitivity contract checksum",
    inventory[relative(prior_path)]
    == sha256(prior_path)
)

check(
    "Annotation subset filtering validated",
    prior["synthetic_subset_filtering_validated"]
)

for key in [
    "additional_training_authorized",
    "independent_prediction_authorized",
    "reserved_calibration_access_authorized",
    "outer_test_access_authorized"
]:

    check(
        f"Protected authorization: {key}",
        prior[key] is False
    )


# ----------------------------------------------------------
# 3. Recover original association specifications
# ----------------------------------------------------------

configs = {}

for name in [
    "03_adjustment_covariate_contract.json",
    "05_adjusted_regression_contract.json",
    "07_separation_sensitivity_contract.json",
    "09_phase5_scientific_closure.json"
]:

    path = ASSOCIATION / "configs" / name

    register(path)

    configs[name] = json.loads(
        path.read_text()
    )

adjustment = configs[
    "03_adjustment_covariate_contract.json"
]

primary = configs[
    "05_adjusted_regression_contract.json"
]

sensitivity = configs[
    "07_separation_sensitivity_contract.json"
]

check(
    "Primary A02 preserved",
    primary["primary_model"] == "A02"
    and sensitivity["primary_model"] == "A02"
)

check(
    "Primary exposure preserved",
    primary["primary_exposure"] == EXPOSURE
)

check(
    "Primary outcome preserved",
    primary["primary_outcome"] == OUTCOME
)

check(
    "Automatic covariate removal prohibited",
    primary["automatic_covariate_removal"] is False
)

core = [
    name for name in adjustment["models"]["A02"]
    if name != "outer_fold"
]

extended = [
    name for name in adjustment["models"]["A03"]
    if name != "outer_fold"
]

supported_controls = [
    name for name in sensitivity["A05"]["controls"]
    if name != "outer_fold"
]

check(
    "A02 controls reconciled",
    primary["models"]["A02"]
    == adjustment["models"]["A02"]
)

check(
    "A03 controls reconciled",
    primary["models"]["A03"]
    == adjustment["models"]["A03"]
)

check(
    "Structural absence indicator preserved",
    ABSENT in core
)

check(
    "A04 original core adjustments",
    sensitivity["A04"]["controls"]
    == adjustment["models"]["A02"]
)

check(
    "A04 fixed regularization grid",
    sensitivity["A04"]["sensitivity_C"]
    == [0.1, 1.0, 10.0]
)

check(
    "A04 hyperparameter selection prohibited",
    sensitivity["A04"]["hyperparameter_selection"]
    is False
)

check(
    "A05 removes constant absence indicator only",
    supported_controls == [
        name for name in core
        if name != ABSENT
    ]
)


# ----------------------------------------------------------
# 4. Import original association utilities
# ----------------------------------------------------------

for name in [
    "dshc_adjusted_association.py",
    "dshc_unadjusted_association.py",
    "dshc_sensitivity_association.py"
]:

    register(
        ASSOCIATION / "scripts" / name
    )

sys.path.insert(
    0, str(ASSOCIATION / "scripts")
)

from dshc_adjusted_association import (
    fit_adjusted
)

from dshc_unadjusted_association import (
    fit_unadjusted
)

from dshc_sensitivity_association import (
    fit_penalized
)


# ----------------------------------------------------------
# 5. Synthetic-only association interface
# ----------------------------------------------------------

def fit_synthetic_association(
    frame,
    model_id,
    role,
    C=None,
    fold_indicators=False
):

    if role != "synthetic":

        raise PermissionError(
            "Empirical association fitting prohibited."
        )

    if model_id == "A01":

        return fit_unadjusted(
            frame[EXPOSURE],
            frame[OUTCOME]
        )

    if model_id == "A02":

        return fit_adjusted(
            frame,
            EXPOSURE,
            OUTCOME,
            core,
            fold_indicators=fold_indicators
        )

    if model_id == "A03":

        return fit_adjusted(
            frame,
            EXPOSURE,
            OUTCOME,
            extended,
            fold_indicators=fold_indicators
        )

    if model_id == "A04":

        if C not in [0.1, 1.0, 10.0]:
            raise ValueError("Unregistered regularization.")

        if fold_indicators:
            raise ValueError("Use registered foldwise sensitivity.")

        return fit_penalized(
            frame=frame,
            exposure=EXPOSURE,
            outcome=OUTCOME,
            controls=core,
            C=C
        )

    if model_id == "A05":

        supported = frame.loc[
            frame[ABSENT].eq(0)
        ].copy()

        return fit_adjusted(
            supported,
            EXPOSURE,
            OUTCOME,
            supported_controls,
            fold_indicators=fold_indicators
        )

    raise ValueError("Unknown association model.")


# ----------------------------------------------------------
# 6. Controlled synthetic association dataset
# ----------------------------------------------------------

rng = np.random.default_rng(2026)

rows = []

for fold in [1, 2, 3]:

    for i in range(80):

        record = {
            "outer_fold": fold,
            "leakage_group": f"synthetic_f{fold}_g{i // 4}",
            EXPOSURE: int(i % 2)
        }

        for column in extended:

            if column == "log_word_count":

                record[column] = float(
                    rng.uniform(1.5, 5.0)
                )

            elif column == "gold_child_cardinality":

                record[column] = int(
                    rng.integers(1, 5)
                )

            elif column == (
                "mean_gold_label_training_prevalence"
            ):

                record[column] = float(
                    rng.uniform(0.01, 0.80)
                )

            else:

                record[column] = int(
                    rng.integers(0, 2)
                )

        # Each predictor profile has both outcomes.
        # Add extra positive outcomes for exposed records.

        outcomes = [0, 1]

        if record[EXPOSURE] == 1:
            outcomes.append(1)

        for outcome in outcomes:

            rows.append({
                **record,
                OUTCOME: outcome,
                "requirementID":
                    f"synthetic_{len(rows):04d}"
            })

fixture = pd.DataFrame(rows)

check(
    "Unique synthetic requirement identities",
    fixture["requirementID"].is_unique
)

check(
    "All registered controls available",
    set(core + extended) <= set(fixture.columns)
)

check(
    "Three synthetic folds",
    set(fixture["outer_fold"]) == {1, 2, 3}
)


# ----------------------------------------------------------
# 7. Estimable synthetic association models
# ----------------------------------------------------------

profiles = []

for fold in [1, 2, 3]:

    frame = fixture.loc[
        fixture["outer_fold"].eq(fold)
    ].copy()

    for model_id in ["A01", "A02", "A03"]:

        fitted = fit_synthetic_association(
            frame,
            model_id,
            "synthetic"
        )

        check(
            f"Fold {fold}/{model_id}: estimable model",
            fitted["status"] == "ESTIMABLE"
        )

        check(
            f"Fold {fold}/{model_id}: finite adjusted effect",
            np.isfinite(
                fitted["risk_difference"]
            )
        )

        check(
            f"Fold {fold}/{model_id}: risk difference definition",
            np.isclose(
                fitted["risk_difference"],
                fitted["risk_present"]
                - fitted["risk_absent"]
            )
        )

        profiles.append({
            "outer_fold": fold,
            "model": model_id,
            "scenario": "ESTIMABLE",
            "records": len(frame),
            "C": np.nan,
            **fitted
        })


# ----------------------------------------------------------
# 8. Fold-indicator compatibility check
# ----------------------------------------------------------

pooled = fit_synthetic_association(
    fixture,
    "A02",
    "synthetic",
    fold_indicators=True
)

check(
    "Pooled adjustment with fold indicators estimable",
    pooled["status"] == "ESTIMABLE"
)

check(
    "Pooled design includes two fold indicators",
    pooled["design_columns"] == len(core) + 4
)


# ----------------------------------------------------------
# 9. Structural separation and sensitivity models
# ----------------------------------------------------------

separation_profiles = []

for fold in [1, 2, 3]:

    separated = fixture.loc[
        fixture["outer_fold"].eq(fold)
    ].copy()

    # Reproduce the structural development condition.

    separated.loc[
        separated[ABSENT].eq(1),
        OUTCOME
    ] = 1

    a02 = fit_synthetic_association(
        separated,
        "A02",
        "synthetic"
    )

    check(
        f"Fold {fold}: structural separation detected",
        a02["status"] == "QUASI_COMPLETE_SEPARATION"
    )

    check(
        f"Fold {fold}: primary effect remains undefined",
        np.isnan(a02["risk_difference"])
    )

    separation_profiles.append({
        "outer_fold": fold,
        "model": "A02",
        "scenario": "STRUCTURAL_SEPARATION",
        "records": len(separated),
        "C": np.nan,
        **a02
    })

    for C in [0.1, 1.0, 10.0]:

        a04 = fit_synthetic_association(
            separated,
            "A04",
            "synthetic",
            C=C
        )

        check(
            f"Fold {fold}/A04/C={C}: permitted sensitivity",
            a04["status"] == "ESTIMABLE"
        )

        separation_profiles.append({
            "outer_fold": fold,
            "model": "A04",
            "scenario": "PENALIZED_SENSITIVITY",
            "records": len(separated),
            "C": C,
            **a04
        })

    a05 = fit_synthetic_association(
        separated,
        "A05",
        "synthetic"
    )

    supported = separated.loc[
        separated[ABSENT].eq(0)
    ]

    check(
        f"Fold {fold}/A05: supported subset estimable",
        a05["status"] == "ESTIMABLE"
    )

    check(
        f"Fold {fold}/A05: population explicitly restricted",
        len(supported) < len(separated)
    )

    separation_profiles.append({
        "outer_fold": fold,
        "model": "A05",
        "scenario": "SUPPORTED_LABEL_SENSITIVITY",
        "records": len(supported),
        "C": np.nan,
        **a05
    })


# ----------------------------------------------------------
# 10. Explicit infeasibility tests
# ----------------------------------------------------------

sample = fixture.loc[
    fixture["outer_fold"].eq(1)
].copy()

complete = sample.copy()
complete[OUTCOME] = complete[EXPOSURE]

constant = sample.copy()
constant[core[0]] = 0

rank_deficient = sample.copy()
rank_deficient[core[0]] = rank_deficient[EXPOSURE]

single_class = sample.copy()
single_class[OUTCOME] = 1

failure_cases = {
    "complete_separation": (
        complete,
        "COMPLETE_SEPARATION"
    ),
    "constant_predictor": (
        constant,
        "CONSTANT_PREDICTOR"
    ),
    "rank_deficiency": (
        rank_deficient,
        "RANK_DEFICIENT"
    ),
    "single_class_outcome": (
        single_class,
        "SINGLE_CLASS_OUTCOME"
    )
}

failure_profiles = []

for scenario, (frame, expected) in failure_cases.items():

    result = fit_synthetic_association(
        frame,
        "A02",
        "synthetic"
    )

    check(
        f"Primary infeasibility: {scenario}",
        result["status"] == expected
    )

    check(
        f"{scenario}: no substitute estimate",
        np.isnan(result["risk_difference"])
    )

    failure_profiles.append({
        "scenario": scenario,
        "expected": expected,
        "observed": result["status"]
    })

zero_cell = fit_synthetic_association(
    complete,
    "A01",
    "synthetic"
)

check(
    "A01 zero-cell infeasibility retained",
    zero_cell["status"] == "INFEASIBLE_ZERO_CELL"
)

failure_profiles.append({
    "scenario": "A01_zero_cell",
    "expected": "INFEASIBLE_ZERO_CELL",
    "observed": zero_cell["status"]
})


# ----------------------------------------------------------
# 11. Unauthorized fitting guards
# ----------------------------------------------------------

for role in [
    "development_oof",
    "calibration",
    "test",
    "outer_test"
]:

    blocked = False

    try:

        fit_synthetic_association(
            sample, "A02", role
        )

    except PermissionError:

        blocked = True

    check(
        f"Association fitting rejects {role}",
        blocked
    )


# ----------------------------------------------------------
# 12. Artifact preservation
# ----------------------------------------------------------

for path, expected in frozen_hashes.items():

    check(
        f"Frozen artifact preserved: {path.name}",
        sha256(path) == expected
    )

for source, expected in SOURCES.items():

    check(
        f"Inherited artifact preserved: {source}",
        sha256(ROOT / source) == expected
    )


# ----------------------------------------------------------
# 13. Save integration evidence
# ----------------------------------------------------------

save_csv(
    TABLES / "07_synthetic_estimable_associations.csv",
    profiles
)

save_csv(
    TABLES / "07_synthetic_separation_sensitivity.csv",
    separation_profiles
)

save_csv(
    TABLES / "07_association_infeasibility_cases.csv",
    failure_profiles
)

save_csv(
    TABLES / "07_validation_checks.csv",
    CHECKS
)

save_json(
    CONFIG / "07_independent_association_contract.json",
    {
        "research_name": "DSHC",
        "primary_hypothesis": "H1",
        "primary_model": "A02",
        "primary_exposure": EXPOSURE,
        "primary_outcome": OUTCOME,

        "core_adjustment_covariates": core,
        "extended_adjustment_covariates": extended,
        "supported_population_covariates":
            supported_controls,

        "primary_model_penalized": False,
        "automatic_covariate_removal": False,
        "separation_policy": "Report unavailable",
        "undefined_primary_effect_replaced": False,

        "A04_C_grid": [0.1, 1.0, 10.0],
        "A04_role": "EXPLORATORY",
        "A05_role": "EXPLORATORY",
        "A05_population_changed": True,

        "fold_indicator_compatibility_validated": True,
        "final_inference_aggregation_reconciliation_pending": True,
        "synthetic_association_validated": True,
        "synthetic_separation_validated": True,

        "additional_training_authorized": False,
        "independent_prediction_authorized": False,
        "reserved_calibration_access_authorized": False,
        "outer_test_access_authorized": False,
        "formal_hypothesis_testing_authorized": False,
        "hypotheses_tested": False,

        "source_artifacts": SOURCES
    }
)

save_json(
    VALIDATED /
    "07_independent_association_manifest.json",
    {
        "status": "COMPLETED",
        "frozen_artifacts_verified": 422,
        "synthetic_records": len(fixture),
        "estimable_model_profiles": len(profiles),
        "separation_sensitive_profiles":
            len(separation_profiles),
        "failure_cases": len(failure_profiles),
        "validation_checks": len(CHECKS),
        "failed_validation_checks": 0,
        "input_artifacts": SOURCES,
        "artifacts": [
            {
                "path": relative(path),
                "sha256": sha256(path)
            }
            for path in SAVED
        ],
        "empirical_association_fitting_performed": False,
        "reserved_data_loaded": False
    }
)


# ----------------------------------------------------------
# 14. Compact final summary
# ----------------------------------------------------------

print("\n" + "=" * 72)
print("07 | FINAL ASSOCIATION INTEGRATION SUMMARY")
print("=" * 72)

print("Frozen artifacts verified    : 422")
print(f"Synthetic association records: {len(fixture)}")
print(f"A02 core covariates           : {len(core)}")
print(f"A03 extended covariates       : {len(extended)}")
print(f"Estimable model profiles      : {len(profiles)}")
print(
    "Separation sensitivity models:",
    len(separation_profiles)
)
print(f"Infeasibility cases validated : {len(failure_profiles)}")
print(f"Validation checks            : {len(CHECKS)}")
print("Failed validation checks     : 0")

print("\nRESEARCH STATUS")
print("Original A01-A05 utilities    : REUSED")
print("Primary A02 specification     : PRESERVED")
print("Structural separation         : SYNTHETIC VALIDATED")
print("Undefined primary estimates   : PRESERVED")
print("Penalized sensitivity         : SYNTHETIC VALIDATED")
print("Supported-label sensitivity   : SYNTHETIC VALIDATED")
print("Empirical association fitting : NOT PERFORMED")
print("Primary hypothesis H1         : UNTESTED")
print("Formal hypothesis testing     : BLOCKED")
print("Reserved calibration access   : BLOCKED")
print("Outer test access             : BLOCKED")
print("Frozen artifacts modified     : NO")

print("\n" + "=" * 72)
print("07 | ASSOCIATION INTEGRATION COMPLETED")
print("=" * 72)
