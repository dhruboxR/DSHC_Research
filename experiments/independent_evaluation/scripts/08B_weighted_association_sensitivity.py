from pathlib import Path
import argparse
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

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

CONFIG = WORK / "configs"
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"

SEED = 2026
SYNTHETIC_REPLICATES = 100
FINAL_REPLICATES = 10000

RELEASE_HASH = (
    "a109f60d8e1aec0cf51440acf0724379"
    "ab0724a81796bf8dbb37790d8d81511b"
)

CHECKS = []
SAVED = []


# ----------------------------------------------------------
# 1. General utilities
# ----------------------------------------------------------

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
        path.read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(path.read_text())


def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=2, allow_nan=False)
        + "\n"
    )

    SAVED.append(path)


def save_csv(path, frame):

    frame.to_csv(path, index=False)
    SAVED.append(path)


def load_module(name, path):

    sys.path.insert(0, str(path.parent))

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module


def component_weights(frame):

    sizes = frame.groupby(
        ["outer_fold", "component"]
    )["component"].transform("size")

    return 1.0 / sizes.to_numpy(dtype=float)


# ----------------------------------------------------------
# 2. Verify frozen and inherited artifacts
# ----------------------------------------------------------

def verify_frozen():

    manifest_path = (
        FREEZE / "DSHC_v1_release_manifest.json"
    )

    check(
        "Frozen release manifest",
        sha256(manifest_path) == RELEASE_HASH
    )

    inventory = read_json(
        manifest_path
    )["artifacts"]

    check(
        "Frozen inventory size",
        len(inventory) == 422
    )

    for item in inventory:

        path = FREEZE / item["path"]

        check(
            f"Frozen checksum: {item['path']}",
            path.is_file()
            and sha256(path) == item["sha256"]
        )

    return inventory


def verify_manifest(path):

    manifest = read_json(path)

    artifacts = manifest["exported_artifacts"]

    for item in artifacts:

        artifact = ROOT / item["path"]

        check(
            f"Inherited checksum: {item['path']}",
            artifact.is_file()
            and sha256(artifact) == item["sha256"]
        )

    return len(artifacts)


# ----------------------------------------------------------
# 3. Weighted A02 association implementation
# ----------------------------------------------------------

def fit_weighted_adjusted(
    frame,
    exposure,
    outcome,
    controls,
    weights,
    association,
    fold_indicators=True
):

    design = association.build_design(
        frame,
        exposure,
        controls,
        fold_indicators
    )

    x = design.to_numpy(dtype=float)
    y = frame[outcome].to_numpy()

    w = np.asarray(weights, dtype=float)

    result = {
        "status": "NOT_ESTIMATED",
        "risk_difference": np.nan,
        "risk_present": np.nan,
        "risk_absent": np.nan,
        "adjusted_odds_ratio": np.nan,
        "coefficient": np.nan
    }

    if len(x) == 0:
        raise ValueError("Empty association population")

    if w.shape != (len(x),):
        raise ValueError("Weight shape mismatch")

    if (
        not np.isfinite(w).all()
        or np.any(w <= 0)
    ):
        raise ValueError("Invalid association weights")

    if not np.isfinite(x).all():
        raise ValueError("Nonfinite design matrix")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Nonbinary outcome")

    if not np.isin(x[:, 0], [0, 1]).all():
        raise ValueError("Nonbinary exposure")

    if len(np.unique(y)) != 2:

        result["status"] = "SINGLE_CLASS_OUTCOME"

        return result

    # Normalize weights for numerical conditioning.
    # Relative component contributions stay unchanged.

    w = w / w.mean()

    mean = np.average(
        x,
        axis=0,
        weights=w
    )

    variance = np.average(
        (x - mean) ** 2,
        axis=0,
        weights=w
    )

    std = np.sqrt(variance)

    if np.any(np.ptp(x, axis=0) == 0):

        result["status"] = "CONSTANT_PREDICTOR"

        return result

    if np.any(std == 0):

        result["status"] = "CONSTANT_PREDICTOR"

        return result

    z = (x - mean) / std

    augmented = np.column_stack([
        np.ones(len(z)),
        z
    ])

    rank = np.linalg.matrix_rank(augmented)

    result["design_columns"] = augmented.shape[1]
    result["matrix_rank"] = int(rank)

    if rank < augmented.shape[1]:

        result["status"] = "RANK_DEFICIENT"

        return result

    # Positive weights do not resolve structural
    # separation. Reuse the original detection utility.

    separation = association.detect_separation(
        augmented,
        y
    )

    result["separation"] = separation

    if separation != "NO_SEPARATION":

        result["status"] = separation

        return result

    model = LogisticRegression(
        C=np.inf,
        solver="lbfgs",
        max_iter=2000,
        tol=1e-10,
        fit_intercept=True
    )

    with warnings.catch_warnings(record=True) as captured:

        warnings.simplefilter("always")

        model.fit(
            z,
            y,
            sample_weight=w
        )

    if any(
        issubclass(
            item.category,
            ConvergenceWarning
        )
        for item in captured
    ):

        result["status"] = "NONCONVERGENCE"

        return result

    if (
        not np.isfinite(model.coef_).all()
        or not np.isfinite(model.intercept_).all()
    ):

        result["status"] = "NONFINITE_COEFFICIENTS"

        return result

    present = x.copy()
    absent = x.copy()

    present[:, 0] = 1
    absent[:, 0] = 0

    p1 = model.predict_proba(
        (present - mean) / std
    )[:, 1]

    p0 = model.predict_proba(
        (absent - mean) / std
    )[:, 1]

    if (
        not np.isfinite(p1).all()
        or not np.isfinite(p0).all()
    ):

        result["status"] = "NONFINITE_PROBABILITIES"

        return result

    coefficient = float(
        model.coef_[0, 0] / std[0]
    )

    if not np.isfinite(coefficient):

        result["status"] = "NONFINITE_COEFFICIENT"

        return result

    with np.errstate(over="ignore"):

        odds_ratio = float(np.exp(coefficient))

    result.update({
        "status": "ESTIMABLE",

        "risk_present": float(
            np.average(p1, weights=w)
        ),

        "risk_absent": float(
            np.average(p0, weights=w)
        ),

        "risk_difference": float(
            np.average(p1 - p0, weights=w)
        ),

        "adjusted_odds_ratio": odds_ratio,

        "coefficient": coefficient,

        "iterations": int(model.n_iter_[0])
    })

    return result


# ----------------------------------------------------------
# 4. Main synthetic validation
# ----------------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--approve-protocol",
        action="store_true"
    )

    args = parser.parse_args()

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
    print("08B | WEIGHTED ASSOCIATION AND SENSITIVITY APPROVAL")
    print("=" * 72)

    for directory in [CONFIG, TABLES, VALIDATED]:
        directory.mkdir(parents=True, exist_ok=True)

    inventory = verify_frozen()

    inherited_count = verify_manifest(
        VALIDATED /
        "08A_equal_component_decision_manifest.json"
    )

    contract07 = read_json(
        CONFIG /
        "07_independent_association_contract.json"
    )

    contract08A = read_json(
        CONFIG /
        "08A_equal_component_decision_contract.json"
    )

    check(
        "Original primary A02 model preserved",
        contract07["primary_model"] == "A02"
        and contract07["primary_model_penalized"] is False
        and contract07["automatic_covariate_removal"] is False
    )

    check(
        "Primary requirement weighting preserved",
        contract08A["primary_weighting"] == "REQUIREMENT"
    )

    check(
        "Weighted selective convention recovered",
        contract08A["weighted_H3"]["coverage_budget"]
        == "ORIGINAL_REQUIREMENT_COUNT"
    )

    source_path = (
        ROOT /
        "experiments/defect_error_association/scripts/"
        "dshc_adjusted_association.py"
    )

    source_key = str(
        source_path.relative_to(ROOT)
    )

    check(
        "Original A02 utility checksum",
        sha256(source_path)
        == contract07["source_artifacts"][source_key]
    )

    association = load_module(
        "dshc_adjusted_association",
        source_path
    )

    statistical_path, = FREEZE.rglob(
        "dshc_statistical_inference.py"
    )

    statistical = load_module(
        "dshc_statistical_inference",
        statistical_path
    )

    exposure = contract07["primary_exposure"]
    outcome = contract07["primary_outcome"]

    controls = contract07[
        "core_adjustment_covariates"
    ]

    check(
        "Four registered A02 controls",
        len(controls) == 4
    )

    # ------------------------------------------------------
    # 5. Synthetic association population
    # ------------------------------------------------------

    rng = np.random.default_rng(SEED)

    rows = []

    for fold in [1, 2, 3]:

        for component, size in enumerate(
            [6, 10, 14, 18, 22],
            start=1
        ):

            for record in range(size):

                rows.append({
                    "outer_fold": fold,

                    "component":
                        f"{fold}_{component}",

                    "requirementID":
                        f"{fold}_{component}_{record}"
                })

    frame = pd.DataFrame(rows)

    n = len(frame)

    frame[exposure] = rng.integers(
        0, 2, n
    )

    frame["log_word_count"] = rng.normal(
        3.0, 0.5, n
    )

    frame["gold_child_cardinality"] = rng.integers(
        1, 4, n
    )

    frame["mean_gold_label_training_prevalence"] = (
        rng.uniform(0.01, 0.30, n)
    )

    frame["any_training_absent_gold_label"] = (
        rng.binomial(1, 0.15, n)
    )

    linear = (
        -0.7
        + 0.8 * frame[exposure]
        + 0.2 * frame["log_word_count"]
        + 0.15 * frame["gold_child_cardinality"]
        - frame["mean_gold_label_training_prevalence"]
        + 0.3 * frame["any_training_absent_gold_label"]
        + 0.1 * (frame["outer_fold"] - 1)
    )

    frame[outcome] = rng.binomial(
        1,
        expit(linear)
    )

    w = component_weights(frame)

    frame["component_weight"] = w

    component_profile = frame.groupby(
        ["outer_fold", "component"],
        as_index=False
    ).agg(
        records=("requirementID", "size"),
        total_weight=("component_weight", "sum")
    )

    check(
        "Equal component mass",
        np.allclose(
            component_profile["total_weight"],
            1.0
        )
    )

    # ------------------------------------------------------
    # 6. Reproduce original A02 with unit weights
    # ------------------------------------------------------

    original = association.fit_adjusted(
        frame,
        exposure,
        outcome,
        controls,
        fold_indicators=True
    )

    uniform = fit_weighted_adjusted(
        frame,
        exposure,
        outcome,
        controls,
        np.ones(n),
        association
    )

    check(
        "Original A02 estimable",
        original["status"] == "ESTIMABLE"
    )

    check(
        "Uniform weighted A02 estimable",
        uniform["status"] == "ESTIMABLE"
    )

    for field in [
        "risk_difference",
        "risk_present",
        "risk_absent",
        "coefficient",
        "adjusted_odds_ratio"
    ]:

        check(
            f"Uniform-weight reproduction: {field}",
            np.isclose(
                original[field],
                uniform[field],
                atol=1e-7,
                rtol=1e-6
            )
        )

    weighted = fit_weighted_adjusted(
        frame,
        exposure,
        outcome,
        controls,
        w,
        association
    )

    check(
        "Equal-component A02 estimable",
        weighted["status"] == "ESTIMABLE"
    )

    check(
        "Weighted adjusted risk difference range",
        -1 <= weighted["risk_difference"] <= 1
    )

    # ------------------------------------------------------
    # 7. Component duplication invariance
    # ------------------------------------------------------

    duplicate = frame.loc[
        frame["component"] == frame["component"].iloc[0]
    ].copy()

    expanded = pd.concat(
        [frame, duplicate],
        ignore_index=True
    )

    expanded_result = fit_weighted_adjusted(
        expanded,
        exposure,
        outcome,
        controls,
        component_weights(expanded),
        association
    )

    check(
        "Duplicated component refit estimable",
        expanded_result["status"] == "ESTIMABLE"
    )

    check(
        "Equal-component duplication invariance",
        np.isclose(
            weighted["risk_difference"],
            expanded_result["risk_difference"],
            atol=1e-6,
            rtol=1e-6
        )
    )

    # ------------------------------------------------------
    # 8. Undefined association handling
    # ------------------------------------------------------

    failure_profiles = []

    cases = []

    separated = frame.copy()
    separated[outcome] = separated[exposure]

    cases.append((
        "COMPLETE_SEPARATION",
        separated,
        "COMPLETE_SEPARATION"
    ))

    constant = frame.copy()
    constant[controls[0]] = 1.0

    cases.append((
        "CONSTANT_PREDICTOR",
        constant,
        "CONSTANT_PREDICTOR"
    ))

    deficient = frame.copy()
    deficient[controls[1]] = deficient[controls[0]]

    cases.append((
        "RANK_DEFICIENT",
        deficient,
        "RANK_DEFICIENT"
    ))

    single_class = frame.copy()
    single_class[outcome] = 1

    cases.append((
        "SINGLE_CLASS_OUTCOME",
        single_class,
        "SINGLE_CLASS_OUTCOME"
    ))

    for case, synthetic, expected in cases:

        result = fit_weighted_adjusted(
            synthetic,
            exposure,
            outcome,
            controls,
            w,
            association
        )

        check(
            f"Undefined association handling: {case}",
            result["status"] == expected
            and np.isnan(result["risk_difference"])
        )

        failure_profiles.append({
            "case": case,
            **result
        })

    # ------------------------------------------------------
    # 9. Weighted paired cluster bootstrap
    # ------------------------------------------------------

    groups = frame["component"].to_numpy()

    strata = frame["outer_fold"].to_numpy()

    def statistic(indices):

        indices = np.asarray(indices, dtype=int)

        sampled = frame.iloc[
            indices
        ].reset_index(drop=True)

        # Preserve the original component weights.
        # Repeated sampled components contribute
        # repeated units of component mass.

        sampled_weights = w[indices]

        result = fit_weighted_adjusted(
            sampled,
            exposure,
            outcome,
            controls,
            sampled_weights,
            association
        )

        if result["status"] != "ESTIMABLE":
            return np.nan

        return result["risk_difference"]

    bootstrap_rows = []
    bootstrap_values = []

    for confidence in [
        0.95,
        1 - 0.05 / 3
    ]:

        summary, values = (
            statistical.paired_cluster_bootstrap(
                groups,
                strata,
                statistic,
                n_bootstrap=SYNTHETIC_REPLICATES,
                confidence=confidence,
                seed=SEED,
                minimum_valid_fraction=0.95
            )
        )

        check(
            f"Weighted H1 interval: {confidence}",
            summary["interval_available"]
        )

        check(
            f"Weighted H1 replicate count: {confidence}",
            len(values) == summary["valid_replicates"]
        )

        check(
            f"Weighted H1 point estimate: {confidence}",
            np.isclose(
                summary["point_estimate"],
                weighted["risk_difference"]
            )
        )

        bootstrap_values.append(values)

        bootstrap_rows.append({
            "hypothesis": "H1",
            "weighting": "EQUAL_COMPONENT",
            "confidence": confidence,
            **summary
        })

    check(
        "Same bootstrap realizations across confidence levels",
        np.array_equal(
            bootstrap_values[0],
            bootstrap_values[1]
        )
    )

    check(
        "Bonferroni interval contains ordinary interval",
        bootstrap_rows[1]["ci_lower"]
        <= bootstrap_rows[0]["ci_lower"]
        and bootstrap_rows[1]["ci_upper"]
        >= bootstrap_rows[0]["ci_upper"]
    )

    # ------------------------------------------------------
    # 10. Save results and approval contract
    # ------------------------------------------------------

    profiles = pd.DataFrame([
        {
            "model": "A02_ORIGINAL",
            "weighting": "REQUIREMENT",
            **original
        },
        {
            "model": "A02_UNIT_WEIGHT",
            "weighting": "REQUIREMENT",
            **uniform
        },
        {
            "model": "A02_EQUAL_COMPONENT",
            "weighting": "EQUAL_COMPONENT",
            **weighted
        }
    ])

    save_csv(
        TABLES /
        "08B_synthetic_weighted_association.csv",
        profiles
    )

    save_csv(
        TABLES /
        "08B_synthetic_component_profiles.csv",
        component_profile
    )

    save_csv(
        TABLES /
        "08B_synthetic_association_infeasibility.csv",
        pd.DataFrame(failure_profiles)
    )

    save_csv(
        TABLES /
        "08B_synthetic_weighted_bootstrap.csv",
        pd.DataFrame(bootstrap_rows)
    )

    contract = {
        "research_name": "DSHC",
        "phase": 9,
        "script": "08B",

        "sensitivity_id": "SA06",

        "primary_weighting": "REQUIREMENT",

        "secondary_weighting": "EQUAL_COMPONENT",

        "weighted_H1": {
            "model": "A02",
            "exposure": exposure,
            "outcome": outcome,
            "controls": controls,
            "fold_indicators": True,
            "penalized": False,
            "weighted_model_fitting": True,
            "weighted_marginal_standardization": True,
            "refit_each_bootstrap_replicate": True,
            "automatic_covariate_removal": False,
            "separation_policy": "UNDEFINED",
            "synthetic_validation": True
        },

        "weighted_H2": {
            "metrics": [
                "average_precision",
                "auroc",
                "brier"
            ],
            "synthetic_validation": True
        },

        "weighted_H3": {
            "coverage_budget":
                "ORIGINAL_REQUIREMENT_COUNT",

            "risk":
                "COMPONENT_WEIGHTED_RETAINED_LOSS",

            "weighted_coverage_reported_separately":
                True,

            "synthetic_validation": True
        },

        "bootstrap_component_occurrence_weights":
            "PRESERVE_ORIGINAL_WEIGHTS",

        "registered_final_replicates":
            FINAL_REPLICATES,

        "minimum_valid_replicate_fraction": 0.95,

        "sensitivity_convention_approved":
            bool(args.approve_protocol),

        "approval_method":
            "EXPLICIT_CLI_APPROVAL"
            if args.approve_protocol
            else "PENDING",

        "original_A02_source_sha256":
            sha256(source_path),

        "primary_specifications_modified": False,

        "empirical_association_fitted": False,

        "primary_hypotheses_tested": False,

        "formal_hypothesis_testing_authorized": False,

        "independent_prediction_authorized": False,

        "reserved_calibration_access_authorized": False,

        "outer_test_access_authorized": False,

        "frozen_artifacts_modified": False
    }

    save_json(
        CONFIG /
        "08B_weighted_association_sensitivity_contract.json",
        contract
    )

    # ------------------------------------------------------
    # 11. Final integrity
    # ------------------------------------------------------

    for item in inventory:

        check(
            f"Final frozen checksum: {item['path']}",
            sha256(FREEZE / item["path"])
            == item["sha256"]
        )

    check(
        "Final frozen release manifest",
        sha256(
            FREEZE / "DSHC_v1_release_manifest.json"
        ) == RELEASE_HASH
    )

    save_csv(
        VALIDATED /
        "08B_weighted_association_validation_checks.csv",
        pd.DataFrame(CHECKS)
    )

    manifest = {
        "phase": 9,
        "script": "08B",
        "validation_checks": len(CHECKS),
        "failed_checks": 0,
        "frozen_artifacts_verified": len(inventory),

        "exported_artifacts": [
            {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256(path)
            }
            for path in SAVED
        ],

        "empirical_evaluation_performed": False,

        "sensitivity_convention_approved":
            bool(args.approve_protocol)
    }

    save_json(
        VALIDATED /
        "08B_weighted_association_manifest.json",
        manifest
    )

    # ------------------------------------------------------
    # 12. Final summary
    # ------------------------------------------------------

    print("\n" + "=" * 72)
    print("08B | FINAL WEIGHTED ASSOCIATION SUMMARY")
    print("=" * 72)

    print(
        f"Frozen artifacts verified    : {len(inventory)}"
    )

    print(
        f"Inherited artifacts verified : {inherited_count}"
    )

    print(
        f"Synthetic records            : {n}"
    )

    print(
        f"Synthetic components         : {len(component_profile)}"
    )

    print(
        f"Error handling cases         : {len(failure_profiles)}"
    )

    print(
        f"Bootstrap replicates/interval: {SYNTHETIC_REPLICATES}"
    )

    print(
        f"Validation checks            : {len(CHECKS)}"
    )

    print("Failed validation checks     : 0")

    print("\nSYNTHETIC ASSOCIATION RESULTS")

    print(
        profiles[[
            "model",
            "status",
            "risk_difference",
            "adjusted_odds_ratio"
        ]].to_string(index=False)
    )

    print("\nRESEARCH STATUS")

    approval = (
        "APPROVED"
        if args.approve_protocol
        else "PENDING APPROVAL"
    )

    statuses = [
        ("Weighted A02 regression", "SYNTHETIC VALIDATED"),
        ("Unit-weight A02 reproduction", "PASS"),
        ("Component duplication invariance", "PASS"),
        ("Weighted bootstrap refitting", "VALIDATED"),
        ("Structural separation handling", "VALIDATED"),
        ("SA06 sensitivity integration", "SYNTHETIC COMPLETED"),
        ("Sensitivity convention", approval),
        ("Primary requirement weighting", "PRESERVED"),
        ("Primary hypotheses H1/H2/H3", "UNTESTED"),
        ("Empirical inference", "NOT PERFORMED"),
        ("Formal hypothesis testing", "BLOCKED"),
        ("Reserved calibration access", "BLOCKED"),
        ("Outer test access", "BLOCKED"),
        ("Frozen artifacts modified", "NO")
    ]

    for name, status in statuses:

        print(f"{name:35s}: {status}")

    print("\n" + "=" * 72)
    print("08B | WEIGHTED ASSOCIATION COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
