import hashlib
import inspect
import json
import sys

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score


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

SEED = 2026
PRIMARY_REPLICATES = 10000

# Smaller budgets are used for synthetic integration tests.
SYNTHETIC_H1_REPLICATES = 100
SYNTHETIC_PAIRED_REPLICATES = 1000

CONFIDENCE = 0.95
ADJUSTED_CONFIDENCE = 1 - 0.05 / 3
MINIMUM_VALID_FRACTION = 0.95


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
        f"Source available: {path.name}",
        path.is_file()
    )

    SOURCES[relative(path)] = sha256(path)


def locate(name):

    matches = list(FROZEN.rglob(name))

    check(
        f"Unique frozen source: {name}",
        len(matches) == 1
    )

    register(matches[0])

    return matches[0]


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
print("08 | CLUSTER STATISTICAL INTEGRATION")
print("=" * 72)


# ----------------------------------------------------------
# 1. Frozen artifact integrity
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
# 2. Association integration contract
# ----------------------------------------------------------

contract_path = (
    CONFIG / "07_independent_association_contract.json"
)

manifest_path = (
    VALIDATED /
    "07_independent_association_manifest.json"
)

register(contract_path)
register(manifest_path)

association = json.loads(
    contract_path.read_text()
)

manifest = json.loads(
    manifest_path.read_text()
)

inventory = {
    item["path"]: item["sha256"]
    for item in manifest["artifacts"]
}

check(
    "Previous association contract checksum",
    inventory[relative(contract_path)]
    == sha256(contract_path)
)

check(
    "Synthetic association validation completed",
    association["synthetic_association_validated"]
)

check(
    "Primary A02 preserved",
    association["primary_model"] == "A02"
)

for key in [
    "additional_training_authorized",
    "independent_prediction_authorized",
    "reserved_calibration_access_authorized",
    "outer_test_access_authorized"
]:

    check(
        f"Protected authorization: {key}",
        association[key] is False
    )


# ----------------------------------------------------------
# 3. Verify registered statistical protocol
# ----------------------------------------------------------

specification = json.loads(
    locate(
        "11C_final_experimental_specification.json"
    ).read_text()
)

bootstrap_policy = specification[
    "bootstrap_policy"
]

check(
    "Registered bootstrap replicates",
    bootstrap_policy["replicates"] == PRIMARY_REPLICATES
)

check(
    "Registered bootstrap seed",
    bootstrap_policy["seed"] == SEED
)

check(
    "Registered valid replicate fraction",
    bootstrap_policy["minimum_valid_replicate_fraction"]
    == MINIMUM_VALID_FRACTION
)

check(
    "Paired leakage-component resampling",
    bootstrap_policy["resampling_unit"]
    == "leakage_group"
    and bootstrap_policy["stratification_variable"]
    == "outer_fold"
    and bootstrap_policy["same_resample_for_both_methods"]
)

check(
    "Nonlinear metric recomputation required",
    bootstrap_policy[
        "recompute_nonlinear_metrics_per_replicate"
    ]
)

check(
    "Association regression refitted per replicate",
    bootstrap_policy[
        "association_regression_refitted_per_bootstrap"
    ]
)


# ----------------------------------------------------------
# 4. Import original statistical utilities
# ----------------------------------------------------------

original_path = locate(
    "dshc_statistical_inference.py"
)

amended_path = locate(
    "dshc_statistical_inference_v2.py"
)

association_path = (
    ASSOCIATION / "scripts/"
    "dshc_association_inference.py"
)

adjusted_path = (
    ASSOCIATION / "scripts/"
    "dshc_adjusted_association.py"
)

register(association_path)
register(adjusted_path)

sys.path.insert(0, str(original_path.parent))
sys.path.insert(0, str(ASSOCIATION / "scripts"))

from dshc_association_inference import (
    prepare_clusters,
    draw_cluster_indices,
    bootstrap_scalar,
    adjusted_risk_difference
)

from dshc_statistical_inference_v2 import (
    paired_cluster_bootstrap,
    fixed_budget_risk,
    paired_fixed_budget_risk_difference
)

signature = inspect.signature(
    paired_cluster_bootstrap
)

print(
    "Frozen bootstrap interface:",
    signature
)


# ----------------------------------------------------------
# 5. Reconcile original bootstrap parameter names
# ----------------------------------------------------------

parameters = signature.parameters


def bootstrap_arguments(replicates, confidence):

    requested = [
        (
            ["replicates", "n_replicates", "n_bootstrap",
             "n_boot", "n_resamples"],
            replicates
        ),
        (
            ["seed", "random_seed", "random_state"],
            SEED
        ),
        (
            ["minimum_valid_fraction", "min_valid_fraction",
             "minimum_valid_replicate_fraction"],
            MINIMUM_VALID_FRACTION
        ),
        (
            ["confidence", "confidence_level", "ci_level"],
            confidence
        )
    ]

    arguments = {}

    for aliases, value in requested:

        matches = [
            name for name in aliases
            if name in parameters
        ]

        if len(matches) != 1:

            raise RuntimeError(
                "Frozen bootstrap parameter requires "
                f"reconciliation: {aliases}; "
                f"actual signature={signature}"
            )

        arguments[matches[0]] = value

    return arguments


ordinary_arguments = bootstrap_arguments(
    SYNTHETIC_PAIRED_REPLICATES,
    CONFIDENCE
)

adjusted_arguments = bootstrap_arguments(
    SYNTHETIC_PAIRED_REPLICATES,
    ADJUSTED_CONFIDENCE
)


# ----------------------------------------------------------
# 6. Normalize frozen result fields without changing values
# ----------------------------------------------------------

def extract_field(result, aliases):

    for name in aliases:

        if name in result:
            return result[name]

    raise RuntimeError(
        f"Unrecognized bootstrap result schema: "
        f"{list(result.keys())}; expected {aliases}"
    )


def normalize_result(result):

    if isinstance(result, tuple):

        if len(result) != 2:
            raise ValueError(
                "Unexpected bootstrap return structure"
            )

        result, bootstrap_values = result

        if not isinstance(result, dict):
            raise TypeError(
                "Invalid bootstrap summary"
            )

        if len(bootstrap_values) != result["valid_replicates"]:
            raise RuntimeError(
                "Bootstrap replicate count mismatch"
            )

    if not isinstance(result, dict):
        raise TypeError("Expected bootstrap summary dictionary")


    point = extract_field(
        result,
        [
            "point_estimate",
            "estimate",
            "point",
            "observed_statistic",
            "observed"
        ]
    )

    valid = extract_field(
        result,
        [
            "valid_replicates",
            "n_valid",
            "valid_bootstraps"
        ]
    )

    if "ci_lower" in result and "ci_upper" in result:

        lower = result["ci_lower"]
        upper = result["ci_upper"]

    elif "lower" in result and "upper" in result:

        lower = result["lower"]
        upper = result["upper"]

    else:

        interval = extract_field(
            result,
            [
                "confidence_interval",
                "ci",
                "interval"
            ]
        )

        lower, upper = interval

    return {
        "point_estimate":
            float(point) if point is not None else np.nan,
        "valid_replicates": int(valid),
        "ci_lower": float(lower),
        "ci_upper": float(upper)
    }


# ----------------------------------------------------------
# 7. Synthetic cluster population
# ----------------------------------------------------------

rng = np.random.default_rng(SEED)

exposure = association["primary_exposure"]
outcome = association["primary_outcome"]

controls = association[
    "core_adjustment_covariates"
]

rows = []

for fold in [1, 2, 3]:

    for profile in range(40):

        record = {
            "outer_fold": fold,
            "leakage_group": (
                f"synthetic_f{fold}_g{profile // 4}"
            ),
            exposure: int(profile % 2)
        }

        for control in controls:

            if control == "log_word_count":

                record[control] = float(
                    rng.uniform(1.5, 5.0)
                )

            elif control == "gold_child_cardinality":

                record[control] = int(
                    rng.integers(1, 5)
                )

            elif control == (
                "mean_gold_label_training_prevalence"
            ):

                record[control] = float(
                    rng.uniform(0.01, 0.80)
                )

            else:

                record[control] = int(
                    rng.integers(0, 2)
                )

        outcomes = [0, 1]

        if record[exposure] == 1:
            outcomes.append(1)

        for value in outcomes:

            rows.append({
                **record,
                outcome: value,
                "requirementID":
                    f"synthetic_{len(rows):04d}"
            })

fixture = pd.DataFrame(rows)

frame, clusters = prepare_clusters(
    fixture
)

check(
    "Synthetic evaluation identities unique",
    frame["requirementID"].is_unique
)

check(
    "Each component belongs to one outer fold",
    frame.groupby("leakage_group")[
        "outer_fold"
    ].nunique().eq(1).all()
)

check(
    "Thirty synthetic leakage components",
    frame["leakage_group"].nunique() == 30
)

sampled = draw_cluster_indices(
    clusters,
    np.random.default_rng(SEED)
)

reproduced = draw_cluster_indices(
    clusters,
    np.random.default_rng(SEED)
)

check(
    "Cluster resampling reproducible",
    np.array_equal(sampled, reproduced)
)

check(
    "Repeated component occurrences retained",
    len(np.unique(sampled)) < len(sampled)
)


# ----------------------------------------------------------
# 8. H1 synthetic adjusted association bootstrap
# ----------------------------------------------------------

def h1_statistic(sample):

    return adjusted_risk_difference(
        sample,
        exposure=exposure,
        outcome=outcome,
        controls=controls
    )


h1 = bootstrap_scalar(
    frame,
    h1_statistic,
    replicates=SYNTHETIC_H1_REPLICATES,
    seed=SEED,
    minimum_valid_fraction=MINIMUM_VALID_FRACTION,
    confidence=CONFIDENCE,
    adjusted_confidence=ADJUSTED_CONFIDENCE
)

check(
    "H1 synthetic adjusted bootstrap estimable",
    h1["status"] == "ESTIMABLE"
)

check(
    "H1 minimum valid replicate fraction",
    h1["valid_fraction"] >= MINIMUM_VALID_FRACTION
)

check(
    "H1 adjusted interval contains ordinary interval",
    h1["adjusted_ci_lower"] <= h1["ci_lower"]
    and h1["adjusted_ci_upper"] >= h1["ci_upper"]
)

# Controlled infeasible point estimate.

undefined = bootstrap_scalar(
    frame,
    lambda sample: np.nan,
    replicates=10,
    seed=SEED
)

check(
    "Infeasible H1 point estimate remains undefined",
    undefined["status"] == "POINT_ESTIMATE_INFEASIBLE"
    and undefined["valid_replicates"] == 0
)


# ----------------------------------------------------------
# 9. H2 paired average precision bootstrap
# ----------------------------------------------------------

y = frame[outcome].to_numpy(dtype=int)

groups = frame[
    "leakage_group"
].to_numpy(dtype=str)

strata = frame[
    "outer_fold"
].to_numpy(dtype=str)

ids = frame[
    "requirementID"
].to_numpy(dtype=str)

noise = rng.uniform(
    0.01, 0.99, len(frame)
)

e03 = noise.copy()

e04 = np.where(
    y == 1,
    0.75 + 0.25 * noise,
    0.25 * noise
)

# The following score construction is intentionally
# artificial and is designed to test the AP statistic.

def h2_statistic(indices):

    target = y[indices]

    if len(np.unique(target)) != 2:
        return np.nan

    return float(
        average_precision_score(
            target, e04[indices]
        )
        - average_precision_score(
            target, e03[indices]
        )
    )


h2_raw = paired_cluster_bootstrap(
    groups,
    strata,
    h2_statistic,
    **ordinary_arguments
)

h2_adjusted_raw = paired_cluster_bootstrap(
    groups,
    strata,
    h2_statistic,
    **adjusted_arguments
)

print(
    "Frozen bootstrap result fields:",
    list(h2_raw[0].keys())
)

h2 = normalize_result(h2_raw)

h2_adjusted = normalize_result(
    h2_adjusted_raw
)

expected_ap = (
    average_precision_score(y, e04)
    - average_precision_score(y, e03)
)

check(
    "H2 paired AP point estimate reproduced",
    np.isclose(
        h2["point_estimate"],
        expected_ap
    )
)

check(
    "H2 valid replicate fraction",
    h2["valid_replicates"]
    / SYNTHETIC_PAIRED_REPLICATES
    >= MINIMUM_VALID_FRACTION
)

check(
    "H2 same resampling under both confidence levels",
    h2["valid_replicates"]
    == h2_adjusted["valid_replicates"]
    and np.isclose(
        h2["point_estimate"],
        h2_adjusted["point_estimate"]
    )
)

check(
    "H2 adjusted interval contains ordinary interval",
    h2_adjusted["ci_lower"] <= h2["ci_lower"]
    and h2_adjusted["ci_upper"] >= h2["ci_upper"]
)


# ----------------------------------------------------------
# 10. H3 matched coverage bootstrap
# ----------------------------------------------------------

n = len(frame)

baseline_losses = np.full(
    n, 0.50
)

proposed_losses = np.full(
    n, 0.25
)

baseline_scores = rng.uniform(
    0.0, 1.0, n
)

proposed_scores = rng.uniform(
    0.0, 1.0, n
)

eligible = np.ones(
    n, dtype=bool
)

h3_inputs = {
    "baseline_losses": baseline_losses,
    "proposed_losses": proposed_losses,
    "baseline_scores": baseline_scores,
    "proposed_scores": proposed_scores,
    "baseline_eligible": eligible,
    "proposed_eligible": eligible.copy(),
    "ids": ids,
    "groups": groups,
    "strata": strata,
    "coverage": 0.8
}

h3 = normalize_result(
    paired_fixed_budget_risk_difference(
        **h3_inputs,
        **ordinary_arguments
    )
)

h3_adjusted = normalize_result(
    paired_fixed_budget_risk_difference(
        **h3_inputs,
        **adjusted_arguments
    )
)

check(
    "H3 controlled risk difference",
    np.isclose(
        h3["point_estimate"], 0.25
    )
)

check(
    "H3 valid replicate fraction",
    h3["valid_replicates"]
    / SYNTHETIC_PAIRED_REPLICATES
    >= MINIMUM_VALID_FRACTION
)

check(
    "H3 controlled ordinary confidence interval",
    np.isclose(h3["ci_lower"], 0.25)
    and np.isclose(h3["ci_upper"], 0.25)
)

check(
    "H3 controlled adjusted confidence interval",
    np.isclose(h3_adjusted["ci_lower"], 0.25)
    and np.isclose(h3_adjusted["ci_upper"], 0.25)
)


# ----------------------------------------------------------
# 11. Repeated component and infeasible coverage tests
# ----------------------------------------------------------

repeated_ids = np.array([
    "a", "a", "b", "b"
])

repeated_result = fixed_budget_risk(
    losses=np.array([0.1, 0.1, 0.3, 0.3]),
    scores=np.array([0.1, 0.1, 0.2, 0.2]),
    eligible=np.ones(4, dtype=bool),
    ids=repeated_ids,
    coverage=0.5
)

check(
    "Repeated bootstrap IDs permitted",
    repeated_result["feasible"]
    and repeated_result["requested_records"] == 2
    and np.isclose(
        repeated_result["risk"], 0.1
    )
)

infeasible = fixed_budget_risk(
    losses=np.array([
        0.2, np.nan, np.nan, np.nan
    ]),
    scores=np.array([
        0.1, np.nan, np.nan, np.nan
    ]),
    eligible=np.array([
        True, False, False, False
    ]),
    ids=["a", "b", "c", "d"],
    coverage=0.8
)

check(
    "Infeasible coverage remains undefined",
    not infeasible["feasible"]
    and np.isnan(infeasible["risk"])
)


# ----------------------------------------------------------
# 12. Save synthetic inference results
# ----------------------------------------------------------

profiles = [
    {
        "hypothesis": "H1",
        "estimand": "Adjusted risk difference",
        "point_estimate": h1["point_estimate"],
        "ci_lower": h1["ci_lower"],
        "ci_upper": h1["ci_upper"],
        "adjusted_ci_lower": h1["adjusted_ci_lower"],
        "adjusted_ci_upper": h1["adjusted_ci_upper"],
        "valid_replicates": h1["valid_replicates"],
        "requested_replicates": SYNTHETIC_H1_REPLICATES
    },
    {
        "hypothesis": "H2",
        "estimand": "AP(E04) - AP(E03)",
        **h2,
        "adjusted_ci_lower": h2_adjusted["ci_lower"],
        "adjusted_ci_upper": h2_adjusted["ci_upper"],
        "requested_replicates":
            SYNTHETIC_PAIRED_REPLICATES
    },
    {
        "hypothesis": "H3",
        "estimand": "Risk(S04) - Risk(S05)",
        **h3,
        "adjusted_ci_lower": h3_adjusted["ci_lower"],
        "adjusted_ci_upper": h3_adjusted["ci_upper"],
        "requested_replicates":
            SYNTHETIC_PAIRED_REPLICATES
    }
]

for row in profiles:

    row["undefined_replicates"] = (
        row["requested_replicates"]
        - row["valid_replicates"]
    )

    row["evaluation_role"] = "SYNTHETIC_ONLY"


# ----------------------------------------------------------
# 13. Artifact preservation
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
# 14. Save integration evidence
# ----------------------------------------------------------

save_csv(
    TABLES / "08_synthetic_primary_inference.csv",
    profiles
)

save_csv(
    TABLES / "08_validation_checks.csv",
    CHECKS
)

save_json(
    CONFIG / "08_statistical_inference_contract.json",
    {
        "research_name": "DSHC",
        "primary_hypotheses": ["H1", "H2", "H3"],
        "H1_model": "A02",
        "H1_fold_indicators": True,
        "H2_estimand": "AP(E04) - AP(E03)",
        "H3_estimand": "Risk(S04) - Risk(S05)",
        "H3_primary_coverage": 0.8,

        "active_statistical_module":
            "dshc_statistical_inference_v2.py",

        "registered_bootstrap_policy":
            bootstrap_policy,

        "final_bootstrap_replicates":
            PRIMARY_REPLICATES,

        "synthetic_H1_replicates":
            SYNTHETIC_H1_REPLICATES,

        "synthetic_paired_replicates":
            SYNTHETIC_PAIRED_REPLICATES,

        "conditional_prediction_uncertainty": True,
        "ordinary_confidence": CONFIDENCE,
        "adjusted_confidence": ADJUSTED_CONFIDENCE,
        "primary_hypotheses_adjusted": 3,
        "bootstrap_tail_fraction_as_p_value": False,

        "synthetic_primary_estimands_validated": True,
        "repeated_component_handling_validated": True,
        "undefined_coverage_handling_validated": True,
        "equal_component_weighting_pending": True,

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
    "08_cluster_statistical_integration_manifest.json",
    {
        "status": "COMPLETED",
        "frozen_artifacts_verified": 422,
        "synthetic_records": len(frame),
        "synthetic_components":
            frame["leakage_group"].nunique(),
        "primary_estimands_validated": len(profiles),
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
        "empirical_inference_performed": False,
        "reserved_data_loaded": False
    }
)


# ----------------------------------------------------------
# 15. Compact final summary
# ----------------------------------------------------------

print("\n" + "=" * 72)
print("08 | FINAL STATISTICAL INTEGRATION SUMMARY")
print("=" * 72)

print("Frozen artifacts verified    : 422")
print(f"Synthetic records            : {len(frame)}")
print("Synthetic leakage components : 30")
print("Primary estimands validated  : 3/3")
print(
    "Final registered replicates  :",
    PRIMARY_REPLICATES
)
print(f"Validation checks            : {len(CHECKS)}")
print("Failed validation checks     : 0")

print("\nSYNTHETIC INFERENCE VALIDATION")

print(
    pd.DataFrame(profiles)[[
        "hypothesis",
        "point_estimate",
        "valid_replicates",
        "requested_replicates",
        "undefined_replicates"
    ]].round(6).to_string(index=False)
)

print("\nRESEARCH STATUS")
print("Original bootstrap utilities  : REUSED")
print("Paired cluster resampling     : VALIDATED")
print("H1 adjusted bootstrap         : SYNTHETIC VALIDATED")
print("H2 paired AP bootstrap        : SYNTHETIC VALIDATED")
print("H3 matched coverage bootstrap : SYNTHETIC VALIDATED")
print("Bonferroni intervals          : VALIDATED")
print("Equal-component weighting     : PENDING")
print("Empirical statistical inference: NOT PERFORMED")
print("Primary hypotheses H1/H2/H3   : UNTESTED")
print("Reserved calibration access   : BLOCKED")
print("Outer test access             : BLOCKED")
print("Frozen artifacts modified     : NO")

print("\n" + "=" * 72)
print("08 | STATISTICAL INTEGRATION COMPLETED")
print("=" * 72)
