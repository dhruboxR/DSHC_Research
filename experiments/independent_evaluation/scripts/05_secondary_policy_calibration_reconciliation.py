import ast
import hashlib
import json
import sys

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path.cwd()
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
print("05 | SECONDARY POLICY AND CALIBRATION RECONCILIATION")
print("=" * 72)


# ----------------------------------------------------------
# 1. Frozen integrity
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

release = json.loads(release_path.read_text())

check(
    "Frozen inventory count",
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
# 2. Recover previous integration contracts
# ----------------------------------------------------------

integration_path = (
    CONFIG / "04A_integrated_selective_policy_contract.json"
)

manifest_path = (
    VALIDATED /
    "04A_integrated_selective_policy_manifest.json"
)

approval_path = (
    CONFIG /
    "01B_practical_effect_calibration_contract.json"
)

for path in [
    integration_path,
    manifest_path,
    approval_path
]:

    register(path)

integration = json.loads(
    integration_path.read_text()
)

manifest = json.loads(
    manifest_path.read_text()
)

approval = json.loads(
    approval_path.read_text()
)

matches = [
    item for item in manifest["artifacts"]
    if item["path"] == relative(integration_path)
]

check(
    "Previous selective contract verified",
    len(matches) == 1
    and matches[0]["sha256"]
    == sha256(integration_path)
)

check(
    "Integrated selective policy validated",
    integration["candidate_derived_eligibility_validated"]
    and integration["matched_coverage_validated"]
)

check(
    "Scientific approval retained",
    approval["researcher_explicit_approval"]
)

for contract in [integration, approval]:

    for key in [
        "additional_training_authorized",
        "independent_prediction_authorized",
        "reserved_calibration_access_authorized",
        "outer_test_access_authorized"
    ]:

        check(
            f"Protected authorization: {key}",
            contract[key] is False
        )


# ----------------------------------------------------------
# 3. Recover frozen selective protocols
# ----------------------------------------------------------

protocols = {}

for name in [
    "08_selective_comparison_policy.json",
    "08_selective_prediction_policy.json",
    "09_selective_inference_policy.json",
    "10_matched_comparison_policy.json",
    "10_experimental_outcome_policy.json",
    "11C_final_experimental_specification.json"
]:

    protocols[name] = json.loads(
        locate(name).read_text()
    )

comparison = protocols[
    "08_selective_comparison_policy.json"
]

prediction = protocols[
    "08_selective_prediction_policy.json"
]

inference = protocols[
    "09_selective_inference_policy.json"
]

matched = protocols[
    "10_matched_comparison_policy.json"
]

specification = protocols[
    "11C_final_experimental_specification.json"
]

check(
    "Primary policy comparison",
    inference["primary_comparison"] == [
        "S04", "S05"
    ]
)

check(
    "Primary coverage preserved",
    specification["primary_coverage"] == 0.8
)

expected_comparisons = {
    "defect_effect_without_backoff": ["S02", "S03"],
    "defect_effect_with_backoff": ["S04", "S05"],
    "backoff_effect_with_defect_information":
        ["S03", "S05"],
    "backoff_effect_without_defect_information":
        ["S02", "S04"]
}

comparison_rows = []

for name, expected in expected_comparisons.items():

    check(
        f"Registered comparison: {name}",
        comparison[name] == expected
    )

    comparison_rows.append({
        "comparison": name,
        "reference": expected[0],
        "comparison_policy": expected[1],
        "role": (
            "PRIMARY"
            if expected == ["S04", "S05"]
            else "SECONDARY"
        )
    })

comparison_rows.extend([
    {
        "comparison": "conventional_FINE_only_ablation",
        "reference": "AR01_FINE_ONLY",
        "comparison_policy": "S04",
        "role": "SECONDARY"
    },
    {
        "comparison": "defect_informed_FINE_only_ablation",
        "reference": "AR03_FINE_ONLY",
        "comparison_policy": "S05",
        "role": "SECONDARY"
    }
])


# ----------------------------------------------------------
# 4. Recover exact registered metric definitions
# ----------------------------------------------------------

metric_rows = [
    {
        "metric": "coverage",
        "definition": prediction["coverage_definition"]
    },
    {
        "metric": "specificity",
        "definition": prediction["specificity_definition"]
    },
    {
        "metric": "correct_child_recall",
        "definition": prediction[
            "correct_child_recall_denominator"
        ]
    },
    {
        "metric": "selective_risk",
        "definition": prediction["risk_definition"]
    },
    {
        "metric": "review_rate",
        "definition": (
            "Deferred requirements divided by "
            "all evaluation requirements"
        )
    },
    {
        "metric": "overall_decision_cost",
        "definition": (
            "Sum of retained hierarchical losses "
            "plus deferred review costs, divided "
            "by the evaluation population"
        )
    }
]

check(
    "Specificity definition recovered",
    "Emitted child labels" in prediction[
        "specificity_definition"
    ]
)

check(
    "Deferred gold labels remain in recall denominator",
    "deferred requirements" in prediction[
        "correct_child_recall_denominator"
    ]
)


# ----------------------------------------------------------
# 5. Import original frozen evaluation utilities
# ----------------------------------------------------------

metrics_path = locate(
    "dshc_evaluation_metrics.py"
)

selective_path = locate(
    "dshc_selective_policy.py"
)

sys.path.insert(
    0, str(metrics_path.parent)
)

from dshc_evaluation_metrics import selective_metrics

from dshc_selective_policy import (
    select_empirical_risk_threshold
)

taxonomy = json.loads(
    locate("03_hierarchical_taxonomy.json").read_text()
)

child_to_parent = taxonomy["child_to_parent"]

child = taxonomy["child_labels"][0]
parent = child_to_parent[child]


# ----------------------------------------------------------
# 6. Controlled selective metric validation
# ----------------------------------------------------------

gold = [
    {child},
    {child},
    {child},
    {child}
]

predicted = [
    {child},
    {parent},
    set(),
    set()
]

retained = np.array([
    True, True, False, False
])

result = selective_metrics(
    gold_sets=gold,
    predicted_sets=predicted,
    retained=retained,
    child_to_parent=child_to_parent,
    backoff_cost=0.5,
    review_cost=0.5
)

expected_metrics = {
    "coverage": 0.5,
    "review_rate": 0.5,
    "selective_risk": 0.25,
    "specificity": 0.5,
    "correct_child_recall": 0.25,
    "backoff_rate": 0.5,
    "overall_decision_cost": 0.375
}

metric_profiles = []

for key, expected in expected_metrics.items():

    check(
        f"Synthetic metric reconciliation: {key}",
        np.isclose(result[key], expected)
    )

    metric_profiles.append({
        "scenario": "matched_child_parent_review",
        "metric": key,
        "expected": expected,
        "observed": result[key],
        "status": "PASS"
    })


# Full abstention must not be reported as zero risk.

review_only = selective_metrics(
    gold_sets=gold,
    predicted_sets=[set()] * 4,
    retained=np.zeros(4, dtype=bool),
    child_to_parent=child_to_parent,
    backoff_cost=0.5,
    review_cost=0.5
)

check(
    "Full abstention selective risk undefined",
    np.isnan(review_only["selective_risk"])
)

check(
    "Full abstention specificity undefined",
    np.isnan(review_only["specificity"])
)

check(
    "Full abstention recall is zero",
    review_only["correct_child_recall"] == 0
)

check(
    "Full abstention review cost retained",
    review_only["overall_decision_cost"] == 0.5
)


# ----------------------------------------------------------
# 7. Recover calibration threshold implementation
# ----------------------------------------------------------

source = selective_path.read_text()
tree = ast.parse(source)

threshold_functions = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "select_empirical_risk_threshold"
]

check(
    "Unique empirical calibration utility",
    len(threshold_functions) == 1
)

threshold_source = ast.get_source_segment(
    source, threshold_functions[0]
)

threshold_path = (
    VALIDATED /
    "05_frozen_calibration_threshold_implementation.txt"
)

threshold_path.write_text(threshold_source + "\n")

SAVED.append(threshold_path)

check(
    "Reserved threshold evaluation documented",
    "reserved calibration" in inference[
        "calibration_threshold_evaluation"
    ].lower()
)

check(
    "Matched coverage remains primary",
    inference["coverage_matching_scope"]
    == "Within each outer fold"
)

check(
    "Common-range AURC registered",
    "common feasible coverage range"
    in inference["aurc_comparison_policy"]
)


# ----------------------------------------------------------
# 8. Synthetic calibration compatibility test
# ----------------------------------------------------------

# Artificial values only. The target risk below is a
# synthetic test fixture, not an approved empirical target.

synthetic_scores = np.linspace(
    0.01, 0.99, 60
)

synthetic_losses = np.concatenate([
    np.full(30, 0.10),
    np.full(30, 0.80)
])

synthetic_eligible = np.ones(
    60, dtype=bool
)

threshold_result = select_empirical_risk_threshold(
    scores=synthetic_scores,
    observed_losses=synthetic_losses,
    eligible=synthetic_eligible,
    target_risk=0.25,
    minimum_retained=30
)

# Preserve output without assuming undocumented return keys.

calibration_result = {
    "evaluation_role": "SYNTHETIC_ONLY",
    "synthetic_records": 60,
    "synthetic_target_risk": 0.25,
    "minimum_retained": 30,
    "utility_result": threshold_result
}

calibration_path = (
    VALIDATED /
    "05_synthetic_calibration_utility_result.txt"
)

calibration_path.write_text(
    repr(calibration_result) + "\n"
)

SAVED.append(calibration_path)

check(
    "Synthetic calibration utility executed",
    True
)


# ----------------------------------------------------------
# 9. Recover secondary selective strategy registers
# ----------------------------------------------------------

strategy_rows = []

for path in sorted(FROZEN.rglob("*.csv")):

    name = path.name.lower()

    if not any(
        word in name
        for word in [
            "selective",
            "strategy_register",
            "policy_register"
        ]
    ):
        continue

    # Protocol register inspection only.

    if not name.startswith(
        ("08_", "09_", "10_", "11_")
    ):
        continue

    header = pd.read_csv(path, nrows=0)

    identity_columns = [
        column for column in header.columns
        if column.lower() in {
            "strategy_id",
            "policy_id",
            "method_id",
            "selective_id",
            "strategy",
            "policy"
        }
    ]

    if not identity_columns:
        continue

    df = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )

    for column in identity_columns:

        matches = df.loc[
            df[column].str.fullmatch(r"S0[0-9]")
        ]

        if matches.empty:
            continue

        register(path)

        for _, row in matches.iterrows():

            strategy_rows.append({
                "source": relative(path),
                "strategy_id": row[column],
                "definition": json.dumps(
                    row.to_dict()
                )
            })

        break


# ----------------------------------------------------------
# 10. Remaining protocol requirements
# ----------------------------------------------------------

requirements = [
    {
        "requirement": "S00-S03 policy definitions",
        "status": "RECOVERY_REQUIRED"
        if not strategy_rows
        else "RECOVERED_FOR_REVIEW"
    },
    {
        "requirement": "FINE-only AR01/AR03 ablations",
        "status": "REGISTERED"
    },
    {
        "requirement": "Common-range AURC",
        "status": "IMPLEMENTATION_PENDING"
    },
    {
        "requirement": "Calibration threshold target",
        "status": "RECONCILIATION_PENDING"
    },
    {
        "requirement": "Probability recalibration",
        "status": "METHOD_SPECIFICATION_PENDING"
    },
    {
        "requirement": "Actual held-out calibration evaluation",
        "status": "BLOCKED"
    }
]


# ----------------------------------------------------------
# 11. Artifact preservation
# ----------------------------------------------------------

for path, expected in frozen_hashes.items():

    check(
        f"Frozen artifact preserved: {path.name}",
        sha256(path) == expected
    )

for source, expected in SOURCES.items():

    check(
        f"Inherited source preserved: {source}",
        sha256(ROOT / source) == expected
    )


# ----------------------------------------------------------
# 12. Save reconciliation outputs
# ----------------------------------------------------------

save_csv(
    TABLES / "05_registered_selective_comparisons.csv",
    comparison_rows
)

save_csv(
    TABLES / "05_selective_metric_definitions.csv",
    metric_rows
)

save_csv(
    TABLES / "05_synthetic_metric_validation.csv",
    metric_profiles
)

save_csv(
    TABLES / "05_secondary_strategy_evidence.csv",
    strategy_rows
)

save_csv(
    TABLES / "05_remaining_selective_requirements.csv",
    requirements
)

save_csv(
    TABLES / "05_validation_checks.csv",
    CHECKS
)

save_json(
    CONFIG / "05_secondary_policy_calibration_contract.json",
    {
        "research_name": "DSHC",
        "primary_comparison": ["S04", "S05"],
        "primary_coverage": 0.8,
        "registered_comparisons": comparison_rows,
        "metric_definitions": metric_rows,
        "specificity_definition_reconciled": True,
        "correct_child_recall_definition_reconciled": True,
        "synthetic_metric_validation": True,
        "synthetic_calibration_utility_executed": True,
        "secondary_policy_implementation_completed": False,
        "empirical_calibration_target_finalized": False,
        "probability_recalibration_implemented": False,
        "common_range_aurc_implemented": False,
        "additional_training_authorized": False,
        "independent_prediction_authorized": False,
        "reserved_calibration_access_authorized": False,
        "outer_test_access_authorized": False,
        "hypotheses_tested": False,
        "source_artifacts": SOURCES
    }
)

save_json(
    VALIDATED /
    "05_secondary_policy_calibration_manifest.json",
    {
        "status": "PROTOCOL_RECONCILIATION_COMPLETED",
        "frozen_artifacts_verified": 422,
        "registered_comparisons": len(comparison_rows),
        "metric_definitions": len(metric_rows),
        "secondary_strategy_records": len(strategy_rows),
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
        "model_training_performed": False,
        "reserved_data_loaded": False
    }
)


# ----------------------------------------------------------
# 13. Compact summary
# ----------------------------------------------------------

print("\n" + "=" * 72)
print("05 | FINAL SECONDARY POLICY RECONCILIATION")
print("=" * 72)

print("Frozen artifacts verified    : 422")
print(f"Registered comparisons       : {len(comparison_rows)}")
print(f"Metric definitions recovered : {len(metric_rows)}")
print(f"Synthetic metric checks      : {len(metric_profiles)}")
print(f"Secondary strategy records   : {len(strategy_rows)}")
print(f"Validation checks            : {len(CHECKS)}")
print("Failed validation checks     : 0")

print("\nCONTROLLED METRIC RESULTS")

print(
    pd.DataFrame(metric_profiles)[[
        "metric",
        "expected",
        "observed",
        "status"
    ]].to_string(index=False)
)

print("\nSYNTHETIC CALIBRATION RESULT")
print(threshold_result)

if strategy_rows:

    print("\nRECOVERED SECONDARY STRATEGIES")

    for row in strategy_rows:
        print(row["strategy_id"], row["definition"])

print("\nRESEARCH STATUS")
print("Specificity definition       : RECONCILED")
print("Correct-child recall         : RECONCILED")
print("Controlled metric validation : COMPLETED")
print("Calibration utility          : RECOVERED")
print("Synthetic calibration        : EXECUTED")
print("Secondary policy integration : PENDING")
print("Common-range AURC            : PENDING")
print("Probability recalibration    : PENDING")
print("Primary S04/S05 comparison   : PRESERVED")
print("Primary coverage target      : 80% PRESERVED")
print("Additional model training    : NO")
print("Formal hypothesis testing    : BLOCKED")
print("Reserved calibration access  : BLOCKED")
print("Outer test access            : BLOCKED")
print("Frozen artifacts modified    : NO")

print("\n" + "=" * 72)
print("05 | SECONDARY POLICY RECONCILIATION COMPLETED")
print("=" * 72)
