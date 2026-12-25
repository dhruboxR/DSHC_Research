import argparse
import hashlib
import json
import math

from pathlib import Path
from fractions import Fraction
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--approve-diagnostics",
    action="store_true"
)

args = parser.parse_args()

ROOT = Path.cwd()

WORK = ROOT / "experiments/robustness"
OUTPUT = WORK / "outputs"

TABLES = OUTPUT / "tables"
VALIDATED = OUTPUT / "validated"
CONFIGS = WORK / "configs"

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

SELECTIVE = (
    ROOT /
    "experiments/selective_classification"
)

CONFIGURATIONS = [
    "B02",
    "R-B01",
    "R-B02",
    "R-B03"
]

POLICIES = {
    "S04": {
        "FINE": "AR01",
        "PARENT": "AR02"
    },
    "S05": {
        "FINE": "AR03",
        "PARENT": "AR04"
    }
}

# Exploratory diagnostic grid.
# The registered primary coverage remains 0.8.

COVERAGES = [
    Fraction(i, 10)
    for i in range(1, 11)
]

EXPECTED_RECORDS = {
    1: 860,
    2: 934,
    3: 779
}

KEYS = [
    "outer_fold",
    "crossfit_fold",
    "requirementID"
]

ROLE = "IN_SAMPLE_TRAINING_DIAGNOSTIC_ONLY"

CHECKS = []
SAVED = []
VERIFIED = {}
FROZEN_HASHES = {}


# ============================================================
# UTILITIES
# ============================================================

def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "validation": name,
        "passed": passed
    })

    if not passed:
        raise RuntimeError(name)


def relative(path):
    return str(path.relative_to(ROOT))


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_csv(path):

    return pd.read_csv(
        path,
        dtype={
            "requirementID": str,
            "leakage_group": str
        }
    )


def save_csv(data, path):

    pd.DataFrame(data).to_csv(
        path,
        index=False
    )

    SAVED.append(path)


def save_json(data, path):

    path.write_text(
        json.dumps(data, indent=2) + "\n"
    )

    SAVED.append(path)


def as_boolean(values):

    normalized = (
        values.astype(str)
        .str.strip()
        .str.lower()
    )

    check(
        "Boolean representation valid",
        normalized.isin(
            ["true", "false", "1", "0"]
        ).all()
    )

    return normalized.isin(
        ["true", "1"]
    ).to_numpy()


def verify_manifest(path):

    manifest = json.loads(path.read_text())

    check(
        f"Manifest validation: {path.name}",
        manifest.get(
            "all_validation_checks_passed",
            manifest.get("validation_passed", False)
        ) is True
    )

    artifacts = manifest["exported_artifacts"]

    if isinstance(artifacts, dict):

        artifacts = [
            {
                "path": name,
                "sha256": (
                    value["sha256"]
                    if isinstance(value, dict)
                    else value
                )
            }
            for name, value in artifacts.items()
        ]

    for item in artifacts:

        path = ROOT / item["path"]

        check(
            f"Artifact exists: {item['path']}",
            path.is_file()
        )

        actual = sha256(path)

        check(
            f"Artifact checksum: {item['path']}",
            actual == item["sha256"]
        )

        VERIFIED[relative(path)] = actual

    return manifest


# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 8 | ABLATION AND ROBUSTNESS EVALUATION")
print("09 | ROBUSTNESS SELECTIVE POLICY PROTOCOL")
print("=" * 72)

manifest = verify_manifest(
    VALIDATED /
    "08A_robustness_action_risk_manifest.json"
)

check(
    "All action-risk models trained",
    manifest["training_completed"]
    and manifest["trained_models"] == 48
)

check(
    "Original B02 models reproduced",
    manifest["original_B02_models_reproduced"] == 12
)

check(
    "Diagnostic score restriction preserved",
    manifest["score_role"] == ROLE
)

verify_manifest(
    VALIDATED /
    "08_action_risk_protocol_manifest.json"
)

for prefix in ["04_", "05_"]:

    matches = list(
        VALIDATED.glob(f"{prefix}*manifest.json")
    )

    check(
        f"Unique prerequisite manifest: {prefix}",
        len(matches) == 1
    )

    verify_manifest(matches[0])


# ============================================================
# 2. FROZEN RELEASE VERIFICATION
# ============================================================

release_path = (
    FREEZE / "DSHC_v1_release_manifest.json"
)

release_hash = sha256(release_path)

check(
    "Frozen release checksum",
    release_hash ==
    "a109f60d8e1aec0cf51440acf0724379ab0724a81796bf8dbb37790d8d81511b"
)

release = json.loads(
    release_path.read_text()
)

check(
    "Frozen artifact count",
    len(release["artifacts"]) == 422
)

for item in release["artifacts"]:

    path = FREEZE / item["path"]

    check(
        f"Frozen artifact: {item['path']}",
        path.is_file()
        and sha256(path) == item["sha256"]
    )

    FROZEN_HASHES[path] = item["sha256"]


# ============================================================
# 3. FROZEN POLICY RECONCILIATION
# ============================================================

matches = list(
    FREEZE.rglob(
        "11C_final_experimental_specification.json"
    )
)

check(
    "Unique frozen experimental specification",
    len(matches) == 1
)

spec_path = matches[0]

check(
    "Specification belongs to frozen release",
    spec_path in FROZEN_HASHES
)

spec = json.loads(
    spec_path.read_text()
)

check(
    "Primary selective comparison preserved",
    spec["primary_selective_comparison"]
    == ["S04", "S05"]
)

check(
    "Primary coverage preserved",
    spec["primary_coverage"] == 0.8
)

check(
    "Primary hierarchical backoff cost preserved",
    spec["hierarchical_loss_policy"][
        "correct_parent_backoff_cost"
    ] == 0.5
)

check(
    "Cluster bootstrap preserved",
    spec["bootstrap_policy"]["replicates"] == 10000
    and spec["bootstrap_policy"]["seed"] == 2026
)

check(
    "Bootstrap resampling unit preserved",
    spec["bootstrap_policy"]["resampling_unit"]
    == "leakage_group"
)

policy_source = (
    SELECTIVE / "scripts" /
    "dshc_selective_decision.py"
)

source_audit = pd.read_csv(
    TABLES / "08_action_risk_source_audit.csv"
)

source_match = source_audit.loc[
    source_audit["source"].eq(
        relative(policy_source)
    )
]

check(
    "Original policy source registered",
    len(source_match) == 1
)

check(
    "Original policy source preserved",
    sha256(policy_source)
    == source_match.iloc[0]["sha256"]
)


# ============================================================
# 4. LOAD DIAGNOSTIC SCORES AND SUPERVISION
# ============================================================

score_path = (
    OUTPUT / "predictions" /
    "08A_robustness_action_risk_diagnostic_scores.csv"
)

loss_path = (
    OUTPUT / "metrics" /
    "05_robustness_action_loss_supervision.csv"
)

check(
    "Registered score artifact",
    relative(score_path) in VERIFIED
)

check(
    "Registered loss artifact",
    relative(loss_path) in VERIFIED
)

scores = read_csv(score_path)

losses = read_csv(loss_path)

losses = losses.loc[
    np.isclose(losses["backoff_cost"], 0.5)
].copy()

check(
    "Expected diagnostic scores",
    len(scores) == 41168
)

check(
    "Expected primary supervision",
    len(losses) == 10292
)

check(
    "Diagnostic keys unique",
    not scores.duplicated(
        ["configuration", "model_id"] + KEYS
    ).any()
)

check(
    "Supervision keys unique",
    not losses.duplicated(
        ["configuration"] + KEYS
    ).any()
)

check(
    "All fitted scores diagnostic only",
    scores["score_role"].eq(ROLE).all()
)

check(
    "Operational policy use prohibited",
    not as_boolean(
        scores["operational_policy_eligible"]
    ).any()
)

check(
    "Expected model IDs",
    set(scores["model_id"])
    == {"AR01", "AR02", "AR03", "AR04"}
)

check(
    "Expected classifier configurations",
    set(scores["configuration"])
    == set(CONFIGURATIONS)
)


# ============================================================
# 5. VALIDATE MATCHED POLICY POPULATIONS
# ============================================================

population_profiles = []
evaluation_plan = []

for configuration in CONFIGURATIONS:

    for fold in [1, 2, 3]:

        prefix = f"{configuration}/Fold {fold}"

        subset = scores.loc[
            scores["configuration"].eq(configuration)
            & scores["outer_fold"].eq(fold)
        ]

        target = losses.loc[
            losses["configuration"].eq(configuration)
            & losses["outer_fold"].eq(fold)
        ].sort_values(
            KEYS
        ).reset_index(drop=True)

        n = EXPECTED_RECORDS[fold]

        check(
            f"{prefix}: correct supervision population",
            len(target) == n
            and target["requirementID"].is_unique
        )

        masks = {}

        for model_id in [
            "AR01", "AR02", "AR03", "AR04"
        ]:

            frame = subset.loc[
                subset["model_id"].eq(model_id)
            ].sort_values(
                KEYS
            ).reset_index(drop=True)

            check(
                f"{prefix}/{model_id}: correct population",
                len(frame) == n
            )

            check(
                f"{prefix}/{model_id}: aligned keys",
                frame[KEYS].equals(target[KEYS])
            )

            mask = as_boolean(frame["eligible"])

            risk = frame[
                "predicted_action_risk"
            ].to_numpy(dtype=float)

            action = (
                "fine"
                if model_id in ["AR01", "AR03"]
                else "parent"
            )

            expected_mask = as_boolean(
                target[f"{action}_eligible"]
            )

            check(
                f"{prefix}/{model_id}: matched action eligibility",
                np.array_equal(
                    mask, expected_mask
                )
            )

            check(
                f"{prefix}/{model_id}: eligible risks valid",
                np.isfinite(risk[mask]).all()
                and ((risk[mask] >= 0) &
                     (risk[mask] <= 1)).all()
            )

            check(
                f"{prefix}/{model_id}: unavailable risks undefined",
                np.isnan(risk[~mask]).all()
            )

            observed = target[
                f"{action}_loss"
            ].to_numpy(dtype=float)

            check(
                f"{prefix}/{model_id}: valid loss supervision",
                np.isfinite(observed[mask]).all()
                and ((observed[mask] >= 0) &
                     (observed[mask] <= 1)).all()
                and np.isnan(observed[~mask]).all()
            )

            masks[model_id] = mask

        check(
            f"{prefix}: matched FINE availability",
            np.array_equal(
                masks["AR01"],
                masks["AR03"]
            )
        )

        check(
            f"{prefix}: matched PARENT availability",
            np.array_equal(
                masks["AR02"],
                masks["AR04"]
            )
        )

        fine = masks["AR01"]
        parent = masks["AR02"]

        automated = fine | parent

        available = int(automated.sum())

        check(
            f"{prefix}: hierarchical eligibility consistency",
            (~fine | parent).all()
        )

        population_profiles.append({

            "configuration": configuration,

            "outer_fold": fold,

            "records": n,

            "fine_eligible": int(fine.sum()),

            "parent_eligible": int(parent.sum()),

            "automated_eligible": available,

            "review_only": int((~automated).sum()),

            "maximum_coverage": available / n,

            "primary_80_feasible":
                available >= math.ceil(
                    Fraction(4, 5) * n
                )

        })

        # Register coverage feasibility only.
        # No action selection or realized risk evaluation.

        for coverage in COVERAGES:

            required = math.ceil(
                coverage * n
            )

            feasible = available >= required

            for policy, models in POLICIES.items():

                evaluation_plan.append({

                    "configuration": configuration,

                    "outer_fold": fold,

                    "policy": policy,

                    "fine_model": models["FINE"],

                    "parent_model": models["PARENT"],

                    "population_records": n,

                    "coverage_target": float(coverage),

                    "required_records": required,

                    "eligible_records": available,

                    "coverage_shortfall":
                        max(0, required - available),

                    "feasible": feasible,

                    "primary_coverage_point":
                        coverage == Fraction(4, 5),

                    "backoff_cost": 0.5,

                    "score_role": ROLE,

                    "policy_diagnostics_authorized":
                        args.approve_diagnostics,

                    "independent_evaluation_authorized":
                        False

                })


# ============================================================
# 6. COVERAGE RECONCILIATION
# ============================================================

population = pd.DataFrame(
    population_profiles
)

plan = pd.DataFrame(
    evaluation_plan
)

check(
    "Configuration-fold population count",
    len(population) == 12
)

check(
    "Registered diagnostic comparisons",
    len(plan) == 240
)

check(
    "Unique diagnostic policy jobs",
    not plan.duplicated([
        "configuration",
        "outer_fold",
        "policy",
        "coverage_target"
    ]).any()
)

EXPECTED_AUTOMATED = {
    "B02": 976,
    "R-B01": 1585,
    "R-B02": 2526,
    "R-B03": 2495
}

EXPECTED_FEASIBLE = {
    "B02": 0,
    "R-B01": 0,
    "R-B02": 3,
    "R-B03": 3
}

summary = []

for configuration in CONFIGURATIONS:

    rows = population.loc[
        population["configuration"].eq(configuration)
    ]

    automated = int(
        rows["automated_eligible"].sum()
    )

    feasible_folds = int(
        rows["primary_80_feasible"].sum()
    )

    check(
        f"{configuration}: original coverage reconciled",
        automated == EXPECTED_AUTOMATED[configuration]
    )

    check(
        f"{configuration}: primary feasibility reconciled",
        feasible_folds ==
        EXPECTED_FEASIBLE[configuration]
    )

    summary.append({

        "configuration": configuration,

        "development_slots": int(
            rows["records"].sum()
        ),

        "automated_eligible": automated,

        "pooled_maximum_coverage":
            automated / rows["records"].sum(),

        "common_coverage_ceiling": float(
            rows["maximum_coverage"].min()
        ),

        "feasible_80_folds": feasible_folds

    })

for configuration in CONFIGURATIONS:

    for fold in [1, 2, 3]:

        for coverage in COVERAGES:

            rows = plan.loc[
                plan["configuration"].eq(configuration)
                & plan["outer_fold"].eq(fold)
                & np.isclose(
                    plan["coverage_target"],
                    float(coverage)
                )
            ]

            check(
                "Matched policy coverage feasibility",
                len(rows) == 2
                and rows["feasible"].nunique() == 1
                and rows["required_records"].nunique() == 1
                and rows["eligible_records"].nunique() == 1
            )


# ============================================================
# 7. REGISTER DIAGNOSTIC PROTOCOL
# ============================================================

authorization = {

    "research_name": "DSHC",

    "protocol_id":
        "PHASE8_RETROSPECTIVE_SELECTIVE_DIAGNOSTICS",

    "created_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "researcher_explicit_approval":
        args.approve_diagnostics,

    "retrospective_policy_diagnostics_authorized":
        args.approve_diagnostics,

    "classifier_configurations": CONFIGURATIONS,

    "policy_models": POLICIES,

    "primary_classifier": "B02",

    "primary_comparison": ["S04", "S05"],

    "primary_coverage": 0.8,

    "exploratory_coverage_grid": [
        float(c) for c in COVERAGES
    ],

    "coverage_grid_confirmatory": False,

    "primary_backoff_cost": 0.5,

    "coverage_denominator": "ALL_REQUIREMENTS",

    "coverage_budget": "CEIL_COVERAGE_TIMES_POPULATION",

    "action_selection": "MINIMUM_PREDICTED_RISK",

    "action_tie_break": "FINE",

    "retention_order": [
        "ASCENDING_PREDICTED_RISK",
        "ASCENDING_REQUIREMENT_ID"
    ],

    "infeasible_coverage_policy":
        "UNDEFINED_SELECTIVE_RISK",

    "gold_losses_used_to_select_actions": False,

    "score_role": ROLE,

    "observed_losses_for_retrospective_scoring_only":
        True,

    "paired_comparisons_required": True,

    "primary_risk_difference_direction":
        "S05_MINUS_S04",

    "requirement_weighted_aggregation": True,

    "aggregate_only_when_all_required_folds_feasible":
        True,

    "registered_policy_jobs": len(plan),

    "operational_policy_selection_authorized": False,

    "independent_evaluation_authorized": False,

    "formal_hypothesis_testing_authorized": False,

    "bootstrap_inference_authorized": False,

    "additional_model_training_authorized": False,

    "reserved_calibration_access_authorized": False,

    "outer_test_access_authorized": False,

    "frozen_release_manifest_sha256": release_hash,

    "score_source": relative(score_path),

    "score_source_sha256": sha256(score_path),

    "loss_source": relative(loss_path),

    "loss_source_sha256": sha256(loss_path),

    "original_policy_source": relative(policy_source),

    "original_policy_sha256": sha256(policy_source)

}


# ============================================================
# 8. ARTIFACT PRESERVATION
# ============================================================

for path, expected in FROZEN_HASHES.items():

    check(
        f"Frozen artifact preserved: {relative(path)}",
        sha256(path) == expected
    )

for name, expected in VERIFIED.items():

    check(
        f"Inherited artifact preserved: {name}",
        sha256(ROOT / name) == expected
    )

check(
    "Frozen release manifest preserved",
    sha256(release_path) == release_hash
)


# ============================================================
# 9. SAVE OUTPUTS
# ============================================================

save_csv(
    population,
    TABLES / "09_policy_population_profiles.csv"
)

save_csv(
    summary,
    TABLES / "09_policy_coverage_summary.csv"
)

save_csv(
    plan,
    TABLES / "09_selective_diagnostic_plan.csv"
)

save_json(
    authorization,
    CONFIGS / "09_selective_diagnostic_authorization.json"
)

save_csv(
    CHECKS,
    TABLES / "09_selective_protocol_validation_checks.csv"
)

save_json({

    "script": "09_selective_policy_protocol",

    "all_validation_checks_passed": True,

    "protocol_registered": True,

    "retrospective_policy_diagnostics_authorized":
        args.approve_diagnostics,

    "registered_jobs": len(plan),

    "feasible_jobs": int(plan["feasible"].sum()),

    "policy_selection_performed": False,

    "realized_risk_evaluation_performed": False,

    "additional_training_performed": False,

    "independent_evaluation_performed": False,

    "formal_hypothesis_testing_performed": False,

    "frozen_artifacts_verified": 422,

    "validation_checks": len(CHECKS),

    "exported_artifacts": [
        {
            "path": relative(path),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]

}, VALIDATED /
   "09_selective_policy_protocol_manifest.json")


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

status = (
    "AUTHORIZED"
    if args.approve_diagnostics
    else "PENDING APPROVAL"
)

print("\n" + "=" * 72)
print("09 | FINAL ROBUSTNESS SELECTIVE POLICY PROTOCOL SUMMARY")
print("=" * 72)

print(
    f"Inherited artifacts verified : {len(VERIFIED)}"
)

print("Frozen artifacts verified    : 422")
print("Classifier configurations    : 4")
print("Policy configurations        : 2")
print("Development folds            : 3")
print("Coverage levels              : 10")
print("Population profiles          : 12")

print(
    f"Registered policy jobs       : {len(plan)}"
)

print(
    f"Feasible policy jobs         : "
    f"{int(plan['feasible'].sum())}"
)

print(
    f"Infeasible policy jobs       : "
    f"{int((~plan['feasible']).sum())}"
)

print(
    f"Validation checks            : {len(CHECKS)}"
)

print("Failed validation checks     : 0")

print("\nCOVERAGE RECONCILIATION")

print(
    pd.DataFrame(summary)
    .round(5)
    .to_string(index=False)
)

print("\nRESEARCH STATUS")
print("Frozen decision rules         : RECONCILED")
print("Matched action availability   : VALIDATED")
print("Coverage feasibility          : RECONCILED")
print("Diagnostic policy protocol    : REGISTERED")
print(f"Retrospective diagnostics     : {status}")
print("Actual policy selection       : NOT PERFORMED")
print("Realized risk evaluation      : NOT PERFORMED")
print("Additional model training     : NO")
print("Independent evaluation        : NOT PERFORMED")
print("Primary classifier            : B02 PRESERVED")
print("Primary comparison            : S04 VS S05 PRESERVED")
print("Primary coverage target       : 80% PRESERVED")
print("Primary hypotheses H1/H2/H3    : UNTESTED")
print("Formal hypothesis testing     : BLOCKED")
print("Reserved calibration access   : BLOCKED")
print("Outer test access              : BLOCKED")
print("Frozen artifacts modified     : NO")

print("\n" + "=" * 72)
print("09 | SELECTIVE POLICY PROTOCOL COMPLETED")
print("=" * 72)
