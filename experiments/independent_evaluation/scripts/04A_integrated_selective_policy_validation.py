import hashlib
import importlib.util
import json
import math
import sys

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path.cwd()

SELECTIVE = ROOT / "experiments/selective_classification"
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

COVERAGES = [0.20, 0.50, 0.80, 1.00]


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


def rejected(function):

    try:
        function()

    except PermissionError:
        return True

    return False


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
print("04A | INTEGRATED SELECTIVE POLICY VALIDATION")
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

release = json.loads(release_path.read_text())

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
# 2. Previous integration contracts
# ----------------------------------------------------------

risk_contract_path = (
    CONFIG / "04_action_risk_inference_contract.json"
)

risk_manifest_path = (
    VALIDATED / "04_independent_action_risk_manifest.json"
)

feature_manifest_path = (
    VALIDATED /
    "03A_operational_feature_reconstruction_manifest.json"
)

for path in [
    risk_contract_path,
    risk_manifest_path,
    feature_manifest_path
]:

    register(path)

contract = json.loads(
    risk_contract_path.read_text()
)

risk_manifest = json.loads(
    risk_manifest_path.read_text()
)

feature_manifest = json.loads(
    feature_manifest_path.read_text()
)

risk_artifacts = {
    item["path"]: item["sha256"]
    for item in risk_manifest["artifacts"]
}

feature_artifacts = {
    item["path"]: item["sha256"]
    for item in feature_manifest["artifacts"]
}

check(
    "Action-risk contract checksum",
    risk_artifacts[relative(risk_contract_path)]
    == sha256(risk_contract_path)
)

check(
    "Synthetic action-risk inference validated",
    contract[
        "synthetic_action_risk_inference_validated"
    ]
)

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

check(
    "Primary coverage preserved",
    contract["primary_coverage"] == 0.8
)


# ----------------------------------------------------------
# 3. Import original and frozen utilities
# ----------------------------------------------------------

candidate_path, = FROZEN.rglob(
    "dshc_selective_policy_v2.py"
)

metrics_path, = FROZEN.rglob(
    "dshc_evaluation_metrics.py"
)

decision_path = (
    SELECTIVE / "scripts/dshc_selective_decision.py"
)

adapter_path = (
    WORK / "scripts/"
    "04_independent_action_risk_integration.py"
)

for path in [
    candidate_path,
    metrics_path,
    decision_path,
    adapter_path
]:

    register(path)

sys.path.insert(0, str(candidate_path.parent))
sys.path.insert(0, str(SELECTIVE / "scripts"))

from dshc_selective_policy_v2 import (
    construct_action_candidates
)

from dshc_evaluation_metrics import (
    hierarchical_decision_loss
)

from dshc_selective_decision import (
    choose_actions,
    validate_matched_availability,
    apply_coverage_budget,
    realized_selective_risk
)

spec = importlib.util.spec_from_file_location(
    "phase9_action_risk_adapter",
    adapter_path
)

module = importlib.util.module_from_spec(spec)

spec.loader.exec_module(module)

predict_action_risk = (
    module.predict_synthetic_action_risk
)


# ----------------------------------------------------------
# 4. Recover frozen taxonomy
# ----------------------------------------------------------

taxonomy_path, = FROZEN.rglob(
    "03_hierarchical_taxonomy.json"
)

register(taxonomy_path)

taxonomy = json.loads(
    taxonomy_path.read_text()
)

parents = taxonomy["parent_labels"]
children = taxonomy["child_labels"]

parent_columns = taxonomy["parent_target_columns"]
child_columns = taxonomy["child_target_columns"]

child_to_parent = taxonomy["child_to_parent"]

check(
    "Frozen hierarchy dimensions",
    len(parents) == 9
    and len(children) == 40
    and len(child_to_parent) == 40
)

check(
    "Complete child-parent mapping",
    set(child_to_parent) == set(children)
    and set(child_to_parent.values()) <= set(parents)
)

check(
    "Parent target ordering",
    parent_columns == [
        f"parent__{label}" for label in parents
    ]
)

check(
    "Child target ordering",
    child_columns == [
        f"child__{label}" for label in children
    ]
)


# ----------------------------------------------------------
# 5. Controlled synthetic candidate fixtures
# ----------------------------------------------------------

child = children[0]
parent = child_to_parent[child]

fixture_inputs = [
    ({parent}, {child}),
    ({parent}, set()),
    (set(), {child}),
    (set(), set())
]

fixtures = [
    construct_action_candidates(
        p, c, child_to_parent
    )
    for p, c in fixture_inputs
]

fine_mask = np.array([
    bool(item["FINE"])
    for item in fixtures
])

parent_mask = np.array([
    bool(item["PARENT"])
    for item in fixtures
])

check(
    "Controlled FINE eligibility",
    np.array_equal(
        fine_mask,
        [True, False, True, False]
    )
)

check(
    "Controlled PARENT eligibility",
    np.array_equal(
        parent_mask,
        [True, True, True, False]
    )
)

check(
    "Parent-only FINE candidate empty",
    fixtures[1]["FINE"] == set()
)

fixture_ids = [
    f"controlled_{i}" for i in range(4)
]

controlled = choose_actions(
    np.array([0.1, np.nan, 0.3, np.nan]),
    np.array([0.4, 0.2, 0.3, np.nan]),
    fine_mask,
    parent_mask,
    fixture_ids,
    "S04",
    "synthetic"
)

check(
    "Minimum-risk and FINE tie-breaking",
    controlled["preferred_action"].tolist()
    == ["FINE", "PARENT", "FINE", "REVIEW"]
)

feasible = apply_coverage_budget(
    controlled, 0.5, "synthetic"
)

infeasible = apply_coverage_budget(
    controlled, 0.8, "synthetic"
)

check(
    "Feasible controlled coverage",
    feasible["feasible"]
    and feasible["retained"].sum() == 2
)

check(
    "Correct deterministic retention",
    feasible["retained"].tolist()
    == [True, True, False, False]
)

check(
    "Infeasible coverage remains undefined",
    not infeasible["feasible"]
    and np.isnan(infeasible["achieved_coverage"])
)

# Artificial gold sets for loss validation only.

fine_losses = np.full(4, np.nan)
parent_losses = np.full(4, np.nan)

for i, candidate in enumerate(fixtures):

    if fine_mask[i]:

        fine_losses[i] = hierarchical_decision_loss(
            {child},
            candidate["FINE"],
            child_to_parent,
            backoff_cost=0.5
        )["loss"]

    if parent_mask[i]:

        parent_losses[i] = hierarchical_decision_loss(
            {child},
            candidate["PARENT"],
            child_to_parent,
            backoff_cost=0.5
        )["loss"]

controlled_risk = realized_selective_risk(
    feasible,
    fine_losses,
    parent_losses,
    fine_mask,
    parent_mask,
    "synthetic"
)

check(
    "Controlled realized hierarchical risk",
    np.isclose(controlled_risk, 0.25)
)

check(
    "Infeasible realized risk undefined",
    np.isnan(
        realized_selective_risk(
            infeasible,
            fine_losses,
            parent_losses,
            fine_mask,
            parent_mask,
            "synthetic"
        )
    )
)


# ----------------------------------------------------------
# 6. Integrated synthetic candidate construction
# ----------------------------------------------------------

registry = {
    (row["model_id"], int(row["outer_fold"])): row
    for row in contract["registered_models"]
}

check(
    "Twelve unique action-risk models",
    len(registry) == 12
)

candidate_rows = []
coverage_rows = []
decision_rows = []
comparison_rows = []
risk_rows = []

for fold in [1, 2, 3]:

    matrices = {}

    for estimator in ["E03", "E04"]:

        path = (
            VALIDATED /
            f"03A_{estimator}_fold_{fold}_synthetic_features.csv"
        )

        register(path)

        check(
            f"Fold {fold}/{estimator}: feature checksum",
            feature_artifacts[relative(path)]
            == sha256(path)
        )

        frame = pd.read_csv(path)

        check(
            f"Fold {fold}/{estimator}: synthetic IDs",
            frame["syntheticID"].tolist()
            == [f"synthetic_{i}" for i in range(4)]
        )

        matrices[estimator] = frame.drop(
            columns="syntheticID"
        )

    x03 = matrices["E03"]
    x04 = matrices["E04"]

    check(
        f"Fold {fold}: matched conventional features",
        x03.equals(x04[x03.columns])
    )

    ids = np.array([
        f"synthetic_{i}" for i in range(4)
    ])

    probabilities = x03[[
        f"prob__{column}"
        for column in parent_columns + child_columns
    ]].to_numpy(dtype=float)

    predictions = probabilities >= 0.5

    candidates = []

    for i in range(4):

        predicted_parents = {
            label for label, selected in zip(
                parents, predictions[i, :9]
            )
            if selected
        }

        predicted_children = {
            label for label, selected in zip(
                children, predictions[i, 9:]
            )
            if selected
        }

        candidate = construct_action_candidates(
            predicted_parents,
            predicted_children,
            child_to_parent
        )

        fine_eligible = bool(candidate["FINE"])
        parent_eligible = bool(candidate["PARENT"])

        check(
            f"Fold {fold}/{i}: FINE requires a child",
            fine_eligible == bool(predicted_children)
        )

        check(
            f"Fold {fold}/{i}: PARENT valid",
            candidate["PARENT"] <= set(parents)
        )

        check(
            f"Fold {fold}/{i}: hierarchy availability",
            not fine_eligible or parent_eligible
        )

        candidates.append(candidate)

        candidate_rows.append({
            "outer_fold": fold,
            "syntheticID": ids[i],
            "fine_candidate": ";".join(
                sorted(candidate["FINE"])
            ),
            "parent_candidate": ";".join(
                sorted(candidate["PARENT"])
            ),
            "fine_eligible": fine_eligible,
            "parent_eligible": parent_eligible
        })

    fm = np.array([
        bool(candidate["FINE"])
        for candidate in candidates
    ])

    pm = np.array([
        bool(candidate["PARENT"])
        for candidate in candidates
    ])


    # ------------------------------------------------------
    # 7. Candidate-derived action-risk prediction
    # ------------------------------------------------------

    scores = {}

    for model_id, estimator, action in [
        ("AR01", "E03", "FINE"),
        ("AR02", "E03", "PARENT"),
        ("AR03", "E04", "FINE"),
        ("AR04", "E04", "PARENT")
    ]:

        row = registry[(model_id, fold)]

        path = (ROOT / row["model_path"]).resolve()

        check(
            f"{model_id}/{fold}: authorized model path",
            path.is_relative_to(SELECTIVE.resolve())
        )

        register(path)

        check(
            f"{model_id}/{fold}: model checksum",
            sha256(path) == row["model_sha256"]
        )

        bundle = joblib.load(path)

        mask = fm if action == "FINE" else pm

        raw, risk = predict_action_risk(
            bundle,
            matrices[estimator],
            mask,
            fold,
            "synthetic"
        )

        check(
            f"{model_id}/{fold}: candidate-based availability",
            np.array_equal(
                np.isnan(risk),
                ~mask
            )
        )

        scores[model_id] = risk

        for i in range(4):

            risk_rows.append({
                "outer_fold": fold,
                "syntheticID": ids[i],
                "model_id": model_id,
                "action": action,
                "eligible": bool(mask[i]),
                "raw_risk": raw[i],
                "clipped_risk": risk[i]
            })


    # ------------------------------------------------------
    # 8. Matched S04/S05 decisions
    # ------------------------------------------------------

    policies = {
        "S04": choose_actions(
            scores["AR01"], scores["AR02"],
            fm, pm, ids, "S04", "synthetic"
        ),

        "S05": choose_actions(
            scores["AR03"], scores["AR04"],
            fm, pm, ids, "S05", "synthetic"
        )
    }

    check(
        f"Fold {fold}: matched action availability",
        validate_matched_availability(
            policies["S04"],
            policies["S05"]
        )
    )

    for coverage in COVERAGES:

        selections = {}

        for policy, decision in policies.items():

            result = apply_coverage_budget(
                decision, coverage, "synthetic"
            )

            repeated = apply_coverage_budget(
                decision, coverage, "synthetic"
            )

            check(
                f"Fold {fold}/{policy}/{coverage}: deterministic",
                np.array_equal(
                    result["retained"],
                    repeated["retained"]
                )
            )

            expected_required = math.ceil(
                coverage * 4
            )

            check(
                f"Fold {fold}/{policy}/{coverage}: exact budget",
                result["required_records"]
                == expected_required
            )

            retained = result["retained"]

            if result["feasible"]:

                check(
                    f"Fold {fold}/{policy}/{coverage}: matched count",
                    retained.sum() == expected_required
                )

                estimated_risk = float(
                    decision["preferred_risk"][
                        retained
                    ].mean()
                )

            else:

                check(
                    f"Fold {fold}/{policy}/{coverage}: undefined",
                    not retained.any()
                    and np.isnan(
                        result["achieved_coverage"]
                    )
                )

                estimated_risk = np.nan

            selections[policy] = result

            coverage_rows.append({
                "outer_fold": fold,
                "policy": policy,
                "coverage_target": coverage,
                "eligible_records": result["eligible_records"],
                "required_records": expected_required,
                "maximum_coverage": result["maximum_coverage"],
                "feasible": result["feasible"],
                "achieved_coverage": result["achieved_coverage"],
                "mean_estimated_risk": estimated_risk,
                "evaluation_role": "SYNTHETIC_ONLY"
            })

            for i in range(4):

                decision_rows.append({
                    "outer_fold": fold,
                    "syntheticID": ids[i],
                    "policy": policy,
                    "coverage_target": coverage,
                    "selection_valid": result["selection_valid"],
                    "retained": bool(retained[i]),
                    "final_action": result["final_action"][i]
                })

        first = selections["S04"]
        second = selections["S05"]

        check(
            f"Fold {fold}/{coverage}: matched feasibility",
            first["feasible"] == second["feasible"]
        )

        check(
            f"Fold {fold}/{coverage}: matched budget",
            first["retained"].sum()
            == second["retained"].sum()
        )

        comparison_rows.append({
            "outer_fold": fold,
            "coverage_target": coverage,
            "feasible": first["feasible"],
            "required_records": first["required_records"],
            "matched_retention_count": True
        })

    print(
        f"Fold {fold} | Candidates=PASS | "
        f"Automated eligible={int((fm | pm).sum())}/4 "
        "| Matched policies=PASS"
    )


# ----------------------------------------------------------
# 9. Unauthorized policy roles remain blocked
# ----------------------------------------------------------

for role in ["calibration", "test", "outer_test"]:

    check(
        f"Selective policy rejects {role}",
        rejected(
            lambda: choose_actions(
                np.array([0.1, np.nan, 0.3, np.nan]),
                np.array([0.4, 0.2, 0.3, np.nan]),
                fine_mask,
                parent_mask,
                fixture_ids,
                "S04",
                role
            )
        )
    )

    check(
        f"Coverage budget rejects {role}",
        rejected(
            lambda: apply_coverage_budget(
                controlled, 0.8, role
            )
        )
    )


# ----------------------------------------------------------
# 10. Artifact preservation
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
# 11. Save integration outputs
# ----------------------------------------------------------

save_csv(
    TABLES / "04A_synthetic_hierarchical_candidates.csv",
    candidate_rows
)

save_csv(
    VALIDATED / "04A_candidate_derived_action_risks.csv",
    risk_rows
)

save_csv(
    TABLES / "04A_synthetic_coverage_profiles.csv",
    coverage_rows
)

save_csv(
    TABLES / "04A_matched_policy_comparisons.csv",
    comparison_rows
)

save_csv(
    VALIDATED / "04A_synthetic_policy_decisions.csv",
    decision_rows
)

save_csv(
    TABLES / "04A_validation_checks.csv",
    CHECKS
)

save_json(
    CONFIG / "04A_integrated_selective_policy_contract.json",
    {
        "research_name": "DSHC",
        "primary_classifier": "B02",
        "primary_defect_predictor": "D02",
        "primary_comparison": ["S04", "S05"],
        "primary_coverage": 0.8,
        "candidate_utility": "dshc_selective_policy_v2.py",
        "classification_threshold": 0.5,
        "candidate_derived_eligibility_validated": True,
        "minimum_risk_selection_validated": True,
        "matched_coverage_validated": True,
        "infeasible_coverage_handling_validated": True,
        "controlled_synthetic_risk": controlled_risk,
        "gold_operational_inputs": False,
        "independent_prediction_authorized": False,
        "additional_training_authorized": False,
        "reserved_calibration_access_authorized": False,
        "outer_test_access_authorized": False,
        "hypotheses_tested": False,
        "source_artifacts": SOURCES
    }
)

save_json(
    VALIDATED /
    "04A_integrated_selective_policy_manifest.json",
    {
        "status": "COMPLETED",
        "frozen_artifacts_verified": 422,
        "synthetic_candidate_slots": len(candidate_rows),
        "action_risk_slots": len(risk_rows),
        "policy_evaluations": len(coverage_rows),
        "matched_policy_comparisons": len(comparison_rows),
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
# 12. Compact summary
# ----------------------------------------------------------

print("\n" + "=" * 72)
print("04A | FINAL INTEGRATED SELECTIVE POLICY SUMMARY")
print("=" * 72)

print("Frozen artifacts verified    : 422")
print(f"Synthetic candidate slots    : {len(candidate_rows)}")
print(f"Action risk slots            : {len(risk_rows)}")
print(f"Policy evaluations           : {len(coverage_rows)}")
print(
    "Feasible evaluations         :",
    sum(row["feasible"] for row in coverage_rows)
)
print(
    "Infeasible evaluations       :",
    sum(not row["feasible"] for row in coverage_rows)
)
print(f"Matched policy comparisons   : {len(comparison_rows)}")
print(f"Controlled fixture risk      : {controlled_risk:.4f}")
print(f"Validation checks            : {len(CHECKS)}")
print("Failed validation checks     : 0")

print("\nRESEARCH STATUS")
print("Frozen candidate utility     : REUSED")
print("Candidate-derived eligibility: VALIDATED")
print("Matched action availability  : VALIDATED")
print("Minimum-risk selection       : VALIDATED")
print("Coverage infeasibility       : VALIDATED")
print("Controlled synthetic loss    : VALIDATED")
print("Primary S04/S05 comparison   : PRESERVED")
print("Primary coverage target      : 80% PRESERVED")
print("Additional model training    : NO")
print("Independent evaluation       : BLOCKED")
print("Primary hypothesis H3        : UNTESTED")
print("Reserved calibration access  : BLOCKED")
print("Outer test access            : BLOCKED")
print("Frozen artifacts modified    : NO")

print("\n" + "=" * 72)
print("04A | INTEGRATED SELECTIVE POLICY COMPLETED")
print("=" * 72)
