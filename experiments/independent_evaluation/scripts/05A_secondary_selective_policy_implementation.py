import hashlib
import json
import math
import sys

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path.cwd()
WORK = ROOT / "experiments/independent_evaluation"

ERROR = ROOT / "experiments/error_prediction"
SELECTIVE = ROOT / "experiments/selective_classification"

FROZEN = (
    ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"
)

CONFIG = WORK / "configs"
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"

sys.path.insert(0, str(ERROR / "scripts"))
sys.path.insert(0, str(SELECTIVE / "scripts"))

from dshc_selective_decision import (
    apply_coverage_budget
)

CHECKS = []
SOURCES = {}
SAVED = []

COVERAGES = [0.20, 0.50, 0.80, 1.00]

SECONDARY = [
    "S01",
    "S02",
    "S03",
    "AR01_FINE_ONLY",
    "AR03_FINE_ONLY"
]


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


def extract_hashes(value, aliases):

    results = []

    if isinstance(value, dict):

        for name in [
            value.get("path"),
            value.get("model_path"),
            value.get("relative_path")
        ]:

            if isinstance(name, str) and name in aliases:

                for key in ["sha256", "model_sha256"]:

                    digest = value.get(key)

                    if isinstance(digest, str):
                        results.append(digest)

        for key, item in value.items():

            if key in aliases and isinstance(item, str):

                if len(item) == 64:
                    results.append(item)

            results.extend(
                extract_hashes(item, aliases)
            )

    elif isinstance(value, list):

        for item in value:

            results.extend(
                extract_hashes(item, aliases)
            )

    return results


def verified_manifest(name):

    path = VALIDATED / name

    register(path)

    manifest = json.loads(path.read_text())

    return {
        item["path"]: item["sha256"]
        for item in manifest["artifacts"]
    }


def verified_csv(path, inventory, **kwargs):

    register(path)

    check(
        f"Previous output checksum: {path.name}",
        inventory[relative(path)] == sha256(path)
    )

    return pd.read_csv(path, **kwargs)


# ----------------------------------------------------------
# FINE-only synthetic decision interface
# ----------------------------------------------------------

def fine_only_decision(
    scores,
    eligible,
    ids,
    policy,
    role="synthetic"
):

    if role != "synthetic":

        raise PermissionError(
            "Independent selective execution prohibited."
        )

    if policy not in SECONDARY:

        raise ValueError(
            "Unknown secondary policy."
        )

    scores = np.asarray(scores, dtype=float)
    eligible = np.asarray(eligible, dtype=bool)
    ids = np.asarray(ids, dtype=str)

    n = len(ids)

    if scores.shape != (n,) or eligible.shape != (n,):
        raise ValueError("Input dimension mismatch.")

    if len(set(ids)) != n:
        raise ValueError("Duplicate identifiers.")

    if not np.isfinite(scores[eligible]).all():
        raise ValueError("Invalid eligible risks.")

    if not (
        (scores[eligible] >= 0)
        & (scores[eligible] <= 1)
    ).all():
        raise ValueError("Risk outside [0, 1].")

    preferred_risk = np.full(n, np.nan)
    preferred_risk[eligible] = scores[eligible]

    preferred_action = np.full(
        n, "REVIEW", dtype="<U6"
    )

    preferred_action[eligible] = "FINE"

    return {
        "policy": policy,
        "role": role,
        "requirement_ids": ids,
        "preferred_action": preferred_action,
        "preferred_risk": preferred_risk,
        "fine_eligible": eligible.copy(),
        "parent_eligible": np.zeros(n, dtype=bool),
        "automated_eligible": eligible.copy()
    }


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
print("05A | SECONDARY SELECTIVE POLICY IMPLEMENTATION")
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
# 2. Recover previous contracts
# ----------------------------------------------------------

inventory05 = verified_manifest(
    "05_secondary_policy_calibration_manifest.json"
)

inventory03A = verified_manifest(
    "03A_operational_feature_reconstruction_manifest.json"
)

inventory04A = verified_manifest(
    "04A_integrated_selective_policy_manifest.json"
)

contract_path = (
    CONFIG / "05_secondary_policy_calibration_contract.json"
)

register(contract_path)

check(
    "Previous scientific contract checksum",
    inventory05[relative(contract_path)]
    == sha256(contract_path)
)

contract = json.loads(contract_path.read_text())

check(
    "Primary policy comparison preserved",
    contract["primary_comparison"] == ["S04", "S05"]
    and contract["primary_coverage"] == 0.8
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

strategy_evidence = verified_csv(
    TABLES / "05_secondary_strategy_evidence.csv",
    inventory05
)

check(
    "All six original strategies recovered",
    set(strategy_evidence["strategy_id"]) ==
    {"S00", "S01", "S02", "S03", "S04", "S05"}
)


# ----------------------------------------------------------
# 3. Recover synthetic prediction inputs
# ----------------------------------------------------------

error_predictions = verified_csv(
    VALIDATED / "03A_synthetic_error_predictions.csv",
    inventory03A
)

action_risks = verified_csv(
    VALIDATED / "04A_candidate_derived_action_risks.csv",
    inventory04A
)

candidates = verified_csv(
    TABLES / "04A_synthetic_hierarchical_candidates.csv",
    inventory04A,
    keep_default_na=False
)

primary_profiles = verified_csv(
    TABLES / "04A_synthetic_coverage_profiles.csv",
    inventory04A
)

taxonomy_path, = FROZEN.rglob(
    "03_hierarchical_taxonomy.json"
)

register(taxonomy_path)

taxonomy = json.loads(
    taxonomy_path.read_text()
)

child_labels = taxonomy["child_labels"]

child_columns = taxonomy["child_target_columns"]

check(
    "Frozen child-only output schema",
    len(child_labels) == 40
    and child_columns == [
        f"child__{label}"
        for label in child_labels
    ]
)


# ----------------------------------------------------------
# 4. Recover E00 historical model provenance
# ----------------------------------------------------------

historical = []

for path in sorted(
    (ERROR / "outputs/validated")
    .rglob("*manifest*.json")
):

    register(path)

    historical.append(
        json.loads(path.read_text())
    )

utility_path = (
    ERROR / "scripts/dshc_error_estimator.py"
)

register(utility_path)

from dshc_error_estimator import ErrorEstimator

e00_registry = []
coverage_rows = []
decision_rows = []
reference_rows = []
comparison_rows = []
guard_rows = []


# ----------------------------------------------------------
# 5. Secondary policy execution
# ----------------------------------------------------------

for fold in [1, 2, 3]:

    ids = np.array([
        f"synthetic_{i}" for i in range(4)
    ])

    features = verified_csv(
        VALIDATED /
        f"03A_E03_fold_{fold}_synthetic_features.csv",
        inventory03A
    )

    check(
        f"Fold {fold}: feature identities",
        features["syntheticID"].tolist()
        == ids.tolist()
    )

    p = features[[
        f"prob__{column}"
        for column in child_columns
    ]].to_numpy(dtype=float)

    child_sets = [
        {
            label
            for label, selected in zip(
                child_labels, row >= 0.5
            )
            if selected
        }
        for row in p
    ]

    eligible = np.array([
        bool(labels) for labels in child_sets
    ])

    candidate = (
        candidates.loc[
            candidates["outer_fold"].eq(fold)
        ]
        .set_index("syntheticID")
        .loc[ids]
    )

    fine_sets = [
        set(value.split(";"))
        if value else set()
        for value in candidate["fine_candidate"]
    ]

    check(
        f"Fold {fold}: shared FINE eligibility",
        np.array_equal(
            eligible,
            [bool(labels) for labels in fine_sets]
        )
    )

    # ------------------------------------------------------
    # 6. S00 nonselective reference
    # ------------------------------------------------------

    reference_rows.append({
        "outer_fold": fold,
        "policy": "S00",
        "records": 4,
        "forced_classifier_outputs": 4,
        "nonempty_outputs": int(eligible.sum()),
        "empty_outputs": int((~eligible).sum()),
        "valid_automated_coverage": float(eligible.mean()),
        "nominal_full_population_reference": True,
        "risk_evaluated": False
    })

    # ------------------------------------------------------
    # 7. Recover and execute original E00 model
    # ------------------------------------------------------

    path = (
        ERROR / "models/E00" /
        f"03_E00_outer_{fold:02d}.joblib"
    )

    register(path)

    aliases = {
        relative(path),
        str(path),
        str(path.relative_to(ERROR))
    }

    digests = []

    for source in historical:

        digests.extend(
            extract_hashes(source, aliases)
        )

    check(
        f"E00/Fold {fold}: historical model checksum",
        len(digests) > 0
        and all(
            digest == sha256(path)
            for digest in digests
        )
    )

    model = joblib.load(path)

    check(
        f"E00/Fold {fold}: original fitted identity",
        isinstance(model, ErrorEstimator)
        and model.estimator_id == "E00"
        and model.outer_fold == fold
        and model.fitted
        and not model.oracle_only
    )

    check(
        f"E00/Fold {fold}: one registered feature",
        len(model.feature_columns) == 1
        and model.feature_columns[0] in features.columns
    )

    e00 = model.predict_proba(
        features[model.feature_columns],
        role="synthetic",
        outer_fold=fold
    )

    e00_registry.append({
        "outer_fold": fold,
        "model_path": relative(path),
        "model_sha256": sha256(path),
        "feature": model.feature_columns[0],
        "status": "VERIFIED"
    })

    errors = (
        error_predictions.loc[
            error_predictions["outer_fold"].eq(fold)
        ]
        .set_index("syntheticID")
        .loc[ids]
    )

    risk_sources = {
        "S01": e00,
        "S02": errors["E03_probability"].to_numpy(),
        "S03": errors["E04_probability"].to_numpy()
    }

    for model_id in ["AR01", "AR03"]:

        subset = (
            action_risks.loc[
                action_risks["outer_fold"].eq(fold)
                & action_risks["model_id"].eq(model_id)
            ]
            .set_index("syntheticID")
            .loc[ids]
        )

        risk = subset["clipped_risk"].to_numpy(
            dtype=float
        )

        check(
            f"Fold {fold}/{model_id}: matched availability",
            np.array_equal(
                np.isnan(risk), ~eligible
            )
        )

        risk_sources[
            f"{model_id}_FINE_ONLY"
        ] = risk

    selections = {}

    # ------------------------------------------------------
    # 8. Matched child-only and FINE-only policies
    # ------------------------------------------------------

    for policy, risk_scores in risk_sources.items():

        decision = fine_only_decision(
            risk_scores,
            eligible,
            ids,
            policy
        )

        for coverage in COVERAGES:

            result = apply_coverage_budget(
                decision,
                coverage,
                "synthetic"
            )

            repeated = apply_coverage_budget(
                decision,
                coverage,
                "synthetic"
            )

            check(
                f"Fold {fold}/{policy}/{coverage}: retention",
                np.array_equal(
                    result["retained"],
                    repeated["retained"]
                )
            )

            check(
                f"Fold {fold}/{policy}/{coverage}: budget",
                result["required_records"]
                == math.ceil(coverage * len(ids))
            )

            check(
                f"Fold {fold}/{policy}/{coverage}: no backoff",
                not np.any(
                    result["final_action"] == "PARENT"
                )
            )

            retained = result["retained"]

            if result["feasible"]:

                mean_score = float(
                    decision["preferred_risk"][retained].mean()
                )

                check(
                    f"Fold {fold}/{policy}/{coverage}: count",
                    retained.sum()
                    == result["required_records"]
                )

            else:

                mean_score = np.nan

                check(
                    f"Fold {fold}/{policy}/{coverage}: undefined",
                    np.isnan(result["achieved_coverage"])
                    and not retained.any()
                )

            selections[(policy, coverage)] = result

            coverage_rows.append({
                "outer_fold": fold,
                "policy": policy,
                "coverage_target": coverage,
                "eligible_records": result["eligible_records"],
                "required_records": result["required_records"],
                "feasible": result["feasible"],
                "achieved_coverage": result["achieved_coverage"],
                "mean_ranking_score": mean_score,
                "evaluation_role": "SYNTHETIC_ONLY"
            })

            for i in range(len(ids)):

                permitted_set = (
                    fine_sets[i]
                    if policy.endswith("FINE_ONLY")
                    else child_sets[i]
                )

                emitted = (
                    permitted_set
                    if retained[i]
                    else set()
                )

                if not policy.endswith("FINE_ONLY"):

                    check(
                        f"Fold {fold}/{policy}/{coverage}/{i}: child-only",
                        emitted <= set(child_labels)
                    )

                decision_rows.append({
                    "outer_fold": fold,
                    "syntheticID": ids[i],
                    "policy": policy,
                    "coverage_target": coverage,
                    "selection_valid": result["selection_valid"],
                    "retained": bool(retained[i]),
                    "predicted_labels": ";".join(
                        sorted(emitted)
                    )
                })

        # Unauthorized empirical policy execution rejected.

        for role in ["calibration", "test", "outer_test"]:

            rejected = False

            try:

                fine_only_decision(
                    risk_scores,
                    eligible,
                    ids,
                    policy,
                    role
                )

            except PermissionError:

                rejected = True

            check(
                f"Fold {fold}/{policy}: reject {role}",
                rejected
            )

            guard_rows.append({
                "outer_fold": fold,
                "policy": policy,
                "role": role,
                "status": "REJECTED"
            })

    # ------------------------------------------------------
    # 9. Compare secondary policy coverage feasibility
    # ------------------------------------------------------

    registered_pairs = [
        ("S02", "S03"),
        ("S02", "S04"),
        ("S03", "S05"),
        ("AR01_FINE_ONLY", "S04"),
        ("AR03_FINE_ONLY", "S05")
    ]

    for left, right in registered_pairs:

        for coverage in COVERAGES:

            first = selections[(left, coverage)]

            if right in ["S04", "S05"]:

                subset = primary_profiles.loc[
                    primary_profiles["outer_fold"].eq(fold)
                    & primary_profiles["policy"].eq(right)
                    & np.isclose(
                        primary_profiles["coverage_target"],
                        coverage
                    )
                ]

                check(
                    "Unique primary policy comparison",
                    len(subset) == 1
                )

                right_feasible = bool(
                    subset.iloc[0]["feasible"]
                )

            else:

                right_feasible = selections[
                    (right, coverage)
                ]["feasible"]

                check(
                    f"Fold {fold}/{coverage}: child-only availability",
                    first["feasible"] == right_feasible
                )

            comparison_rows.append({
                "outer_fold": fold,
                "reference": left,
                "comparison": right,
                "coverage_target": coverage,
                "reference_feasible": first["feasible"],
                "comparison_feasible": right_feasible,
                "jointly_feasible": (
                    first["feasible"]
                    and right_feasible
                ),
                "empirical_risk_compared": False
            })

    print(
        f"Fold {fold} | E00=PASS | "
        "Secondary policies=PASS"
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
        f"Inherited artifact preserved: {source}",
        sha256(ROOT / source) == expected
    )


# ----------------------------------------------------------
# 11. Save outputs
# ----------------------------------------------------------

save_csv(
    TABLES / "05A_E00_model_register.csv",
    e00_registry
)

save_csv(
    TABLES / "05A_nonselective_reference_profiles.csv",
    reference_rows
)

save_csv(
    TABLES / "05A_secondary_coverage_profiles.csv",
    coverage_rows
)

save_csv(
    TABLES / "05A_secondary_policy_comparisons.csv",
    comparison_rows
)

save_csv(
    TABLES / "05A_secondary_policy_guard_checks.csv",
    guard_rows
)

save_csv(
    VALIDATED / "05A_synthetic_secondary_decisions.csv",
    decision_rows
)

save_csv(
    TABLES / "05A_validation_checks.csv",
    CHECKS
)

save_json(
    CONFIG / "05A_secondary_selective_policy_contract.json",
    {
        "research_name": "DSHC",
        "registered_strategies": [
            "S00", "S01", "S02", "S03", "S04", "S05"
        ],
        "additional_ablations": [
            "AR01_FINE_ONLY",
            "AR03_FINE_ONLY"
        ],
        "primary_comparison": ["S04", "S05"],
        "primary_coverage": 0.8,
        "E00_model_registry": e00_registry,
        "child_only_policy_implementation": True,
        "fine_only_ablation_implementation": True,
        "synthetic_secondary_policy_validation": True,
        "empty_nonselective_predictions_unit_loss": True,
        "empirical_nonselective_loss_evaluated": False,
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
    "05A_secondary_selective_policy_manifest.json",
    {
        "status": "COMPLETED",
        "frozen_artifacts_verified": 422,
        "E00_models_verified": len(e00_registry),
        "secondary_policy_evaluations": len(coverage_rows),
        "paired_strategy_comparisons": len(comparison_rows),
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
print("05A | FINAL SECONDARY SELECTIVE POLICY SUMMARY")
print("=" * 72)

print("Frozen artifacts verified    : 422")
print(f"Original E00 models recovered : {len(e00_registry)}/3")
print("Registered selective policies: 6")
print("Additional FINE-only ablations: 2")
print(f"Nonselective reference profiles: {len(reference_rows)}")
print(f"Secondary policy evaluations : {len(coverage_rows)}")
print(
    "Feasible evaluations         :",
    sum(row["feasible"] for row in coverage_rows)
)
print(
    "Infeasible evaluations       :",
    sum(not row["feasible"] for row in coverage_rows)
)
print(f"Paired strategy comparisons   : {len(comparison_rows)}")
print(f"Unauthorized role checks      : {len(guard_rows)}")
print(f"Validation checks            : {len(CHECKS)}")
print("Failed validation checks     : 0")

print("\nRESEARCH STATUS")
print("Nonselective S00 reference   : SYNTHETIC VALIDATED")
print("Child-only S01-S03 policies  : IMPLEMENTED")
print("Primary S04/S05 policies     : PRESERVED")
print("FINE-only ablations          : IMPLEMENTED")
print("Matched coverage             : VALIDATED")
print("Common-range AURC            : PENDING")
print("Probability recalibration    : PENDING")
print("Additional model training    : NO")
print("Independent evaluation       : BLOCKED")
print("Formal hypothesis testing    : BLOCKED")
print("Reserved calibration access  : BLOCKED")
print("Outer test access            : BLOCKED")
print("Frozen artifacts modified    : NO")

print("\n" + "=" * 72)
print("05A | SECONDARY SELECTIVE POLICY COMPLETED")
print("=" * 72)
