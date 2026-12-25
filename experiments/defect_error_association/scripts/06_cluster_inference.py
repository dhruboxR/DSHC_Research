from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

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
print("06 | CLUSTER-AWARE STATISTICAL INFERENCE")
print("=" * 72)

# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

for directory in [BASE / "outputs/validated", V]:

    for path in sorted(directory.glob("*manifest.json")):

        if directory == V and path.name.startswith("06_"):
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

            assert sha256(ROOT / relative) == expected

            if relative in VERIFIED:
                assert VERIFIED[relative] == expected

            VERIFIED[relative] = expected

release_path = FREEZE / "DSHC_v1_release_manifest.json"
release = read_json(release_path)
release_hash = sha256(release_path)

initial = read_json(V / "00_phase5_workspace_manifest.json")

check(
    "Original frozen release unchanged",
    release_hash == initial["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:

    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check("Frozen artifact count", len(release["artifacts"]) == 422)

authorization = read_json(C / "00_phase5_authorization.json")

check(
    "Development implementation authorized",
    authorization["development_implementation_allowed"]
)

check(
    "Reserved partitions and formal testing blocked",
    not authorization["formal_hypothesis_testing_allowed"]
    and not authorization["outer_test_access_allowed"]
    and not authorization["reserved_calibration_access_allowed"]
)

previous = read_json(
    V / "05_adjusted_association_manifest.json"
)

check(
    "Adjusted regression implementation completed",
    previous["adjusted_model_implementation_completed"]
)

check(
    "Separation detection validated",
    previous["separation_detection_validated"]
)

# ============================================================
# 2. REUSABLE CLUSTER BOOTSTRAP MODULE
# ============================================================

module_path = WORK / "scripts/dshc_association_inference.py"

module_code = '''
import numpy as np
import pandas as pd

from dshc_adjusted_association import fit_adjusted


def prepare_clusters(frame):

    required = {"outer_fold", "leakage_group"}

    if not required <= set(frame.columns):
        raise ValueError("Missing cluster metadata")

    if frame[list(required)].isna().any().any():
        raise ValueError("Missing cluster identifiers")

    frame = frame.reset_index(drop=True)

    # Each component must belong to exactly one
    # outer evaluation fold.
    #
    # Repeated development OOF slots must not be passed
    # directly to this inference procedure.

    membership = (
        frame.groupby("leakage_group")["outer_fold"]
        .nunique()
    )

    if membership.gt(1).any():
        raise ValueError(
            "Components span multiple outer folds"
        )

    if "requirementID" in frame.columns:

        if not frame["requirementID"].is_unique:
            raise ValueError(
                "Duplicate evaluation requirement IDs"
            )

    clusters = {}

    for fold, subset in frame.groupby("outer_fold"):

        groups = []

        for _, group in subset.groupby(
            "leakage_group", sort=True
        ):

            groups.append(
                group.index.to_numpy(dtype=int)
            )

        if len(groups) < 2:
            raise ValueError(
                "Insufficient clusters within fold"
            )

        clusters[fold] = groups

    return frame, clusters


def draw_cluster_indices(clusters, rng):

    sampled = []

    for fold in sorted(clusters):

        groups = clusters[fold]

        selections = rng.integers(
            0, len(groups), size=len(groups)
        )

        sampled.extend(
            groups[index] for index in selections
        )

    return np.concatenate(sampled)


def bootstrap_scalar(
    frame,
    statistic,
    replicates=10000,
    seed=2026,
    minimum_valid_fraction=0.95,
    confidence=0.95,
    adjusted_confidence=1 - 0.05 / 3
):

    frame, clusters = prepare_clusters(frame)

    if replicates < 1:
        raise ValueError("Invalid replicate count")

    point = float(statistic(frame))

    if not np.isfinite(point):

        return {
            "status": "POINT_ESTIMATE_INFEASIBLE",
            "point_estimate": None,
            "valid_replicates": 0,
            "requested_replicates": replicates,
            "valid_fraction": 0.0
        }

    rng = np.random.default_rng(seed)

    estimates = []

    for _ in range(replicates):

        indices = draw_cluster_indices(
            clusters, rng
        )

        sample = frame.iloc[indices]

        value = float(statistic(sample))

        if np.isfinite(value):
            estimates.append(value)

    values = np.asarray(estimates, dtype=float)

    valid_fraction = len(values) / replicates

    result = {
        "point_estimate": point,
        "valid_replicates": len(values),
        "requested_replicates": replicates,
        "valid_fraction": valid_fraction
    }

    if valid_fraction < minimum_valid_fraction:

        result["status"] = "INSUFFICIENT_VALID_REPLICATES"
        return result

    alpha = 1 - confidence
    adjusted_alpha = 1 - adjusted_confidence

    ci = np.quantile(
        values,
        [alpha / 2, 1 - alpha / 2]
    )

    adjusted_ci = np.quantile(
        values,
        [
            adjusted_alpha / 2,
            1 - adjusted_alpha / 2
        ]
    )

    result.update({
        "status": "ESTIMABLE",
        "confidence": confidence,
        "ci_lower": float(ci[0]),
        "ci_upper": float(ci[1]),
        "adjusted_confidence": adjusted_confidence,
        "adjusted_ci_lower": float(adjusted_ci[0]),
        "adjusted_ci_upper": float(adjusted_ci[1])
    })

    return result


def adjusted_risk_difference(
    frame,
    exposure,
    outcome,
    controls
):

    result = fit_adjusted(
        frame=frame,
        exposure=exposure,
        outcome=outcome,
        controls=controls,
        fold_indicators=True
    )

    if result["status"] != "ESTIMABLE":
        return np.nan

    return float(result["risk_difference"])


def unadjusted_risk_difference(
    frame,
    exposure,
    outcome
):

    exposed = frame.loc[
        frame[exposure].eq(1), outcome
    ]

    unexposed = frame.loc[
        frame[exposure].eq(0), outcome
    ]

    if len(exposed) == 0 or len(unexposed) == 0:
        return np.nan

    return float(exposed.mean() - unexposed.mean())
'''

module_path.write_text(module_code.strip() + "\n")
SAVED.append(module_path)

from dshc_association_inference import (
    prepare_clusters,
    draw_cluster_indices,
    bootstrap_scalar,
    adjusted_risk_difference,
    unadjusted_risk_difference
)

# ============================================================
# 3. SYNTHETIC CLUSTER DATA
# ============================================================

rng = np.random.default_rng(2026)

rows = []

for fold in [1, 2, 3]:

    for component in range(12):

        component_effect = rng.normal(0, 0.4)

        size = 12 + component % 5

        for record in range(size):

            exposure = record % 2
            control = rng.normal()

            logit = (
                -0.7
                + 0.65 * exposure
                + 0.4 * control
                + component_effect
            )

            probability = 1 / (1 + np.exp(-logit))

            rows.append({
                "outer_fold": fold,
                "leakage_group": f"{fold}_{component}",
                "requirementID":
                    f"{fold}_{component}_{record}",
                "defect": exposure,
                "control": control,
                "error": int(
                    rng.random() < probability
                )
            })

synthetic = pd.DataFrame(rows)

prepared, clusters = prepare_clusters(synthetic)

check(
    "Three synthetic fold strata",
    len(clusters) == 3
)

check(
    "Thirty-six synthetic components",
    sum(map(len, clusters.values())) == 36
)

# ============================================================
# 4. CLUSTER RESAMPLING TESTS
# ============================================================

test_rng = np.random.default_rng(2026)

for iteration in range(20):

    indices = draw_cluster_indices(clusters, test_rng)

    sample = prepared.iloc[indices]

    check(
        f"Replicate {iteration}: all folds retained",
        set(sample["outer_fold"]) == {1, 2, 3}
    )

    for fold in [1, 2, 3]:

        component_sizes = (
            prepared.loc[
                prepared["outer_fold"].eq(fold)
            ]
            .groupby("leakage_group")
            .size()
        )

        sampled_sizes = (
            sample.loc[
                sample["outer_fold"].eq(fold)
            ]
            .groupby("leakage_group")
            .size()
        )

        multiplicity = (
            sampled_sizes
            / component_sizes.loc[sampled_sizes.index]
        )

        check(
            f"Replicate {iteration}/Fold {fold}: intact clusters",
            np.allclose(
                multiplicity,
                np.round(multiplicity)
            )
            and np.isclose(multiplicity.sum(), 12)
        )

        for group, multiplicity_value in multiplicity.items():

            original_ids = prepared.loc[
                prepared["leakage_group"].eq(group),
                "requirementID"
            ]

            sampled_ids = sample.loc[
                sample["leakage_group"].eq(group),
                "requirementID"
            ].value_counts()

            check(
                f"Replicate {iteration}/{group}: row integrity",
                set(sampled_ids.index) == set(original_ids)
                and sampled_ids.eq(
                    int(multiplicity_value)
                ).all()
            )

# ============================================================
# 5. SYNTHETIC BOOTSTRAP VALIDATION
# ============================================================

def unadjusted_statistic(frame):

    return unadjusted_risk_difference(
        frame,
        exposure="defect",
        outcome="error"
    )


def adjusted_statistic(frame):

    return adjusted_risk_difference(
        frame,
        exposure="defect",
        outcome="error",
        controls=["control"]
    )


# Full replicate-budget test using the inexpensive
# unadjusted synthetic statistic.

unadjusted = bootstrap_scalar(
    synthetic,
    unadjusted_statistic,
    replicates=10000,
    seed=2026
)

check(
    "Full synthetic bootstrap estimable",
    unadjusted["status"] == "ESTIMABLE"
)

check(
    "All 10000 synthetic replicates valid",
    unadjusted["valid_replicates"] == 10000
)

check(
    "Adjusted interval contains ordinary interval",
    unadjusted["adjusted_ci_lower"]
    <= unadjusted["ci_lower"]
    and unadjusted["adjusted_ci_upper"]
    >= unadjusted["ci_upper"]
)

# Smaller implementation test for the more expensive
# regression-refitting bootstrap.

adjusted = bootstrap_scalar(
    synthetic,
    adjusted_statistic,
    replicates=100,
    seed=2026
)

check(
    "Synthetic adjusted bootstrap estimable",
    adjusted["status"] == "ESTIMABLE"
)

check(
    "Synthetic adjusted estimate finite",
    np.isfinite(adjusted["point_estimate"])
)

first = bootstrap_scalar(
    synthetic,
    unadjusted_statistic,
    replicates=100,
    seed=2026
)

second = bootstrap_scalar(
    synthetic,
    unadjusted_statistic,
    replicates=100,
    seed=2026
)

check(
    "Bootstrap reproducibility",
    first == second
)

# ============================================================
# 6. FAILURE-MODE VALIDATION
# ============================================================

# Infeasible point estimate.

infeasible = bootstrap_scalar(
    synthetic,
    lambda frame: np.nan,
    replicates=100
)

check(
    "Infeasible point estimate handled",
    infeasible["status"]
    == "POINT_ESTIMATE_INFEASIBLE"
)

# Deterministic insufficient-replicate test.

calls = {"count": 0}


def unstable_statistic(frame):

    calls["count"] += 1

    if calls["count"] <= 51:
        return 0.1

    return np.nan


unstable = bootstrap_scalar(
    synthetic,
    unstable_statistic,
    replicates=100
)

check(
    "Insufficient valid replicates rejected",
    unstable["status"]
    == "INSUFFICIENT_VALID_REPLICATES"
)

# Repeated development components across folds.

invalid = synthetic.copy()

invalid.loc[
    invalid["outer_fold"].eq(2),
    "leakage_group"
] = "1_0"

rejected = False

try:
    prepare_clusters(invalid)

except ValueError:
    rejected = True

check(
    "Cross-fold component contamination rejected",
    rejected
)

# Duplicate evaluation records.

invalid = pd.concat([
    synthetic,
    synthetic.iloc[[0]]
], ignore_index=True)

rejected = False

try:
    prepare_clusters(invalid)

except ValueError:
    rejected = True

check(
    "Repeated evaluation identifiers rejected",
    rejected
)

# ============================================================
# 7. SEPARATION FEASIBILITY REGISTER
# ============================================================

structural = pd.read_csv(
    T / "05_structural_separation_diagnostics.csv"
)

check(
    "Structural error count reproduced",
    structural["training_absent_gold_records"].sum() == 48
    and structural["errors"].sum() == 48
    and structural["correct"].sum() == 0
)

register = [
    {
        "analysis": "A01",
        "role": "Unadjusted descriptive comparison",
        "development_status": "ESTIMABLE"
    },
    {
        "analysis": "A02",
        "role": "Primary adjusted association",
        "development_status": "QUASI_COMPLETE_SEPARATION"
    },
    {
        "analysis": "A03",
        "role": "Adjusted sensitivity",
        "development_status": "QUASI_COMPLETE_SEPARATION"
    },
    {
        "analysis": "Penalized regression",
        "role": "Separate sensitivity candidate",
        "development_status": "PENDING_PROTOCOL_REVIEW"
    },
    {
        "analysis": "Supported-label population",
        "role": "Restricted-population sensitivity",
        "development_status": "PENDING_IMPLEMENTATION"
    }
]

save_csv(
    T / "06_association_feasibility_register.csv",
    register
)

# ============================================================
# 8. INFERENCE CONTRACT
# ============================================================

contract = {
    "primary_estimand": "Adjusted marginal risk difference",
    "primary_model": "A02",
    "bootstrap_replicates": 10000,
    "random_seed": 2026,
    "resampling_unit": "Whole leakage component",
    "stratification": "Outer evaluation fold",
    "ordinary_confidence_level": 0.95,
    "primary_family_size": 3,
    "bonferroni_confidence_level": 1 - 0.05 / 3,
    "minimum_valid_replicate_fraction": 0.95,
    "refit_association_model_each_replicate": True,
    "base_classifiers_refitted_each_replicate": False,
    "infeasible_point_estimate_policy": "No interval reported",
    "invalid_replicate_policy": "Exclude and report count",
    "insufficient_valid_replicate_policy": "No interval reported",
    "repeated_development_slots_allowed": False,
    "primary_practical_rd_threshold": 0.03,
    "automatic_penalized_fallback": False,
    "synthetic_validation_only": True,
    "formal_hypothesis_testing_performed": False,
    "outer_test_access": False,
    "reserved_calibration_access": False
}

save_json(
    C / "06_cluster_inference_contract.json",
    contract
)

save_json(
    V / "06_synthetic_bootstrap_results.json",
    {
        "synthetic_records": len(synthetic),
        "synthetic_components": 36,
        "unadjusted_bootstrap": unadjusted,
        "adjusted_bootstrap": adjusted,
        "actual_research_inference_performed": False
    }
)

# ============================================================
# 9. ARTIFACT PRESERVATION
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
    T / "06_cluster_inference_validation_checks.csv",
    CHECKS
)

# ============================================================
# 10. FINAL MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",
    "phase": 5,
    "script": "06",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,
    "cluster_bootstrap_implemented": True,
    "synthetic_bootstrap_validated": True,
    "synthetic_unadjusted_replicates": 10000,
    "synthetic_adjusted_replicates": 100,
    "structural_separation_confirmed": True,
    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,
    "actual_research_inference_performed": False,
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
    V / "06_cluster_inference_manifest.json",
    manifest
)

# ============================================================
# 11. COMPACT TERMINAL SUMMARY
# ============================================================

report = f"""
========================================================================
06 | FINAL CLUSTER INFERENCE SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Synthetic components         : 36
Unadjusted bootstrap         : {unadjusted["valid_replicates"]}/10000
Adjusted bootstrap           : {adjusted["valid_replicates"]}/100
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

RESEARCH STATUS
Cluster bootstrap            : IMPLEMENTED
Whole-component resampling   : VALIDATED
Bootstrap reproducibility    : VALIDATED
Structural separation        : CONFIRMED
Primary adjusted analysis    : DEVELOPMENT INFEASIBLE
Actual statistical inference : NOT STARTED
Formal hypothesis testing    : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

print(report)

(
    OUT / "reports/06_cluster_inference_report.txt"
).write_text(report)
