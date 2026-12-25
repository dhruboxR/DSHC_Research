import hashlib
import json
import math
import sys

from fractions import Fraction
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


# ----------------------------------------------------------
# Reusable common-range AURC calculation
# ----------------------------------------------------------

def prepare_ranking(scores, losses, eligible, ids):

    scores = np.asarray(scores, dtype=float)
    losses = np.asarray(losses, dtype=float)
    eligible = np.asarray(eligible)
    ids = np.asarray(ids, dtype=str)

    n = len(ids)

    if n == 0 or len(set(ids)) != n:
        raise ValueError("Invalid evaluation identities.")

    if not all(
        values.shape == (n,)
        for values in [scores, losses, eligible]
    ):
        raise ValueError("Input shape mismatch.")

    if eligible.dtype != bool:
        raise ValueError("Boolean eligibility required.")

    for values in [scores, losses]:

        if not np.isfinite(values[eligible]).all():
            raise ValueError("Nonfinite eligible values.")

        if not (
            (values[eligible] >= 0)
            & (values[eligible] <= 1)
        ).all():
            raise ValueError("Values outside [0, 1].")

        if not np.isnan(values[~eligible]).all():
            raise ValueError(
                "Ineligible scores and losses must be NaN."
            )

    indices = np.flatnonzero(eligible)

    order = np.lexsort((
        ids[indices],
        scores[indices]
    ))

    ranking = indices[order]

    return {
        "records": n,
        "eligible_records": len(ranking),
        "ranked_losses": losses[ranking],
        "ids": ids
    }


def common_range_aurc(
    policy_inputs,
    coverage_grid,
    role
):

    if role != "synthetic":

        raise PermissionError(
            "Independent AURC evaluation prohibited."
        )

    if set(policy_inputs) != {"S04", "S05"}:
        raise ValueError("Matched S04/S05 inputs required.")

    grid = sorted(set(
        float(value) for value in coverage_grid
    ))

    if not grid or not all(
        0 < value <= 1 for value in grid
    ):
        raise ValueError("Invalid coverage grid.")

    rankings = {}

    for policy, folds in policy_inputs.items():

        rankings[policy] = {
            fold: prepare_ranking(**data)
            for fold, data in folds.items()
        }

    if set(rankings["S04"]) != set(rankings["S05"]):
        raise ValueError("Outer-fold mismatch.")

    for fold in rankings["S04"]:

        if not np.array_equal(
            rankings["S04"][fold]["ids"],
            rankings["S05"][fold]["ids"]
        ):
            raise ValueError("Unmatched evaluation IDs.")

        if not np.array_equal(
            policy_inputs["S04"][fold]["eligible"],
            policy_inputs["S05"][fold]["eligible"]
        ):
            raise ValueError("Unmatched action availability.")

    curve = []

    for coverage in grid:

        feasible = True
        pooled = {}

        for policy, folds in rankings.items():

            total_loss = 0.0
            total_retained = 0
            total_population = 0

            for fold, ranking in folds.items():

                required = math.ceil(
                    Fraction(str(coverage))
                    * ranking["records"]
                )

                if required > ranking["eligible_records"]:

                    feasible = False
                    break

                total_loss += float(
                    ranking["ranked_losses"][
                        :required
                    ].sum()
                )

                total_retained += required
                total_population += ranking["records"]

            if not feasible:
                break

            pooled[policy] = {
                "risk": total_loss / total_retained,
                "retained": total_retained,
                "achieved_coverage":
                    total_retained / total_population
            }

        if not feasible:
            continue

        curve.append({
            "coverage_target": coverage,
            "S04_risk": pooled["S04"]["risk"],
            "S05_risk": pooled["S05"]["risk"],
            "retained_records":
                pooled["S04"]["retained"],
            "achieved_coverage":
                pooled["S04"]["achieved_coverage"]
        })

    if len(curve) < 2:

        return {
            "feasible": False,
            "curve": curve,
            "S04_aurc": np.nan,
            "S05_aurc": np.nan,
            "aurc_difference": np.nan
        }

    frame = pd.DataFrame(curve)

    x = frame[
        "coverage_target"
    ].to_numpy(dtype=float)

    a04 = float(
        np.trapezoid(frame["S04_risk"], x=x)
    )

    a05 = float(
        np.trapezoid(frame["S05_risk"], x=x)
    )

    return {
        "feasible": True,
        "curve": curve,
        "minimum_coverage": float(x[0]),
        "maximum_coverage": float(x[-1]),
        "common_range_width": float(x[-1] - x[0]),
        "S04_aurc": a04,
        "S05_aurc": a05,
        "aurc_difference": a04 - a05
    }


# ----------------------------------------------------------
# Frozen threshold application
# ----------------------------------------------------------

def apply_frozen_threshold(
    scores,
    eligible,
    threshold_result,
    role
):

    if role != "synthetic":

        raise PermissionError(
            "Reserved calibration/test execution prohibited."
        )

    scores = np.asarray(scores, dtype=float)
    eligible = np.asarray(eligible)

    if scores.shape != eligible.shape:
        raise ValueError("Threshold input shape mismatch.")

    if eligible.dtype != bool:
        raise ValueError("Boolean eligibility required.")

    if not np.isfinite(scores[eligible]).all():
        raise ValueError("Invalid eligible scores.")

    if not threshold_result["feasible"]:

        return {
            "selection_valid": False,
            "retained": np.zeros(
                len(scores), dtype=bool
            ),
            "achieved_coverage": np.nan
        }

    threshold = float(
        threshold_result["threshold"]
    )

    retained = eligible & (scores <= threshold)

    return {
        "selection_valid": True,
        "retained": retained,
        "threshold": threshold,
        "achieved_coverage": float(
            retained.mean()
        )
    }


def main():

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 9 | INDEPENDENT EVALUATION INTEGRATION")
    print("05B | AURC AND CALIBRATION INTEGRATION")
    print("=" * 72)

    # ------------------------------------------------------
    # 1. Frozen artifact verification
    # ------------------------------------------------------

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

    # ------------------------------------------------------
    # 2. Previous integration evidence
    # ------------------------------------------------------

    contract_path = (
        CONFIG /
        "05A_secondary_selective_policy_contract.json"
    )

    manifest_path = (
        VALIDATED /
        "05A_secondary_selective_policy_manifest.json"
    )

    register(contract_path)
    register(manifest_path)

    contract = json.loads(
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
        "Secondary policy contract checksum",
        inventory[relative(contract_path)]
        == sha256(contract_path)
    )

    check(
        "Secondary policy validation completed",
        contract["synthetic_secondary_policy_validation"]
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

    # ------------------------------------------------------
    # 3. Recover frozen inference specifications
    # ------------------------------------------------------

    policy_path = locate(
        "09_selective_inference_policy.json"
    )

    policy = json.loads(
        policy_path.read_text()
    )

    check(
        "Primary policy comparison preserved",
        policy["primary_comparison"] == ["S04", "S05"]
    )

    check(
        "Common feasible range required",
        "common feasible coverage range"
        in policy["aurc_comparison_policy"]
    )

    grid_candidates = {
        key: value
        for key, value in policy.items()
        if (
            "coverage" in key.lower()
            and isinstance(value, list)
            and value
            and all(
                isinstance(item, (float, int))
                and not isinstance(item, bool)
                and 0 < item <= 1
                for item in value
            )
        )
    }

    check(
        "Unique registered coverage grid recovered",
        len(grid_candidates) == 1
    )

    grid_name, registered_grid = next(
        iter(grid_candidates.items())
    )

    registered_grid = sorted(
        set(registered_grid)
    )

    threshold_path = locate(
        "dshc_selective_policy.py"
    )

    sys.path.insert(
        0, str(threshold_path.parent)
    )

    from dshc_selective_policy import (
        select_empirical_risk_threshold
    )

    # ------------------------------------------------------
    # 4. Controlled common-range AURC validation
    # ------------------------------------------------------

    fixture_grid = [
        0.20, 0.40, 0.60, 0.80, 1.00
    ]

    fixture = {
        "S04": {},
        "S05": {}
    }

    for fold, n in [(1, 40), (2, 50), (3, 60)]:

        ids = [
            f"synthetic_f{fold}_{i:03d}"
            for i in range(n)
        ]

        eligible = (
            np.arange(n) < int(0.8 * n)
        )

        scores = np.linspace(
            0.01, 0.99, n
        )

        scores[~eligible] = np.nan

        for method, loss in [
            ("S04", 0.40),
            ("S05", 0.20)
        ]:

            losses = np.full(
                n, np.nan
            )

            losses[eligible] = loss

            fixture[method][fold] = {
                "scores": scores.copy(),
                "losses": losses,
                "eligible": eligible.copy(),
                "ids": ids
            }

    result = common_range_aurc(
        fixture,
        fixture_grid,
        "synthetic"
    )

    check(
        "Common-range AURC feasible",
        result["feasible"]
    )

    check(
        "Infeasible upper coverage excluded",
        np.isclose(
            result["maximum_coverage"], 0.80
        )
    )

    check(
        "Common lower coverage preserved",
        np.isclose(
            result["minimum_coverage"], 0.20
        )
    )

    check(
        "S04 controlled area",
        np.isclose(result["S04_aurc"], 0.24)
    )

    check(
        "S05 controlled area",
        np.isclose(result["S05_aurc"], 0.12)
    )

    check(
        "Controlled paired area difference",
        np.isclose(
            result["aurc_difference"], 0.12
        )
    )

    registered_result = common_range_aurc(
        fixture,
        registered_grid,
        "synthetic"
    )

    # No common interval means no reportable area.

    insufficient = common_range_aurc(
        fixture,
        [0.80, 1.00],
        "synthetic"
    )

    check(
        "Insufficient common range undefined",
        not insufficient["feasible"]
        and np.isnan(
            insufficient["aurc_difference"]
        )
    )

    # ------------------------------------------------------
    # 5. Synthetic calibration threshold selection
    # ------------------------------------------------------

    calibration_scores = np.linspace(
        0.01, 0.99, 60
    )

    calibration_losses = np.concatenate([
        np.full(30, 0.10),
        np.full(30, 0.80)
    ])

    calibration_eligible = np.ones(
        60, dtype=bool
    )

    threshold_result = select_empirical_risk_threshold(
        scores=calibration_scores,
        observed_losses=calibration_losses,
        eligible=calibration_eligible,
        target_risk=0.25,
        minimum_retained=30
    )

    check(
        "Synthetic calibration threshold feasible",
        threshold_result["feasible"]
    )

    check(
        "Synthetic retained count reproduced",
        threshold_result["records"] == 38
    )

    check(
        "Synthetic calibration risk target satisfied",
        threshold_result["empirical_risk"] <= 0.25
    )

    # ------------------------------------------------------
    # 6. Apply unchanged threshold to separate fixture
    # ------------------------------------------------------

    evaluation_scores = np.linspace(
        0.35, 0.95, 40
    )

    evaluation_eligible = np.ones(
        40, dtype=bool
    )

    selection = apply_frozen_threshold(
        evaluation_scores,
        evaluation_eligible,
        threshold_result,
        "synthetic"
    )

    expected_retained = (
        evaluation_scores
        <= threshold_result["threshold"]
    )

    check(
        "Calibration threshold transferred unchanged",
        selection["threshold"]
        == threshold_result["threshold"]
    )

    check(
        "Evaluation decisions use frozen threshold",
        np.array_equal(
            selection["retained"],
            expected_retained
        )
    )

    check(
        "Actual held-out coverage calculated",
        np.isclose(
            selection["achieved_coverage"],
            expected_retained.mean()
        )
    )

    # Calibration risk success is not a test risk guarantee.

    evaluation_losses = np.full(
        40, 0.50
    )

    evaluation_risk = float(
        evaluation_losses[
            selection["retained"]
        ].mean()
    )

    check(
        "Calibration target not treated as risk guarantee",
        evaluation_risk > 0.25
    )

    # ------------------------------------------------------
    # 7. Infeasible calibration handling
    # ------------------------------------------------------

    infeasible = select_empirical_risk_threshold(
        scores=calibration_scores,
        observed_losses=calibration_losses,
        eligible=calibration_eligible,
        target_risk=0.01,
        minimum_retained=30
    )

    check(
        "Unsatisfied calibration target infeasible",
        not infeasible["feasible"]
    )

    unavailable = apply_frozen_threshold(
        evaluation_scores,
        evaluation_eligible,
        infeasible,
        "synthetic"
    )

    check(
        "Infeasible threshold cannot produce a valid policy",
        not unavailable["selection_valid"]
        and np.isnan(
            unavailable["achieved_coverage"]
        )
    )

    # ------------------------------------------------------
    # 8. Unauthorized access guards
    # ------------------------------------------------------

    for role in [
        "calibration",
        "test",
        "outer_test"
    ]:

        blocked = False

        try:

            common_range_aurc(
                fixture, fixture_grid, role
            )

        except PermissionError:

            blocked = True

        check(
            f"AURC rejects unauthorized role: {role}",
            blocked
        )

        blocked = False

        try:

            apply_frozen_threshold(
                evaluation_scores,
                evaluation_eligible,
                threshold_result,
                role
            )

        except PermissionError:

            blocked = True

        check(
            f"Threshold rejects unauthorized role: {role}",
            blocked
        )

    # ------------------------------------------------------
    # 9. Artifact preservation
    # ------------------------------------------------------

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

    # ------------------------------------------------------
    # 10. Save outputs
    # ------------------------------------------------------

    save_csv(
        TABLES /
        "05B_synthetic_common_range_risk_coverage.csv",
        result["curve"]
    )

    save_csv(
        TABLES /
        "05B_registered_grid_synthetic_curve.csv",
        registered_result["curve"]
    )

    save_csv(
        TABLES /
        "05B_synthetic_calibration_results.csv",
        [{
            "synthetic_target_risk": 0.25,
            "calibration_records": 60,
            "calibration_retained":
                threshold_result["records"],
            "selected_threshold":
                threshold_result["threshold"],
            "calibration_risk":
                threshold_result["empirical_risk"],
            "calibration_coverage":
                threshold_result["coverage"],
            "separate_evaluation_records": 40,
            "separate_evaluation_coverage":
                selection["achieved_coverage"],
            "separate_evaluation_risk":
                evaluation_risk
        }]
    )

    save_csv(
        TABLES / "05B_validation_checks.csv",
        CHECKS
    )

    save_json(
        CONFIG / "05B_aurc_calibration_contract.json",
        {
            "research_name": "DSHC",
            "primary_comparison": ["S04", "S05"],
            "primary_coverage": 0.8,

            "coverage_grid_source": grid_name,
            "registered_coverage_grid":
                registered_grid,

            "aurc_aggregation": (
                "Pool hierarchical losses using retained "
                "requirement counts across outer folds"
            ),

            "proposed_aurc_convention": (
                "Unnormalized trapezoidal area on the "
                "common feasible registered coverage grid; "
                "no extrapolation to zero coverage"
            ),

            "aurc_convention_approval_pending": True,
            "synthetic_aurc_validated": True,
            "synthetic_threshold_transfer_validated": True,
            "calibration_risk_guarantee": False,

            "empirical_calibration_target_finalized": False,
            "probability_recalibration_implemented": False,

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
        "05B_aurc_calibration_integration_manifest.json",
        {
            "status": "COMPLETED",
            "frozen_artifacts_verified": 422,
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

    # ------------------------------------------------------
    # 11. Compact summary
    # ------------------------------------------------------

    print("\n" + "=" * 72)
    print("05B | FINAL AURC AND CALIBRATION SUMMARY")
    print("=" * 72)

    print("Frozen artifacts verified    : 422")
    print("Registered coverage grid      :", registered_grid)
    print("Controlled common range       : 0.20 - 0.80")
    print("Controlled S04 AURC           : 0.2400")
    print("Controlled S05 AURC           : 0.1200")
    print("Controlled area difference    : 0.1200")

    print(
        "Synthetic calibration threshold:",
        round(threshold_result["threshold"], 6)
    )

    print(
        "Synthetic calibration coverage:",
        round(threshold_result["coverage"], 4)
    )

    print(
        "Separate evaluation coverage :",
        round(selection["achieved_coverage"], 4)
    )

    print(f"Validation checks            : {len(CHECKS)}")
    print("Failed validation checks     : 0")

    print("\nRESEARCH STATUS")
    print("Common-range AURC            : SYNTHETIC VALIDATED")
    print("AURC convention approval     : PENDING")
    print("Frozen threshold utility     : REUSED")
    print("Threshold transfer           : SYNTHETIC VALIDATED")
    print("Empirical calibration target : PENDING")
    print("Probability recalibration    : PENDING")
    print("Formal risk guarantee        : NOT ESTABLISHED")
    print("Primary coverage target      : 80% PRESERVED")
    print("Additional model training    : NO")
    print("Formal hypothesis testing    : BLOCKED")
    print("Reserved calibration access  : BLOCKED")
    print("Outer test access            : BLOCKED")
    print("Frozen artifacts modified    : NO")

    print("\n" + "=" * 72)
    print("05B | AURC AND CALIBRATION INTEGRATION COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
