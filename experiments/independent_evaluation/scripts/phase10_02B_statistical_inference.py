from pathlib import Path
from fractions import Fraction

import argparse
import hashlib
import importlib.util
import json
import math
import sys

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score


ROOT = Path.cwd()

WORK = ROOT / "experiments/independent_evaluation"

CONFIGS = WORK / "configs"
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"

FREEZE = (
    ROOT /
    "dataset/preparation/outputs/frozen/DSHC_v1"
)

RELEASE = FREEZE / "DSHC_v1_release_manifest.json"

TEST_AUTH = (
    CONFIGS / "11_test_execution_authorization.json"
)

OUTCOME_MANIFEST = (
    VALIDATED /
    "phase10_outer_test_outcome_manifest.json"
)

PREDICTION_MANIFEST = (
    VALIDATED /
    "phase10_outer_test_prediction_manifest.json"
)

OUTCOME_CONTRACT = (
    CONFIGS /
    "phase10_02A_outcome_evaluation_contract.json"
)

STATISTICAL_CONTRACT = (
    CONFIGS /
    "phase10_02B_statistical_inference_contract.json"
)

ASSOCIATION_SOURCE = (
    ROOT /
    "experiments/defect_error_association/scripts/"
    "dshc_adjusted_association.py"
)

CONTROLS = [
    "log_word_count",
    "gold_child_cardinality",
    "mean_gold_label_training_prevalence",
    "any_training_absent_gold_label"
]

MINIMUM_EFFECT = {
    "H1": 0.03,
    "H2": 0.03,
    "H3": 0.02
}

PRIMARY_COVERAGE = 0.8

REPLICATES = 10000
SEED = 2026

ORDINARY_CONFIDENCE = 0.95

ADJUSTED_CONFIDENCE = 1 - 0.05 / 3

MINIMUM_VALID_FRACTION = 0.95

CHECKS = []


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
        Path(path).read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def resolve(path):

    path = Path(path)

    if not path.is_absolute():
        path = ROOT / path

    return path.resolve()


def relative(path):

    return str(
        Path(path).resolve().relative_to(ROOT)
    )


def load_module(name, path):

    sys.path.insert(0, str(Path(path).parent))

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module


# ==========================================================
# Recover original statistical implementations
# ==========================================================

def recover_utilities():

    check(
        "Frozen release checksum",
        sha256(RELEASE) ==
        "a109f60d8e1aec0cf51440acf0724379a"
        "b0724a81796bf8dbb37790d8d81511b"
    )

    release = read_json(RELEASE)

    inventory = {
        Path(item["path"]): item["sha256"]
        for item in release["artifacts"]
    }

    def find_frozen(filename):

        matches = [
            path for path in inventory
            if path.name == filename
        ]

        check(
            f"Unique frozen utility: {filename}",
            len(matches) == 1
        )

        path = FREEZE / matches[0]

        check(
            f"Frozen utility verified: {filename}",
            sha256(path) == inventory[matches[0]]
        )

        return path

    bootstrap_path = find_frozen(
        "dshc_statistical_inference.py"
    )

    policy_path = find_frozen(
        "dshc_selective_policy.py"
    )

    check(
        "Original adjusted association implementation verified",
        sha256(ASSOCIATION_SOURCE) ==
        "59156edaaec7d21cde10d40d41755666bd"
        "41e5ccb2e3200edd92e43428ff462f"
    )

    association = load_module(
        "dshc_adjusted_association",
        ASSOCIATION_SOURCE
    )

    statistical = load_module(
        "dshc_frozen_statistical_inference",
        bootstrap_path
    )

    policy = load_module(
        "dshc_frozen_scientific_decision",
        policy_path
    )

    return (
        association,
        statistical,
        policy,
        [bootstrap_path, policy_path, ASSOCIATION_SOURCE]
    )


# ==========================================================
# Bootstrap result handling
# ==========================================================

def percentile_interval(values, confidence):

    alpha = 1 - confidence

    return np.quantile(
        values,
        [alpha / 2, 1 - alpha / 2]
    )


def infer_statistic(
    frame,
    statistic,
    statistical,
    replicates
):

    indices = np.arange(len(frame))

    point = float(statistic(indices))

    result = {
        "point_estimate": point,
        "requested_replicates": replicates,
        "valid_replicates": 0,
        "undefined_replicates": 0,
        "bootstrap_performed": False,
        "valid_fraction": np.nan,
        "ci95_lower": np.nan,
        "ci95_upper": np.nan,
        "adjusted_ci_lower": np.nan,
        "adjusted_ci_upper": np.nan,
        "interval_available": False
    }

    if not np.isfinite(point):

        return result

    summary, samples = (
        statistical.paired_cluster_bootstrap(
            groups=frame["leakage_group"].to_numpy(),
            strata=frame["outer_fold"].to_numpy(),
            statistic=statistic,
            n_bootstrap=replicates,
            confidence=ORDINARY_CONFIDENCE,
            seed=SEED,
            minimum_valid_fraction=MINIMUM_VALID_FRACTION
        )
    )

    values = np.asarray(
        samples,
        dtype=float
    ).ravel()

    valid = values[np.isfinite(values)]

    valid_count = len(valid)

    check(
        "Bootstrap valid sample count reproduced",
        valid_count == summary["valid_replicates"]
    )

    check(
        "Bootstrap point estimate reproduced",
        np.isclose(
            point,
            summary["point_estimate"],
            atol=1e-10,
            rtol=0
        )
    )

    fraction = valid_count / replicates

    result.update({
        "valid_replicates": valid_count,
        "undefined_replicates": replicates - valid_count,
        "bootstrap_performed": True,
        "valid_fraction": fraction
    })

    if valid_count and fraction >= MINIMUM_VALID_FRACTION:

        ordinary = percentile_interval(
            valid,
            ORDINARY_CONFIDENCE
        )

        adjusted = percentile_interval(
            valid,
            ADJUSTED_CONFIDENCE
        )

        result.update({
            "ci95_lower": float(ordinary[0]),
            "ci95_upper": float(ordinary[1]),
            "adjusted_ci_lower": float(adjusted[0]),
            "adjusted_ci_upper": float(adjusted[1]),
            "interval_available": True
        })

    return result


# ==========================================================
# H1 | Adjusted defect-error association
# ==========================================================

def evaluate_h1(frame, association, statistical, replicates):

    def association_fit(indices):

        sample = frame.iloc[
            indices
        ].reset_index(drop=True)

        return association.fit_adjusted(
            sample,
            exposure="non_conformance",
            outcome="child_exact_set_error",
            controls=CONTROLS,
            fold_indicators=True
        )

    original = association_fit(
        np.arange(len(frame))
    )

    def statistic(indices):

        fitted = association_fit(indices)

        if fitted["status"] != "ESTIMABLE":
            return np.nan

        return fitted["risk_difference"]

    result = infer_statistic(
        frame,
        statistic,
        statistical,
        replicates
    )

    result.update({
        "hypothesis": "H1",
        "estimand": "Adjusted risk difference",
        "model_status": original["status"],
        "adjusted_odds_ratio": original.get(
            "adjusted_odds_ratio",
            np.nan
        ),
        "risk_present": original.get(
            "risk_present",
            np.nan
        ),
        "risk_absent": original.get(
            "risk_absent",
            np.nan
        )
    })

    return result


# ==========================================================
# H2 | Incremental average precision
# ==========================================================

def evaluate_h2(frame, statistical, replicates):

    y = frame["child_exact_set_error"].to_numpy(dtype=int)

    conventional = frame[
        "E03_probability"
    ].to_numpy(dtype=float)

    proposed = frame[
        "E04_probability"
    ].to_numpy(dtype=float)

    check(
        "H2 probabilities finite and bounded",
        np.isfinite(conventional).all()
        and np.isfinite(proposed).all()
        and np.all(
            (conventional >= 0)
            & (conventional <= 1)
        )
        and np.all(
            (proposed >= 0)
            & (proposed <= 1)
        )
    )

    def statistic(indices):

        if len(np.unique(y[indices])) != 2:
            return np.nan

        return (
            average_precision_score(
                y[indices],
                proposed[indices]
            )
            -
            average_precision_score(
                y[indices],
                conventional[indices]
            )
        )

    result = infer_statistic(
        frame,
        statistic,
        statistical,
        replicates
    )

    estimable = len(np.unique(y)) == 2

    result.update({
        "hypothesis": "H2",
        "estimand": "Average precision gain E04-E03",
        "model_status": (
            "ESTIMABLE"
            if estimable else "SINGLE_CLASS_OUTCOME"
        ),
        "E03_AP": (
            average_precision_score(y, conventional)
            if estimable else np.nan
        ),
        "E04_AP": (
            average_precision_score(y, proposed)
            if estimable else np.nan
        )
    })

    return result


# ==========================================================
# H3 | Paired fixed-coverage hierarchical risk
# ==========================================================

def prepare_policy(frame, policy):

    scores = frame[
        f"{policy}_risk"
    ].to_numpy(dtype=float)

    actions = frame[
        f"{policy}_action"
    ].astype(str).to_numpy()

    eligible = actions != "REVIEW"

    check(
        f"{policy}: preferred action validity",
        np.isin(
            actions,
            ["FINE", "PARENT", "REVIEW"]
        ).all()
    )

    check(
        f"{policy}: eligibility alignment",
        np.array_equal(
            eligible,
            np.isfinite(scores)
        )
    )

    fine_loss = frame[
        "loss_FINE_50"
    ].to_numpy(dtype=float)

    parent_loss = frame[
        "loss_PARENT_50"
    ].to_numpy(dtype=float)

    losses = np.full(len(frame), np.nan)

    losses[actions == "FINE"] = (
        fine_loss[actions == "FINE"]
    )

    losses[actions == "PARENT"] = (
        parent_loss[actions == "PARENT"]
    )

    check(
        f"{policy}: selected action losses available",
        np.isfinite(losses[eligible]).all()
    )

    emitted_children = np.zeros(len(frame))
    emitted_total = np.zeros(len(frame))
    correct_children = np.zeros(len(frame))

    child_universe = {
        name.removeprefix("gold__child__")
        for name in frame.columns
        if name.startswith("gold__child__")
    }

    for i in np.flatnonzero(eligible):

        column = (
            "FINE_candidate"
            if actions[i] == "FINE"
            else "PARENT_candidate"
        )

        candidate = set(
            json.loads(frame.iloc[i][column])
        )

        gold = set(
            json.loads(frame.iloc[i]["gold_children"])
        )

        children = candidate & child_universe

        emitted_children[i] = len(children)
        emitted_total[i] = len(candidate)

        correct_children[i] = len(
            children & gold
        )

    return {
        "scores": scores,
        "eligible": eligible,
        "losses": losses,
        "emitted_children": emitted_children,
        "emitted_total": emitted_total,
        "correct_children": correct_children
    }


def matched_policy_metrics(frame, policies, indices):

    folds = frame["outer_fold"].to_numpy()

    ids = frame[
        "requirementID"
    ].astype(str).to_numpy()

    cardinality = frame[
        "gold_child_cardinality"
    ].to_numpy(dtype=float)

    metrics = {}

    for policy, data in policies.items():

        selected = []

        # Recompute exact budgets within each bootstrap fold.
        for fold in [1, 2, 3]:

            subset = indices[
                folds[indices] == fold
            ]

            if len(subset) == 0:
                return None

            required = math.ceil(
                Fraction(str(PRIMARY_COVERAGE))
                * len(subset)
            )

            available = subset[
                data["eligible"][subset]
            ]

            if len(available) < required:
                return None

            # Third key resolves repeated bootstrap occurrences.
            order = np.lexsort((
                np.arange(len(available)),
                ids[available],
                data["scores"][available]
            ))

            selected.extend(
                available[order[:required]].tolist()
            )

        retained = np.asarray(selected, dtype=int)

        emitted_total = (
            data["emitted_total"][retained].sum()
        )

        emitted_children = (
            data["emitted_children"][retained].sum()
        )

        correct_children = (
            data["correct_children"][retained].sum()
        )

        gold_total = cardinality[indices].sum()

        metrics[policy] = {
            "retained_records": len(retained),
            "risk": float(
                data["losses"][retained].mean()
            ),
            "specificity": (
                emitted_children / emitted_total
                if emitted_total else np.nan
            ),
            "correct_child_recall": (
                correct_children / gold_total
                if gold_total else np.nan
            )
        }

    return metrics


def evaluate_h3(frame, statistical, replicates):

    policies = {
        policy: prepare_policy(frame, policy)
        for policy in ["S04", "S05"]
    }

    check(
        "H3 matched action availability",
        np.array_equal(
            policies["S04"]["eligible"],
            policies["S05"]["eligible"]
        )
    )

    point = matched_policy_metrics(
        frame,
        policies,
        np.arange(len(frame))
    )

    def risk_statistic(indices):

        results = matched_policy_metrics(
            frame,
            policies,
            indices
        )

        if results is None:
            return np.nan

        return (
            results["S04"]["risk"]
            - results["S05"]["risk"]
        )

    risk = infer_statistic(
        frame,
        risk_statistic,
        statistical,
        replicates
    )

    risk.update({
        "hypothesis": "H3",
        "estimand": "Hierarchical risk reduction S04-S05",
        "model_status": (
            "ESTIMABLE"
            if point is not None
            else "PRIMARY_COVERAGE_INFEASIBLE"
        ),
        "coverage_feasible_all_folds": point is not None
    })

    constraints = []

    for metric, tolerance in [
        ("specificity", 0.05),
        ("correct_child_recall", 0.02)
    ]:

        def statistic(indices):

            results = matched_policy_metrics(
                frame,
                policies,
                indices
            )

            if results is None:
                return np.nan

            return (
                results["S05"][metric]
                - results["S04"][metric]
            )

        result = infer_statistic(
            frame,
            statistic,
            statistical,
            replicates
        )

        estimate = result["point_estimate"]

        result.update({
            "metric": metric,
            "maximum_permitted_loss": tolerance,
            "point_tolerance_pass": (
                bool(estimate >= -tolerance)
                if np.isfinite(estimate)
                else False
            )
        })

        constraints.append(result)

    risk["specificity_tolerance_pass"] = (
        constraints[0]["point_tolerance_pass"]
    )

    risk["recall_tolerance_pass"] = (
        constraints[1]["point_tolerance_pass"]
    )

    if point is not None:

        risk["S04_risk"] = point["S04"]["risk"]
        risk["S05_risk"] = point["S05"]["risk"]

    return risk, pd.DataFrame(constraints)


# ==========================================================
# Prespecified scientific evidence decisions
# ==========================================================

def evaluate_all(
    frame,
    association,
    statistical,
    policy,
    replicates
):

    print("Evaluating H1 adjusted association...")

    h1 = evaluate_h1(
        frame,
        association,
        statistical,
        replicates
    )

    print("Evaluating H2 incremental average precision...")

    h2 = evaluate_h2(
        frame,
        statistical,
        replicates
    )

    print("Evaluating H3 matched hierarchical risk...")

    h3, constraints = evaluate_h3(
        frame,
        statistical,
        replicates
    )

    results = [h1, h2, h3]

    for result in results:

        hypothesis = result["hypothesis"]

        minimum = MINIMUM_EFFECT[hypothesis]

        result["minimum_practical_effect"] = minimum

        result["scientific_evidence"] = (
            policy.classify_evidence(
                result["point_estimate"],
                result["adjusted_ci_lower"],
                result["adjusted_ci_upper"],
                minimum
            )
        )

        estimate = result["point_estimate"]

        if not np.isfinite(estimate):

            decision = "NOT_ESTIMABLE"

        elif not result["interval_available"]:

            decision = "INFERENCE_UNAVAILABLE"

        else:

            success = (
                estimate >= minimum
                and result["adjusted_ci_lower"] > 0
            )

            if hypothesis == "H3":

                success = (
                    success
                    and result["coverage_feasible_all_folds"]
                    and result["specificity_tolerance_pass"]
                    and result["recall_tolerance_pass"]
                )

            decision = (
                "REGISTERED_SUCCESS_CRITERIA_MET"
                if success
                else "REGISTERED_SUCCESS_CRITERIA_NOT_MET"
            )

        result["primary_decision"] = decision

    return pd.DataFrame(results), constraints


# ==========================================================
# Synthetic statistical validation
# ==========================================================

def synthetic_fixture():

    rng = np.random.default_rng(SEED)

    n = 300

    frame = pd.DataFrame({
        "requirementID": [
            f"SYN{i:04d}" for i in range(n)
        ],
        "outer_fold": np.repeat([1, 2, 3], 100),
        "leakage_group": [
            f"G{i // 10:03d}" for i in range(n)
        ],
        "non_conformance": rng.integers(0, 2, n),
        "log_word_count": rng.normal(3, 0.5, n),
        "gold_child_cardinality": rng.integers(1, 4, n),
        "mean_gold_label_training_prevalence":
            rng.uniform(0.01, 0.4, n),
        "any_training_absent_gold_label":
            rng.integers(0, 2, n)
    })

    probability = (
        0.25
        + 0.25 * frame["non_conformance"]
        + 0.10 * frame["any_training_absent_gold_label"]
    )

    y = rng.binomial(
        1,
        probability.to_numpy()
    )

    frame["child_exact_set_error"] = y

    frame["E03_probability"] = np.clip(
        0.4 + 0.1 * y + rng.normal(0, 0.2, n),
        0.001,
        0.999
    )

    frame["E04_probability"] = np.clip(
        0.2 + 0.5 * y + rng.normal(0, 0.15, n),
        0.001,
        0.999
    )

    frame["S04_action"] = "PARENT"
    frame["S05_action"] = "FINE"

    frame["S04_risk"] = rng.uniform(0.1, 0.9, n)
    frame["S05_risk"] = frame["S04_risk"]

    frame["loss_PARENT_50"] = 0.5
    frame["loss_FINE_50"] = 0.25

    frame["PARENT_candidate"] = '["P1"]'
    frame["FINE_candidate"] = '["C1"]'
    frame["gold_children"] = '["C1"]'

    frame["gold__child__C1"] = 1

    return frame


# ==========================================================
# Recover subsequently authorized outcome artifacts
# ==========================================================

def recover_empirical_frame(args):

    check(
        "Explicit execution hashes supplied",
        args.authorization_sha256 is not None
        and args.outcome_manifest_sha256 is not None
    )

    check(
        "Outer test authorization checksum",
        sha256(TEST_AUTH) == args.authorization_sha256
    )

    authorization = read_json(TEST_AUTH)

    check(
        "Formal hypothesis testing explicitly authorized",
        authorization["researcher_explicit_approval"] is True
        and authorization[
            "formal_hypothesis_testing_authorized"
        ] is True
    )

    check(
        "Statistical implementation bound",
        authorization["statistical_runner_sha256"]
        == sha256(Path(__file__))
    )

    check(
        "Statistical contract bound",
        authorization["statistical_runner_contract_sha256"]
        == sha256(STATISTICAL_CONTRACT)
    )

    contract = read_json(STATISTICAL_CONTRACT)

    for path, digest in contract["source_artifacts"].items():

        check(
            f"Registered inference source verified: {path}",
            sha256(resolve(path)) == digest
        )

    check(
        "Completed outcome manifest checksum",
        sha256(OUTCOME_MANIFEST)
        == args.outcome_manifest_sha256
    )

    manifest = read_json(OUTCOME_MANIFEST)

    check(
        "Complete independent outcome evaluation",
        manifest["status"] == "OUTER_TEST_OUTCOMES_EVALUATED"
        and manifest["records"] == 1726
        and manifest["completed_outer_folds"] == [1, 2, 3]
        and manifest["authorization_sha256"]
        == args.authorization_sha256
    )

    check(
        "Original prediction manifest unchanged",
        sha256(PREDICTION_MANIFEST)
        == manifest["prediction_manifest_sha256"]
    )

    for item in read_json(
        PREDICTION_MANIFEST
    )["exported_artifacts"]:

        check(
            "Original locked prediction artifact unchanged",
            sha256(resolve(item["path"]))
            == item["sha256"]
        )

    frames = []
    policy_frames = []

    for item in manifest["exported_artifacts"]:

        path = resolve(item["path"])

        check(
            f"Verified outcome artifact: {path.name}",
            sha256(path) == item["sha256"]
        )

        if path.name.endswith(
            "_evaluation_supervision.csv"
        ):

            frames.append(
                pd.read_csv(
                    path,
                    dtype={
                        "requirementID": str,
                        "projectID": str,
                        "leakage_group": str
                    }
                )
            )

        elif path.name.endswith("_policy_results.csv"):

            policy_frames.append(pd.read_csv(path))

    check(
        "Three independent supervision files",
        len(frames) == 3
        and len(policy_frames) == 3
    )

    frame = pd.concat(
        frames,
        ignore_index=True
    )

    policy_results = pd.concat(
        policy_frames,
        ignore_index=True
    )

    check(
        "Every primary requirement evaluated once",
        len(frame) == 1726
        and frame["requirementID"].is_unique
    )

    check(
        "Exact held-out fold sizes",
        frame.groupby("outer_fold").size().to_dict()
        == {1: 562, 2: 507, 3: 657}
    )

    check(
        "Leakage components isolated across test folds",
        frame.groupby(
            "leakage_group"
        )["outer_fold"].nunique().max() == 1
    )

    return frame, policy_results


# ==========================================================
# Main
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--execute",
        action="store_true"
    )

    parser.add_argument("--authorization-sha256")
    parser.add_argument("--outcome-manifest-sha256")

    args = parser.parse_args()

    print("=" * 72)
    print("DSHC RESEARCH")
    print("PHASE 10 | INDEPENDENT EMPIRICAL EVALUATION")
    print("02B | PRIMARY STATISTICAL INFERENCE")
    print("=" * 72)

    if not args.execute:

        check(
            "Outer test authorization absent",
            not TEST_AUTH.exists()
        )

        check(
            "Empirical outcome evaluation absent",
            not OUTCOME_MANIFEST.exists()
        )

    association, statistical, policy, utilities = (
        recover_utilities()
    )

    if args.execute:

        frame, policy_results = (
            recover_empirical_frame(args)
        )

        replicates = REPLICATES

    else:

        frame = synthetic_fixture()

        policy_results = None

        replicates = 100

    results, constraints = evaluate_all(
        frame,
        association,
        statistical,
        policy,
        replicates
    )

    if not args.execute:

        h3 = results.loc[
            results["hypothesis"].eq("H3")
        ].iloc[0]

        check(
            "Known synthetic H3 risk reduction",
            np.isclose(
                h3["point_estimate"],
                0.25
            )
        )

        infeasible = frame.copy()

        infeasible.loc[:59, "S04_risk"] = np.nan
        infeasible.loc[:59, "S05_risk"] = np.nan

        infeasible.loc[:59, "S04_action"] = "REVIEW"
        infeasible.loc[:59, "S05_action"] = "REVIEW"

        invalid, _ = evaluate_h3(
            infeasible,
            statistical,
            replicates
        )

        check(
            "Infeasible H3 remains undefined",
            invalid["model_status"]
            == "PRIMARY_COVERAGE_INFEASIBLE"
            and np.isnan(invalid["point_estimate"])
            and not invalid["bootstrap_performed"]
        )

        mode = "synthetic"

    else:

        primary = policy_results.loc[
            policy_results["policy"].isin(["S04", "S05"])
            & policy_results["mode"].eq(
                "REGISTERED_FIXED_COVERAGE"
            )
            & policy_results["target"].eq(0.8)
        ]

        check(
            "Six registered H3 primary profiles",
            len(primary) == 6
        )

        h3 = results.loc[
            results["hypothesis"].eq("H3")
        ].iloc[0]

        if primary["selection_valid"].all():

            risks = {}

            for name in ["S04", "S05"]:

                subset = primary.loc[
                    primary["policy"].eq(name)
                ]

                risks[name] = (
                    subset["loss_sum"].sum()
                    / subset["retained_records"].sum()
                )

            check(
                "H3 point estimate matches locked decisions",
                np.isclose(
                    h3["point_estimate"],
                    risks["S04"] - risks["S05"],
                    atol=1e-12,
                    rtol=0
                )
            )

        else:

            check(
                "Infeasible locked primary comparison preserved",
                np.isnan(h3["point_estimate"])
            )

        mode = "empirical"

    results_path = (
        TABLES /
        f"phase10_02B_{mode}_primary_inference.csv"
    )

    constraints_path = (
        TABLES /
        f"phase10_02B_{mode}_H3_constraints.csv"
    )

    if args.execute:

        for path in [results_path, constraints_path]:

            check(
                f"No previous statistical output: {path.name}",
                not path.exists()
            )

    results.to_csv(
        results_path,
        index=False
    )

    constraints.to_csv(
        constraints_path,
        index=False
    )

    pd.DataFrame(CHECKS).to_csv(
        VALIDATED /
        f"phase10_02B_{mode}_validation_checks.csv",
        index=False
    )

    if not args.execute:

        sources = [
            Path(__file__),
            OUTCOME_CONTRACT,
            RELEASE,

            CONFIGS /
            "07_independent_association_contract.json",

            CONFIGS /
            "08B_weighted_association_sensitivity_contract.json",

            *utilities
        ]

        contract = {
            "research_name": "DSHC",
            "phase": 10,
            "step": "02B",

            "primary_statistical_runner_implemented": True,
            "synthetic_inference_validated": True,

            "hypotheses": ["H1", "H2", "H3"],
            "minimum_practical_effects": MINIMUM_EFFECT,

            "primary_coverage": PRIMARY_COVERAGE,

            "bootstrap_replicates": REPLICATES,
            "bootstrap_seed": SEED,

            "bootstrap_unit": "leakage_group",
            "bootstrap_stratification": "outer_fold",

            "minimum_valid_fraction": MINIMUM_VALID_FRACTION,

            "ordinary_confidence": ORDINARY_CONFIDENCE,
            "adjusted_confidence": ADJUSTED_CONFIDENCE,

            "primary_weighting": "REQUIREMENT_WEIGHTED",

            "association_refitted_per_replicate": True,
            "prediction_models_refitted": False,

            "H3_fixed_coverage_recomputed_per_replicate": True,

            "H3_specificity_tolerance": 0.05,
            "H3_correct_child_recall_tolerance": 0.02,

            "undefined_estimates_preserved": True,

            "secondary_analysis_runner_complete": False,
            "outer_test_access_authorized": False,
            "formal_hypothesis_testing_authorized": False,

            "source_artifacts": {
                relative(path): sha256(path)
                for path in sources
            }
        }

        STATISTICAL_CONTRACT.write_text(
            json.dumps(contract, indent=2),
            encoding="utf-8"
        )

    print("\n" + "=" * 72)
    print("02B | FINAL STATISTICAL INFERENCE SUMMARY")
    print("=" * 72)

    print("Evaluation mode              :", mode.upper())
    print("Evaluation records           :", len(frame))
    print("Primary hypothesis profiles  :", len(results))
    print("Bootstrap replicates         :", replicates)
    print("Registered final replicates  :", REPLICATES)
    print("Adjusted confidence          :", ADJUSTED_CONFIDENCE)
    print("Validation checks            :", len(CHECKS))
    print("Failed validation checks     : 0")

    print("\nPRIMARY INFERENCE RESULTS")

    print(
        results[
            [
                "hypothesis",
                "model_status",
                "point_estimate",
                "ci95_lower",
                "ci95_upper",
                "adjusted_ci_lower",
                "adjusted_ci_upper",
                "valid_replicates"
            ]
        ].to_string(index=False)
    )

    print("\nRESEARCH STATUS")
    print("Primary statistical runner    : IMPLEMENTED")
    print("Conditional cluster bootstrap : VALIDATED")
    print("Multiplicity adjustment       : VALIDATED")
    print("H3 decision constraints       : INTEGRATED")
    print("Primary specifications        : PRESERVED")
    print("Additional predictive training: NO")

    if not args.execute:

        print("Secondary analysis runner     : PENDING")
        print("Outer test access             : BLOCKED")
        print("Primary hypotheses H1/H2/H3   : UNTESTED")
        print("Formal hypothesis testing     : BLOCKED")

    print("\n" + "=" * 72)
    print("02B | STATISTICAL INFERENCE COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
