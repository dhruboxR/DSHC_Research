from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import sys

import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss
)


ROOT = Path.cwd()

WORK = ROOT / "experiments/independent_evaluation"

SCRIPTS = WORK / "scripts"
CONFIGS = WORK / "configs"
TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"

TEST_AUTH = (
    CONFIGS / "11_test_execution_authorization.json"
)

OUTCOME_MANIFEST = (
    VALIDATED / "phase10_outer_test_outcome_manifest.json"
)

STATISTICAL_SOURCE = (
    SCRIPTS / "phase10_02B_statistical_inference.py"
)

STATISTICAL_CONTRACT = (
    CONFIGS / "phase10_02B_statistical_inference_contract.json"
)

CONTRACT = (
    CONFIGS / "phase10_02C_secondary_evaluation_contract.json"
)

COVERAGE_GRID = [
    0.6, 0.7, 0.8, 0.9, 1.0
]

COMPARISONS = [
    ("S04", "S05"),
    ("S02", "S03"),
    ("S02", "S04"),
    ("S03", "S05"),
    ("AR01_FINE_ONLY", "AR03_FINE_ONLY")
]

CHECKS = []
GENERATED = []


def check(name, condition):

    condition = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": condition
    })

    if not condition:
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

    return (
        path.resolve()
        if path.is_absolute()
        else (ROOT / path).resolve()
    )


def relative(path):

    return str(
        Path(path).resolve().relative_to(ROOT)
    )


def divide(numerator, denominator):

    return (
        float(numerator / denominator)
        if denominator > 0
        else np.nan
    )


def save_table(frame, filename):

    path = TABLES / filename

    frame.to_csv(path, index=False)

    GENERATED.append(path)


def load_statistical_module():

    contract = read_json(STATISTICAL_CONTRACT)

    for path, digest in contract["source_artifacts"].items():

        check(
            f"Inherited inference checksum: {path}",
            sha256(resolve(path)) == digest
        )

    spec = importlib.util.spec_from_file_location(
        "dshc_primary_statistical_runner",
        STATISTICAL_SOURCE
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[spec.name] = module

    spec.loader.exec_module(module)

    return module


# ==========================================================
# Classification performance
# ==========================================================

def classification_metrics(frame):

    results = []

    populations = [
        (str(fold), group)
        for fold, group in frame.groupby("outer_fold")
    ]

    populations.append(("POOLED", frame))

    for fold, group in populations:

        for level in ["parent", "child"]:

            gold_columns = [
                column for column in group.columns
                if column.startswith(f"gold__{level}__")
            ]

            labels = [
                column.removeprefix("gold__")
                for column in gold_columns
            ]

            pred_columns = [
                f"pred__{label}"
                for label in labels
            ]

            check(
                f"{fold}/{level}: matched classification schema",
                len(labels) > 0
                and set(pred_columns).issubset(group.columns)
            )

            y = group[gold_columns].to_numpy(dtype=int)

            pred = group[pred_columns].to_numpy(dtype=int)

            check(
                f"{fold}/{level}: binary classification outputs",
                np.isin(y, [0, 1]).all()
                and np.isin(pred, [0, 1]).all()
            )

            results.append({
                "fold": fold,
                "level": level,
                "records": len(group),
                "labels": len(labels),

                "micro_f1": f1_score(
                    y, pred,
                    average="micro",
                    zero_division=0
                ),

                "macro_f1": f1_score(
                    y, pred,
                    average="macro",
                    zero_division=0
                ),

                "micro_precision": precision_score(
                    y, pred,
                    average="micro",
                    zero_division=0
                ),

                "micro_recall": recall_score(
                    y, pred,
                    average="micro",
                    zero_division=0
                ),

                "exact_set_accuracy": float(
                    np.all(y == pred, axis=1).mean()
                ),

                "empty_prediction_rate": float(
                    (pred.sum(axis=1) == 0).mean()
                ),

                "gold_labels": int(y.sum()),
                "predicted_labels": int(pred.sum()),

                "hamming_loss": float(
                    (y != pred).mean()
                )
            })

    return pd.DataFrame(results)


# ==========================================================
# Probability discrimination and calibration
# ==========================================================

def probability_metrics(y, p):

    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    check(
        "Probability metric inputs aligned",
        y.shape == p.shape
        and np.isin(y, [0, 1]).all()
        and np.isfinite(p).all()
        and np.all((p >= 0) & (p <= 1))
    )

    estimable = len(np.unique(y)) == 2

    predicted = (p >= 0.5).astype(int)

    return {
        "records": len(y),
        "positive_records": int(y.sum()),
        "prevalence": float(y.mean()),

        "average_precision": (
            average_precision_score(y, p)
            if estimable else np.nan
        ),

        "auroc": (
            roc_auc_score(y, p)
            if estimable else np.nan
        ),

        "brier_score": brier_score_loss(y, p),

        "log_loss": log_loss(
            y,
            p,
            labels=[0, 1]
        ),

        "accuracy_05": accuracy_score(y, predicted),

        "f1_05": f1_score(
            y,
            predicted,
            zero_division=0
        ),

        "precision_05": precision_score(
            y,
            predicted,
            zero_division=0
        ),

        "recall_05": recall_score(
            y,
            predicted,
            zero_division=0
        )
    }


def probability_profiles(frame):

    specifications = [
        ("D02", "non_conformance", "D02_probability"),

        ("E00", "child_exact_set_error", "E00_probability"),

        ("E03", "child_exact_set_error", "E03_probability"),

        ("E04", "child_exact_set_error", "E04_probability"),

        (
            "E03_RECALIBRATED",
            "child_exact_set_error",
            "E03_recalibrated_probability"
        ),

        (
            "E04_RECALIBRATED",
            "child_exact_set_error",
            "E04_recalibrated_probability"
        )
    ]

    rows = []

    populations = [
        (str(fold), group)
        for fold, group in frame.groupby("outer_fold")
    ]

    populations.append(("POOLED", frame))

    for fold, group in populations:

        for model, outcome, column in specifications:

            check(
                f"{fold}/{model}: probability columns available",
                outcome in group
                and column in group
            )

            result = probability_metrics(
                group[outcome],
                group[column]
            )

            rows.append({
                "fold": fold,
                "model": model,
                "outcome": outcome,
                **result
            })

    return pd.DataFrame(rows)


# ==========================================================
# Pooled policy metrics using ratio-of-sums
# ==========================================================

def pool_selective_results(frame):

    rows = []

    grouping = [
        "policy",
        "mode",
        "target"
    ]

    for keys, group in frame.groupby(grouping):

        policy, mode, target = keys

        check(
            f"{policy}/{mode}/{target}: three fold profiles",
            sorted(group["outer_fold"].tolist())
            == [1, 2, 3]
        )

        all_valid = bool(
            group["selection_valid"].all()
        )

        population = int(group["population"].sum())

        row = {
            "policy": policy,
            "mode": mode,
            "target": target,
            "population": population,
            "feasible_folds": int(
                group["selection_valid"].sum()
            ),
            "all_folds_valid": all_valid,
            "retained_records": np.nan,
            "actual_coverage": np.nan,
            "selective_risk": np.nan,
            "specificity": np.nan,
            "correct_child_recall": np.nan,
            "backoff_rate": np.nan,
            "review_rate": np.nan,
            "overall_decision_cost": np.nan
        }

        if all_valid:

            retained = int(
                group["retained_records"].sum()
            )

            loss = float(group["loss_sum"].sum())

            row.update({
                "retained_records": retained,

                "actual_coverage":
                    retained / population,

                "selective_risk":
                    divide(loss, retained),

                "specificity": divide(
                    group["emitted_child_count"].sum(),
                    group["emitted_label_count"].sum()
                ),

                "correct_child_recall": divide(
                    group["correct_child_count"].sum(),
                    group["gold_child_count"].sum()
                ),

                "backoff_rate": divide(
                    group["backoff_count"].sum(),
                    retained
                ),

                "review_rate":
                    1 - retained / population,

                "overall_decision_cost": (
                    loss + 0.5 * (population - retained)
                ) / population
            })

        rows.append(row)

    return pd.DataFrame(rows)


# ==========================================================
# Common-range AURC
# ==========================================================

def common_range_aurc(pooled):

    rows = []

    registered = pooled.loc[
        pooled["mode"].eq(
            "REGISTERED_FIXED_COVERAGE"
        )
        & pooled["target"].isin(COVERAGE_GRID)
    ]

    for reference, comparison in COMPARISONS:

        left = registered.loc[
            registered["policy"].eq(reference)
        ].set_index("target")

        right = registered.loc[
            registered["policy"].eq(comparison)
        ].set_index("target")

        common = []

        for target in COVERAGE_GRID:

            if target not in left.index:
                continue

            if target not in right.index:
                continue

            a = left.loc[target]
            b = right.loc[target]

            if (
                bool(a["all_folds_valid"])
                and bool(b["all_folds_valid"])
                and np.isfinite(a["selective_risk"])
                and np.isfinite(b["selective_risk"])
            ):

                common.append(target)

        row = {
            "reference": reference,
            "comparison": comparison,
            "common_grid_points": len(common),
            "minimum_coverage": (
                min(common) if common else np.nan
            ),
            "maximum_coverage": (
                max(common) if common else np.nan
            ),
            "reference_aurc": np.nan,
            "comparison_aurc": np.nan,
            "aurc_reduction": np.nan,
            "status": "INSUFFICIENT_COMMON_COVERAGE"
        }

        if len(common) >= 2:

            x = np.asarray(common, dtype=float)

            reference_area = np.trapezoid(
                left.loc[common]["selective_risk"].to_numpy(),
                x=x
            )

            comparison_area = np.trapezoid(
                right.loc[common]["selective_risk"].to_numpy(),
                x=x
            )

            row.update({
                "reference_aurc": reference_area,
                "comparison_aurc": comparison_area,
                "aurc_reduction":
                    reference_area - comparison_area,
                "status": "ESTIMABLE"
            })

        rows.append(row)

    return pd.DataFrame(rows)


# ==========================================================
# Backoff and review cost sensitivity
# ==========================================================

def pool_loss_sensitivity(policy_results, sensitivity):

    columns = [
        "job_id",
        "mode",
        "target",
        "population",
        "retained_records"
    ]

    merged = sensitivity.merge(
        policy_results[columns],
        on="job_id",
        how="left",
        validate="many_to_one"
    )

    check(
        "Loss sensitivity jobs completely aligned",
        merged["population"].notna().all()
    )

    rows = []

    grouping = [
        "policy",
        "mode",
        "target",
        "backoff_cost",
        "review_cost"
    ]

    for keys, group in merged.groupby(grouping):

        policy, mode, target, backoff, review = keys

        check(
            "Sensitivity profile contains three folds",
            sorted(group["outer_fold"].tolist())
            == [1, 2, 3]
        )

        valid = bool(
            group["selection_valid"].all()
        )

        row = {
            "policy": policy,
            "mode": mode,
            "target": target,
            "backoff_cost": backoff,
            "review_cost": review,
            "all_folds_valid": valid,
            "selective_risk": np.nan,
            "overall_decision_cost": np.nan
        }

        if valid:

            n = group["population"].sum()

            retained = group[
                "retained_records"
            ].sum()

            loss = group["loss_sum"].sum()

            row["selective_risk"] = divide(
                loss,
                retained
            )

            row["overall_decision_cost"] = (
                loss + review * (n - retained)
            ) / n

        rows.append(row)

    return pd.DataFrame(rows)


# ==========================================================
# Synthetic fixture
# ==========================================================

def synthetic_fixture(statistical):

    frame = statistical.synthetic_fixture()

    frame["gold__parent__P1"] = 1
    frame["pred__parent__P1"] = 1

    frame["pred__child__C1"] = (
        1 - frame["child_exact_set_error"]
    )

    frame["D02_probability"] = (
        0.2 + 0.6 * frame["non_conformance"]
    )

    frame["E00_probability"] = 0.5

    for estimator in ["E03", "E04"]:

        p = frame[f"{estimator}_probability"]

        frame[
            f"{estimator}_recalibrated_probability"
        ] = 0.1 + 0.8 * p

    rows = []
    sensitivity = []

    for fold in [1, 2, 3]:

        for policy, risk in [
            ("S04", 0.4),
            ("S05", 0.3)
        ]:

            for coverage in COVERAGE_GRID:

                valid = coverage <= 0.7

                count = int(
                    round(coverage * 100)
                ) if valid else 0

                loss = (
                    risk * count
                    if valid else np.nan
                )

                job_id = (
                    f"{fold}_{policy}_{coverage}"
                )

                rows.append({
                    "job_id": job_id,
                    "outer_fold": fold,
                    "policy": policy,

                    "mode":
                        "REGISTERED_FIXED_COVERAGE",

                    "target": coverage,
                    "population": 100,
                    "selection_valid": valid,
                    "retained_records": count,
                    "loss_sum": loss,

                    "emitted_child_count": count,
                    "emitted_label_count": count,
                    "correct_child_count": count,
                    "gold_child_count": 100,
                    "backoff_count": 0
                })

                for backoff in [0.25, 0.5, 0.75]:

                    for review in [0.25, 0.5, 0.75]:

                        sensitivity.append({
                            "job_id": job_id,
                            "outer_fold": fold,
                            "policy": policy,
                            "selection_valid": valid,
                            "backoff_cost": backoff,
                            "review_cost": review,
                            "loss_sum": loss
                        })

    return (
        frame,
        pd.DataFrame(rows),
        pd.DataFrame(sensitivity)
    )


# ==========================================================
# Authorized empirical evaluation
# ==========================================================

def recover_empirical(args, statistical):

    authorization = read_json(TEST_AUTH)

    check(
        "Secondary evaluator checksum bound",
        authorization["secondary_runner_sha256"]
        == sha256(Path(__file__))
    )

    check(
        "Secondary contract checksum bound",
        authorization["secondary_runner_contract_sha256"]
        == sha256(CONTRACT)
    )

    contract = read_json(CONTRACT)

    for path, digest in contract["source_artifacts"].items():

        check(
            f"Secondary source verified: {path}",
            sha256(resolve(path)) == digest
        )

    frame, policy_results = (
        statistical.recover_empirical_frame(args)
    )

    manifest = read_json(OUTCOME_MANIFEST)

    sensitivity_frames = []

    for item in manifest["exported_artifacts"]:

        path = resolve(item["path"])

        check(
            f"Verified outcome artifact: {path.name}",
            sha256(path) == item["sha256"]
        )

        if path.name.endswith(
            "_loss_sensitivity.csv"
        ):

            sensitivity_frames.append(
                pd.read_csv(path)
            )

    check(
        "Three fold-specific loss sensitivity files",
        len(sensitivity_frames) == 3
    )

    sensitivity = pd.concat(
        sensitivity_frames,
        ignore_index=True
    )

    check(
        "Complete empirical policy evaluation",
        len(policy_results) == 231
    )

    check(
        "Complete empirical cost sensitivity",
        len(sensitivity) == 231 * 9
    )

    return frame, policy_results, sensitivity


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
    print("02C | SECONDARY PERFORMANCE EVALUATION")
    print("=" * 72)

    if not args.execute:

        check(
            "Outer test authorization absent",
            not TEST_AUTH.exists()
        )

        check(
            "Empirical outcomes absent",
            not OUTCOME_MANIFEST.exists()
        )

    else:

        check(
            "Explicit empirical authorization verified",
            args.authorization_sha256 is not None
            and sha256(TEST_AUTH)
            == args.authorization_sha256
        )

    statistical = load_statistical_module()

    if args.execute:

        frame, policies, sensitivity = recover_empirical(
            args,
            statistical
        )

        mode = "empirical"

    else:

        frame, policies, sensitivity = synthetic_fixture(
            statistical
        )

        mode = "synthetic"

    classification = classification_metrics(frame)

    probabilities = probability_profiles(frame)

    pooled = pool_selective_results(policies)

    aurc = common_range_aurc(pooled)

    loss_sensitivity = pool_loss_sensitivity(
        policies,
        sensitivity
    )

    if not args.execute:

        reference = aurc.loc[
            aurc["reference"].eq("S04")
            & aurc["comparison"].eq("S05")
        ].iloc[0]

        check(
            "Controlled S04 common-range area",
            np.isclose(
                reference["reference_aurc"],
                0.04
            )
        )

        check(
            "Controlled S05 common-range area",
            np.isclose(
                reference["comparison_aurc"],
                0.03
            )
        )

        check(
            "Controlled AURC reduction",
            np.isclose(
                reference["aurc_reduction"],
                0.01
            )
        )

        unavailable = pooled.loc[
            pooled["target"].eq(0.8)
        ]

        check(
            "Infeasible primary risks remain undefined",
            unavailable["selective_risk"].isna().all()
        )

    prefix = f"phase10_02C_{mode}"

    for name, data in {
        "classification_metrics": classification,
        "probability_metrics": probabilities,
        "pooled_selective_metrics": pooled,
        "common_range_aurc": aurc,
        "loss_sensitivity": loss_sensitivity
    }.items():

        save_table(
            data,
            f"{prefix}_{name}.csv"
        )

    pd.DataFrame(CHECKS).to_csv(
        VALIDATED /
        f"{prefix}_validation_checks.csv",
        index=False
    )

    if not args.execute:

        sources = [
            Path(__file__),
            STATISTICAL_SOURCE,
            STATISTICAL_CONTRACT,

            CONFIGS /
            "05C_final_calibration_protocol.json",

            CONFIGS /
            "phase10_02A_outcome_evaluation_contract.json"
        ]

        contract = {
            "research_name": "DSHC",
            "phase": 10,
            "step": "02C",

            "secondary_evaluator_implemented": True,
            "synthetic_metrics_validated": True,

            "classification_levels": [
                "parent", "child"
            ],

            "probability_models": [
                "D02",
                "E00",
                "E03",
                "E04",
                "E03_RECALIBRATED",
                "E04_RECALIBRATED"
            ],

            "aurc_coverage_grid": COVERAGE_GRID,

            "aurc_convention":
                "Unnormalized trapezoidal area on common "
                "feasible registered nominal coverage grid",

            "aurc_minimum_points": 2,
            "aurc_extrapolation": False,

            "secondary_auc_comparisons": COMPARISONS,

            "backoff_costs": [0.25, 0.50, 0.75],
            "review_costs": [0.25, 0.50, 0.75],

            "primary_comparisons_modified": False,
            "primary_coverage_modified": False,

            "additional_sensitivity_runner_complete": False,

            "outer_test_access_authorized": False,
            "formal_hypothesis_testing_authorized": False,

            "source_artifacts": {
                relative(path): sha256(path)
                for path in sources
            }
        }

        CONTRACT.write_text(
            json.dumps(contract, indent=2),
            encoding="utf-8"
        )

    print("\n" + "=" * 72)
    print("02C | FINAL SECONDARY EVALUATION SUMMARY")
    print("=" * 72)

    print("Evaluation mode              :", mode.upper())
    print("Evaluation records           :", len(frame))
    print("Classification profiles      :", len(classification))
    print("Probability profiles         :", len(probabilities))
    print("Pooled selective profiles    :", len(pooled))
    print("Common-range comparisons     :", len(aurc))
    print("Pooled cost profiles         :", len(loss_sensitivity))
    print("Validation checks            :", len(CHECKS))
    print("Failed validation checks     : 0")

    print("\nPOOLED PROBABILITY PROFILES")

    print(
        probabilities.loc[
            probabilities["fold"].eq("POOLED"),
            [
                "model",
                "average_precision",
                "auroc",
                "brier_score",
                "log_loss"
            ]
        ].to_string(index=False)
    )

    print("\nCOMMON-RANGE AURC PROFILES")

    print(aurc.to_string(index=False))

    print("\nRESEARCH STATUS")
    print("Classification metrics        : INTEGRATED")
    print("Probability metrics           : INTEGRATED")
    print("Probability recalibration     : INTEGRATED")
    print("Pooled selective metrics      : INTEGRATED")
    print("Common-range AURC             : VALIDATED")
    print("Loss cost sensitivity         : VALIDATED")
    print("Primary specifications        : PRESERVED")
    print("Additional model training     : NO")

    if not args.execute:

        print("Remaining sensitivity runner  : PENDING")
        print("Outer test access             : BLOCKED")
        print("Primary hypotheses H1/H2/H3   : UNTESTED")
        print("Formal hypothesis testing     : BLOCKED")

    print("\n" + "=" * 72)
    print("02C | SECONDARY EVALUATION COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
