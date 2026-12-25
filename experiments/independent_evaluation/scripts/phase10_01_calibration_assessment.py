from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path.cwd()
WORK = ROOT / "experiments/independent_evaluation"

CONFIGS = WORK / "configs"
VALIDATED = WORK / "outputs/validated"
TABLES = WORK / "outputs/tables"
FIGURES = WORK / "outputs/figures"

COMPLETION = (
    VALIDATED /
    "phase10_calibration_completion_manifest.json"
)

EXPECTED_HASH = (
    "8669410f218aba125d5475984eba9420bd"
    "8c96673f667739cc0c522c44860d35"
)

EXPECTED_COUNTS = {
    1: 304,
    2: 285,
    3: 290
}

TARGETS = [0.25, 0.50, 0.75]

POLICIES = ["S04", "S05"]

CHECKS = []
GENERATED = []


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


def resolve_path(path):

    path = Path(path)

    if not path.is_absolute():
        path = ROOT / path

    return path.resolve()


def relative(path):

    return str(
        Path(path).resolve().relative_to(ROOT)
    )


def save_csv(frame, filename):

    path = TABLES / filename

    frame.to_csv(path, index=False)

    GENERATED.append(path)


def save_figure(fig, filename):

    path = FIGURES / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    GENERATED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 10 | INDEPENDENT EMPIRICAL EVALUATION")
print("01 | CALIBRATION RESULTS ASSESSMENT")
print("=" * 72)


# ==========================================================
# Verify calibration completion
# ==========================================================

check(
    "Calibration completion checksum verified",
    sha256(COMPLETION) == EXPECTED_HASH
)

completion = read_json(COMPLETION)

check(
    "Calibration status locked",
    completion["status"] == "CALIBRATION_LOCKED"
)

check(
    "All three folds completed",
    sorted(
        completion["completed_outer_folds"]
    ) == [1, 2, 3]
)

for key in [
    "outer_test_outcomes_loaded",
    "primary_probabilities_modified",
    "primary_action_risks_modified"
]:

    check(
        f"Protected condition: {key}",
        completion[key] is False
    )

check(
    "Outer test authorization absent",
    not (
        CONFIGS /
        "11_test_execution_authorization.json"
    ).exists()
)

inventory = {}

for item in completion["exported_artifacts"]:

    path = resolve_path(item["path"])

    check(
        f"Locked artifact checksum: {path.name}",
        path.is_file()
        and sha256(path) == item["sha256"]
    )

    check(
        f"Unique artifact registration: {path.name}",
        path not in inventory
    )

    inventory[path] = item["sha256"]

check(
    "Nine locked calibration artifacts",
    len(inventory) == 9
)


def find_registered(filename):

    matches = [
        path for path in inventory
        if path.name == filename
    ]

    check(
        f"Unique registered artifact: {filename}",
        len(matches) == 1
    )

    return matches[0]


# ==========================================================
# Consolidate calibration parameters
# ==========================================================

recalibration_rows = []
threshold_rows = []
population_rows = []

for fold, expected in EXPECTED_COUNTS.items():

    parameters_path = find_registered(
        f"calibration_outer_{fold:02d}_parameters.json"
    )

    predictions_path = find_registered(
        f"calibration_outer_{fold:02d}_predictions.csv"
    )

    parameters = read_json(parameters_path)

    predictions = pd.read_csv(
        predictions_path,
        dtype={"requirementID": str},
        float_precision="round_trip"
    )

    check(
        f"Fold {fold}: exact population",
        len(predictions) == expected
        and parameters["records"] == expected
    )

    check(
        f"Fold {fold}: requirement identifiers unique",
        predictions["requirementID"].is_unique
    )

    check(
        f"Fold {fold}: calibration role preserved",
        predictions["role"].eq("calibration").all()
    )

    check(
        f"Fold {fold}: outer fold preserved",
        predictions["outer_fold"].eq(fold).all()
    )

    s04 = predictions["S04_risk"].to_numpy(dtype=float)
    s05 = predictions["S05_risk"].to_numpy(dtype=float)

    eligible04 = np.isfinite(s04)
    eligible05 = np.isfinite(s05)

    check(
        f"Fold {fold}: matched action availability",
        np.array_equal(eligible04, eligible05)
    )

    eligible_count = int(eligible04.sum())

    population_rows.append({
        "outer_fold": fold,
        "records": expected,
        "automated_eligible": eligible_count,
        "maximum_coverage": eligible_count / expected,
        "coverage_80_feasible": (
            eligible_count >= np.ceil(0.8 * expected)
        )
    })

    recalibrators = parameters["recalibrators"]

    check(
        f"Fold {fold}: matched recalibration models",
        set(recalibrators) == {"E03", "E04"}
    )

    for estimator, result in recalibrators.items():

        check(
            f"Fold {fold}/{estimator}: fitted status",
            result["status"] == "FITTED"
        )

        slope = float(result["slope"])
        intercept = float(result["intercept"])

        check(
            f"Fold {fold}/{estimator}: valid parameters",
            np.isfinite(slope)
            and np.isfinite(intercept)
            and slope > 0
        )

        recalibration_rows.append({
            "outer_fold": fold,
            "estimator": estimator,
            "records": expected,
            "slope": slope,
            "intercept": intercept,
            "status": result["status"]
        })

    observed_jobs = set()

    for result in parameters["thresholds"]:

        policy = result["policy"]
        target = float(result["target_risk"])

        check(
            f"Fold {fold}: valid registered job",
            policy in POLICIES
            and target in TARGETS
            and (policy, target) not in observed_jobs
        )

        observed_jobs.add((policy, target))

        check(
            f"Fold {fold}/{policy}/{target}: feasible",
            result["feasible"] is True
        )

        threshold = float(result["threshold"])

        reported_risk = float(
            result["empirical_risk"]
        )

        scores = (
            s04 if policy == "S04" else s05
        )

        retained = (
            np.isfinite(scores)
            & (scores <= threshold)
        )

        count = int(retained.sum())

        coverage = count / expected

        check(
            f"Fold {fold}/{policy}/{target}: retained count",
            count == int(result["records"])
        )

        check(
            f"Fold {fold}/{policy}/{target}: coverage reproduced",
            np.isclose(
                coverage,
                result["coverage"],
                atol=1e-12,
                rtol=0
            )
        )

        check(
            f"Fold {fold}/{policy}/{target}: risk target satisfied",
            0 <= reported_risk <= target + 1e-12
        )

        check(
            f"Fold {fold}/{policy}/{target}: minimum support",
            count >= 30
        )

        threshold_rows.append({
            "outer_fold": fold,
            "policy": policy,
            "target_risk": target,
            "threshold": threshold,
            "population": expected,
            "retained_records": count,
            "coverage": coverage,
            "empirical_risk": reported_risk
        })

    check(
        f"Fold {fold}: complete threshold grid",
        observed_jobs == {
            (policy, target)
            for policy in POLICIES
            for target in TARGETS
        }
    )

    print(f"Calibration fold {fold}: VERIFIED")


recalibration = pd.DataFrame(recalibration_rows)

thresholds = pd.DataFrame(threshold_rows)

populations = pd.DataFrame(population_rows)

check(
    "Six recalibration profiles",
    len(recalibration) == 6
)

check(
    "Eighteen threshold profiles",
    len(thresholds) == 18
)


# ==========================================================
# Pooled calibration summaries
# ==========================================================

pooled_rows = []

for target in TARGETS:

    for policy in POLICIES:

        group = thresholds.loc[
            thresholds["target_risk"].eq(target)
            & thresholds["policy"].eq(policy)
        ]

        retained = int(
            group["retained_records"].sum()
        )

        population = int(
            group["population"].sum()
        )

        pooled_risk = np.average(
            group["empirical_risk"],
            weights=group["retained_records"]
        )

        pooled_rows.append({
            "target_risk": target,
            "policy": policy,
            "population": population,
            "retained_records": retained,
            "pooled_coverage": retained / population,
            "pooled_empirical_risk": pooled_risk
        })

pooled = pd.DataFrame(pooled_rows)

comparison = pooled.pivot(
    index="target_risk",
    columns="policy",
    values="pooled_coverage"
).reset_index()

comparison["coverage_difference_S05_minus_S04"] = (
    comparison["S05"] - comparison["S04"]
)


# ==========================================================
# Save result tables
# ==========================================================

save_csv(
    recalibration,
    "phase10_01_recalibration_parameters.csv"
)

save_csv(
    thresholds,
    "phase10_01_calibration_threshold_profiles.csv"
)

save_csv(
    populations,
    "phase10_01_calibration_population_profiles.csv"
)

save_csv(
    pooled,
    "phase10_01_pooled_calibration_results.csv"
)

save_csv(
    comparison,
    "phase10_01_calibration_policy_comparison.csv"
)


# ==========================================================
# FIGURE 01 | Calibration slopes
# ==========================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})

colors = {
    "E03": "#2563EB",
    "E04": "#059669",
    "S04": "#2563EB",
    "S05": "#059669"
}

fig, ax = plt.subplots(figsize=(8, 5))

positions = np.arange(3)
width = 0.32

for i, estimator in enumerate(["E03", "E04"]):

    values = recalibration.loc[
        recalibration["estimator"].eq(estimator)
    ].sort_values("outer_fold")["slope"]

    bars = ax.bar(
        positions + (i - 0.5) * width,
        values,
        width=width,
        color=colors[estimator],
        label=estimator
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=3
    )

ax.axhline(
    1,
    linestyle="--",
    color="#64748B",
    label="Unit slope"
)

ax.set_xticks(positions)
ax.set_xticklabels(["Fold 1", "Fold 2", "Fold 3"])
ax.set_ylim(0, 1.15)
ax.set_ylabel("Recalibration slope")

ax.set_title(
    "Reserved Calibration: Error Probability Slopes",
    fontweight="bold"
)

ax.legend(frameon=False)

save_figure(
    fig,
    "phase10_01_probability_recalibration_slopes.png"
)


# ==========================================================
# FIGURE 02 | Achieved calibration coverage
# ==========================================================

fig, ax = plt.subplots(figsize=(8, 5.5))

positions = np.arange(len(TARGETS))

for i, policy in enumerate(POLICIES):

    values = pooled.loc[
        pooled["policy"].eq(policy)
    ].sort_values("target_risk")["pooled_coverage"]

    bars = ax.bar(
        positions + (i - 0.5) * width,
        values * 100,
        width=width,
        color=colors[policy],
        label=policy
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3,
        fontsize=10
    )

ax.set_xticks(positions)
ax.set_xticklabels(["0.25", "0.50", "0.75"])
ax.set_xlabel("Empirical calibration risk target")
ax.set_ylabel("Pooled automated coverage (%)")
ax.set_ylim(0, 90)

ax.axhline(
    80,
    linestyle="--",
    color="#DC2626",
    label="Primary 80% coverage target"
)

ax.set_title(
    "Reserved Calibration: Risk Target and Coverage",
    fontweight="bold"
)

ax.legend(frameon=False)

save_figure(
    fig,
    "phase10_01_empirical_threshold_coverage.png"
)


# ==========================================================
# Register locked parameter transfer
# ==========================================================

for path, expected_hash in inventory.items():

    check(
        f"Locked artifact unchanged: {path.name}",
        sha256(path) == expected_hash
    )

check(
    "Calibration completion unchanged",
    sha256(COMPLETION) == EXPECTED_HASH
)

contract = {
    "research_name": "DSHC",
    "phase": 10,
    "step": "01",
    "calibration_assessment_completed": True,
    "calibration_completion_sha256": EXPECTED_HASH,
    "calibration_records": 879,
    "recalibrators_available": 6,
    "thresholds_available": 18,
    "registered_risk_targets": TARGETS,
    "primary_classifier": "B02",
    "primary_defect_predictor": "D02",
    "primary_error_comparison": ["E03", "E04"],
    "primary_selective_comparison": ["S04", "S05"],
    "primary_coverage": 0.8,
    "transfer_locked_parameters_without_refitting": True,
    "primary_error_probabilities_unchanged": True,
    "primary_action_risks_unchanged": True,
    "formal_risk_guarantee": False,
    "calibration_results_confirmatory": False,
    "outer_test_access_authorized": False,
    "formal_hypothesis_testing_authorized": False,
    "additional_model_training_authorized": False,
    "hypotheses_tested": False,
    "source_artifacts": {
        relative(path): digest
        for path, digest in inventory.items()
    },
    "generated_artifacts": {
        relative(path): sha256(path)
        for path in GENERATED
    }
}

contract_path = (
    CONFIGS /
    "phase10_01_calibration_transfer_contract.json"
)

contract_path.write_text(
    json.dumps(contract, indent=2),
    encoding="utf-8"
)

GENERATED.append(contract_path)

pd.DataFrame(CHECKS).to_csv(
    VALIDATED /
    "phase10_01_calibration_validation_checks.csv",
    index=False
)


# ==========================================================
# Terminal summary
# ==========================================================

print("\n" + "=" * 72)
print("01 | FINAL CALIBRATION ASSESSMENT SUMMARY")
print("=" * 72)

print("Locked artifacts verified    :", len(inventory))
print("Calibration records          :", populations["records"].sum())
print("Recalibration profiles       :", len(recalibration))
print("Threshold profiles           :", len(thresholds))
print("Pooled calibration profiles   :", len(pooled))
print("Figures generated             : 2")
print("Validation checks             :", len(CHECKS))
print("Failed validation checks      : 0")

print("\nCALIBRATION POPULATION PROFILES")
print(
    populations.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)

print("\nPOOLED CALIBRATION RESULTS")
print(
    pooled.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)

print("\nMATCHED RISK-TARGET COVERAGE COMPARISON")
print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nRESEARCH STATUS")
print("Calibration assessment         : COMPLETED")
print("Calibration parameters         : VERIFIED AND LOCKED")
print("Threshold transfer             : REGISTERED")
print("Primary specifications         : PRESERVED")
print("Independent predictive benefit : NOT ESTABLISHED")
print("Formal risk guarantee          : NOT ESTABLISHED")
print("Additional model training      : NO")
print("Outer test runner              : PENDING")
print("Outer test access              : BLOCKED")
print("Primary hypotheses H1/H2/H3    : UNTESTED")
print("Formal hypothesis testing      : BLOCKED")
print("Frozen artifacts modified      : NO")

print("\n" + "=" * 72)
print("01 | CALIBRATION ASSESSMENT COMPLETED")
print("=" * 72)
