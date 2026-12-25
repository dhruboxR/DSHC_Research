from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd

from scipy.stats import spearmanr, kendalltau

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
BASE = ROOT / "experiments/baselines"
ASSOC = ROOT / "experiments/defect_error_association"
WORK = ROOT / "experiments/error_prediction"

OUT = WORK / "outputs"
V = OUT / "validated"
T = OUT / "tables"
F = OUT / "figures"
C = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

META = [
    "outer_fold", "crossfit_fold", "requirementID",
    "projectID", "leakage_group"
]

TARGET = "child_exact_set_error"
SCORE = "estimated_error_probability"

FOLDS = {1: 860, 2: 934, 3: 779}

ESTIMATORS = [f"E{i:02d}" for i in range(10)]
OPERATIONAL = [e for e in ESTIMATORS if e != "E07"]

CHECKS, SAVED, VERIFIED = [], [], []


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    return pd.read_csv(
        path,
        dtype={
            "requirementID": str,
            "projectID": str,
            "leakage_group": str
        },
        keep_default_na=False
    )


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


def save_figure(filename):
    path = F / filename
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 6 | DEFECT-INFORMED ERROR PREDICTION")
print("07 | SCORE DISTRIBUTION DIAGNOSTICS")
print("=" * 72)


# ============================================================
# 1. ARTIFACT INTEGRITY
# ============================================================

verified = {}

for directory in [
    BASE / "outputs/validated",
    ASSOC / "outputs/validated",
    V
]:

    for path in sorted(directory.glob("*manifest.json")):

        if directory == V and path.name.startswith("07_"):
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

            assert sha256(ROOT / relative) == expected, relative

            if relative in verified:
                assert verified[relative] == expected

            verified[relative] = expected


release_path = FREEZE / "DSHC_v1_release_manifest.json"
release = read_json(release_path)
release_hash = sha256(release_path)

initial = read_json(V / "00_phase6_workspace_manifest.json")

check(
    "Frozen release unchanged",
    release_hash == initial["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:
    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check("Frozen artifact count", len(release["artifacts"]) == 422)

auth = read_json(C / "00_phase6_authorization.json")

check(
    "Development diagnostics authorized",
    auth["development_implementation_allowed"]
)

check(
    "Reserved evaluation remains blocked",
    not auth["outer_test_access_allowed"]
    and not auth["reserved_calibration_access_allowed"]
    and not auth["formal_hypothesis_testing_allowed"]
)

check(
    "In-sample evaluation prohibited",
    not auth["in_sample_performance_claims_allowed"]
)

previous = read_json(
    V / "06_oracle_standalone_estimators_manifest.json"
)

check(
    "Oracle and standalone training completed",
    previous["oracle_standalone_estimators_trained"]
    and previous["oracle_isolation_validated"]
)


def verify_source(path):

    relative = str(path.relative_to(ROOT))

    check(
        f"Verified source: {relative}",
        relative in verified
        and sha256(path) == verified[relative]
    )


# ============================================================
# 2. LOAD DIAGNOSTIC SCORES
# ============================================================

frames = []

for script in ["03", "04", "05", "06"]:

    path = (
        OUT / "predictions" /
        f"{script}_in_sample_fit_diagnostic_scores.csv"
    )

    verify_source(path)

    frame = read_csv(path)

    check(
        f"Script {script}: operational scores only",
        set(frame["estimator"]) <= set(OPERATIONAL)
    )

    frames.append(frame)

operational = pd.concat(frames, ignore_index=True)

oracle_path = (
    OUT / "predictions/oracle_only/06_E07_diagnostic_scores.csv"
)

verify_source(oracle_path)
oracle = read_csv(oracle_path)

check(
    "Oracle score isolation",
    oracle["estimator"].eq("E07").all()
    and oracle["oracle_only"].eq(True).all()
    and oracle["policy_selection_eligible"].eq(False).all()
)

check(
    "Operational diagnostic score count",
    len(operational) == 2573 * 9
)

check(
    "Oracle diagnostic score count",
    len(oracle) == 2573
)

scores = pd.concat(
    [
        operational[META + [
            "estimator", SCORE,
            "score_role", "evaluation_eligible"
        ]],
        oracle[META + [
            "estimator", SCORE,
            "score_role", "evaluation_eligible"
        ]]
    ],
    ignore_index=True
)

check(
    "All diagnostic scores available",
    len(scores) == 25730
)

check(
    "All estimator configurations available",
    set(scores["estimator"]) == set(ESTIMATORS)
)

check(
    "Unique score identifiers",
    not scores.duplicated([
        "outer_fold", "requirementID", "estimator"
    ]).any()
)

check(
    "All scores finite and bounded",
    np.isfinite(scores[SCORE]).all()
    and scores[SCORE].between(0, 1).all()
)

check(
    "All scores marked as training diagnostics",
    scores["score_role"].eq(
        "IN_SAMPLE_FIT_DIAGNOSTIC"
    ).all()
    and scores["evaluation_eligible"].eq(False).all()
)

check(
    "Gold outcomes excluded from score exports",
    TARGET not in scores.columns
)


# ============================================================
# 3. SCORE DISTRIBUTION PROFILES
# ============================================================

profiles = []
matched = []

for fold, expected in FOLDS.items():

    supervision_path = (
        V / f"fold_{fold}/01_error_supervision.csv"
    )

    verify_source(supervision_path)
    supervision = read_csv(supervision_path)

    check(
        f"Fold {fold}: supervision integrity",
        len(supervision) == expected
        and supervision["requirementID"].is_unique
        and supervision[TARGET].isin([0, 1]).all()
    )

    prevalence = float(supervision[TARGET].mean())

    fold_scores = {}

    for estimator_id in ESTIMATORS:

        part = scores.loc[
            scores["outer_fold"].eq(fold)
            & scores["estimator"].eq(estimator_id)
        ].copy()

        check(
            f"Fold {fold}/{estimator_id}: population alignment",
            len(part) == expected
            and part["requirementID"].is_unique
            and set(part["requirementID"])
            == set(supervision["requirementID"])
        )

        part = (
            part.set_index("requirementID")
            .loc[supervision["requirementID"]]
            .reset_index()
        )

        check(
            f"Fold {fold}/{estimator_id}: metadata alignment",
            part[META].equals(supervision[META])
        )

        p = part[SCORE].to_numpy(dtype=float)
        q = np.quantile(p, [0.05, 0.25, 0.5, 0.75, 0.95])

        profiles.append({
            "outer_fold": fold,
            "estimator": estimator_id,
            "records": expected,
            "minimum": float(p.min()),
            "q05": float(q[0]),
            "q25": float(q[1]),
            "median": float(q[2]),
            "q75": float(q[3]),
            "q95": float(q[4]),
            "maximum": float(p.max()),
            "mean": float(p.mean()),
            "std": float(p.std()),
            "unique_scores": int(np.unique(p).size),
            "fraction_below_005": float((p < 0.05).mean()),
            "fraction_above_095": float((p > 0.95).mean()),
            "fraction_above_099": float((p > 0.99).mean()),
            "training_error_prevalence": prevalence,
            "mean_score_minus_prevalence":
                float(p.mean() - prevalence),
            "oracle_only": estimator_id == "E07",
            "evaluation_eligible": False
        })

        fold_scores[estimator_id] = p

    # Compare primary fitted scores on identical records.

    p03 = fold_scores["E03"]
    p04 = fold_scores["E04"]
    difference = p04 - p03

    nonconstant = (
        np.ptp(p03) > 0 and np.ptp(p04) > 0
    )

    pearson = (
        float(np.corrcoef(p03, p04)[0, 1])
        if nonconstant else np.nan
    )

    spearman = (
        float(spearmanr(p03, p04).statistic)
        if nonconstant else np.nan
    )

    kendall = (
        float(kendalltau(p03, p04).statistic)
        if nonconstant else np.nan
    )

    # Compare fitted rankings without using gold outcomes.
    # These are not operational threshold selections.

    row = {
        "outer_fold": fold,
        "records": expected,
        "pearson_correlation": pearson,
        "spearman_correlation": spearman,
        "kendall_tau": kendall,
        "mean_absolute_difference":
            float(np.abs(difference).mean()),
        "maximum_absolute_difference":
            float(np.abs(difference).max()),
        "fraction_change_above_001":
            float((np.abs(difference) > 0.01).mean()),
        "fraction_change_above_005":
            float((np.abs(difference) > 0.05).mean()),
        "evaluation_eligible": False
    }

    ids = supervision["requirementID"].astype(str).to_numpy()

    rank03 = np.lexsort((ids, p03))
    rank04 = np.lexsort((ids, p04))

    for fraction in [0.6, 0.7, 0.8, 0.9]:

        n = int(np.ceil(expected * fraction))

        first = set(rank03[:n])
        second = set(rank04[:n])

        row[f"ranking_overlap_at_{int(fraction * 100)}"] = (
            len(first & second) / n
        )

    matched.append(row)


profiles = pd.DataFrame(profiles)
matched = pd.DataFrame(matched)

check("Thirty score profiles", len(profiles) == 30)

check(
    "Three primary ranking comparisons",
    len(matched) == 3
)

check(
    "Score profile population reconciled",
    profiles["records"].sum() == 25730
)

check(
    "Nine operational configurations",
    profiles.loc[
        ~profiles["oracle_only"], "estimator"
    ].nunique() == 9
)

save_csv(
    T / "07_score_distribution_profiles.csv",
    profiles
)

save_csv(
    T / "07_primary_score_ranking_diagnostics.csv",
    matched
)


# ============================================================
# 4. COEFFICIENT STABILITY
# ============================================================

coefficient_paths = [
    T / "03_traditional_estimator_coefficients.csv",
    T / "04_primary_estimator_coefficients.csv",
    T / "05_secondary_estimator_coefficients.csv",
    T / "06_oracle_standalone_coefficients.csv"
]

coefficient_frames = []

for path in coefficient_paths:

    verify_source(path)

    coefficient_frames.append(
        read_csv(path)[[
            "outer_fold",
            "estimator",
            "feature",
            "standardized_coefficient",
            "constant_feature"
        ]]
    )

coefficients = pd.concat(
    coefficient_frames, ignore_index=True
)

contract_path = (
    BASE / "configs/13A_canonical_feature_contract.json"
)

verify_source(contract_path)

contract = read_json(contract_path)
FEATURES = contract["feature_columns"]

check(
    "Expected total coefficient profiles",
    len(coefficients) == 3165
)

check(
    "Unique coefficient identifiers",
    not coefficients.duplicated([
        "outer_fold", "estimator", "feature"
    ]).any()
)

check(
    "Finite coefficients",
    np.isfinite(
        coefficients["standardized_coefficient"]
    ).all()
)

for fold in FOLDS:

    for estimator_id in ESTIMATORS:

        part = coefficients.loc[
            coefficients["outer_fold"].eq(fold)
            & coefficients["estimator"].eq(estimator_id)
        ]

        check(
            f"Fold {fold}/{estimator_id}: coefficient schema",
            part["feature"].tolist()
            == FEATURES[estimator_id]
        )

stability_rows = []

for (estimator_id, feature), part in coefficients.groupby(
    ["estimator", "feature"]
):

    values = part["standardized_coefficient"].to_numpy()

    check(
        f"{estimator_id}/{feature}: three coefficients",
        len(values) == 3
    )

    stability_rows.append({
        "estimator": estimator_id,
        "feature": feature,
        "mean_coefficient": float(values.mean()),
        "coefficient_std": float(values.std()),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "positive_folds": int((values > 0).sum()),
        "negative_folds": int((values < 0).sum()),
        "zero_folds": int((values == 0).sum()),
        "constant_folds": int(
            part["constant_feature"].eq(True).sum()
        ),
        "direction_reversal": bool(
            (values > 0).any() and (values < 0).any()
        ),
        "oracle_only": estimator_id == "E07"
    })

stability = pd.DataFrame(stability_rows)

save_csv(
    T / "07_coefficient_stability_profiles.csv",
    stability
)

defects = stability.loc[
    stability["feature"].str.startswith("predicted_")
    & stability["feature"].str.endswith("_probability")
    & stability["feature"].str.contains(
        "conformance|singularity|ambiguity",
        regex=True
    )
].copy()

save_csv(
    T / "07_predicted_defect_coefficient_stability.csv",
    defects
)


# ============================================================
# 5. RECONCILE PRIMARY TRAINING DIAGNOSTICS
# ============================================================

historical_path = (
    T / "04_matched_primary_training_diagnostics.csv"
)

verify_source(historical_path)

historical = read_csv(historical_path)

reconciled = matched.merge(
    historical,
    on="outer_fold",
    suffixes=("_new", "_old"),
    validate="one_to_one"
)

check(
    "Primary score correlations reproduced",
    np.allclose(
        reconciled["pearson_correlation"],
        reconciled["score_correlation"],
        atol=1e-12,
        rtol=0
    )
)

check(
    "Primary absolute score differences reproduced",
    np.allclose(
        reconciled["mean_absolute_difference"],
        reconciled["mean_absolute_score_difference"],
        atol=1e-12,
        rtol=0
    )
)


# ============================================================
# 6. DIAGNOSTIC FIGURES
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

# Figure 1: Operational score concentration.

fig, axes = plt.subplots(1, 3, figsize=(14, 5))

for ax, fold in zip(axes, FOLDS):

    data = [
        operational.loc[
            operational["outer_fold"].eq(fold)
            & operational["estimator"].eq(e),
            SCORE
        ].to_numpy()
        for e in OPERATIONAL
    ]

    ax.boxplot(
        data,
        tick_labels=OPERATIONAL,
        showfliers=False
    )

    ax.tick_params(axis="x", rotation=45)
    ax.set_ylim(0, 1)
    ax.set_title(f"Fold {fold}")
    ax.set_ylabel("Fitted error probability")

fig.suptitle("Operational Training Score Distributions")

save_figure("07_operational_score_concentration.png")


# Figure 2: Score saturation.

plt.figure(figsize=(10, 5))

positions = np.arange(len(OPERATIONAL))

for index, fold in enumerate(FOLDS):

    part = (
        profiles.loc[
            profiles["outer_fold"].eq(fold)
            & ~profiles["oracle_only"]
        ]
        .set_index("estimator")
        .loc[OPERATIONAL]
    )

    plt.bar(
        positions + (index - 1) * 0.25,
        part["fraction_above_095"] * 100,
        width=0.25,
        label=f"Fold {fold}"
    )

plt.xticks(positions, OPERATIONAL)
plt.ylabel("Scores above 0.95 (%)")
plt.title("High Error Score Concentration")
plt.legend()

save_figure("07_high_score_concentration.png")


# Figure 3: E03/E04 fitted ranking overlap.

plt.figure(figsize=(8, 5))

fractions = [60, 70, 80, 90]

for _, row in matched.iterrows():

    overlap = [
        row[f"ranking_overlap_at_{value}"] * 100
        for value in fractions
    ]

    plt.plot(
        fractions,
        overlap,
        marker="o",
        label=f"Fold {int(row['outer_fold'])}"
    )

plt.xticks(fractions)
plt.xlabel("Lowest-score subset size (%)")
plt.ylabel("Matched ranking overlap (%)")
plt.title("E03/E04 In-sample Ranking Agreement")
plt.legend()

save_figure("07_primary_ranking_overlap.png")


# ============================================================
# 7. DIAGNOSTIC CONTRACT
# ============================================================

save_json(
    C / "07_score_diagnostics_contract.json",
    {
        "score_role": "IN_SAMPLE_FIT_DIAGNOSTIC",
        "estimators_inspected": ESTIMATORS,
        "operational_estimators": OPERATIONAL,
        "oracle_estimator": "E07",
        "oracle_operationally_eligible": False,
        "primary_comparison": ["E03", "E04"],
        "ranking_overlap_fractions": [0.6, 0.7, 0.8, 0.9],
        "ranking_tie_break": "Requirement ID",
        "ranking_diagnostics_only": True,
        "operational_threshold_selection_performed": False,
        "independent_calibration_assessment_performed": False,
        "performance_evaluation_performed": False,
        "formal_hypothesis_testing_performed": False,
        "outer_test_access": False,
        "reserved_calibration_access": False
    }
)


# ============================================================
# 8. ARTIFACT PRESERVATION
# ============================================================

for relative, expected in verified.items():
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

check(
    "Three diagnostic figures generated",
    sum(p.suffix == ".png" for p in SAVED) == 3
)

save_csv(
    T / "07_score_diagnostic_validation_checks.csv",
    CHECKS
)


# ============================================================
# 9. REPORT AND MANIFEST
# ============================================================

display = matched[[
    "outer_fold",
    "spearman_correlation",
    "kendall_tau",
    "ranking_overlap_at_80",
    "fraction_change_above_001"
]]

report = f"""
========================================================================
07 | FINAL SCORE DIAGNOSTICS SUMMARY
========================================================================
Inherited artifacts verified : {len(verified)}
Frozen artifacts verified    : 422
Estimator configurations     : 10
Score distribution profiles  : {len(profiles)}
Operational diagnostic scores: {len(operational)}
Oracle diagnostic scores     : {len(oracle)}
Total diagnostic scores      : {len(scores)}
Coefficient profiles         : {len(coefficients)}
Coefficient stability rows   : {len(stability)}
Figures generated            : 3
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

PRIMARY RANKING DIAGNOSTICS
{display.round(5).to_string(index=False)}

RESEARCH STATUS
Score distribution analysis  : COMPLETED
Primary score reconciliation : PASS
Coefficient stability        : DOCUMENTED
Oracle isolation             : PRESERVED
Independent calibration      : NOT PERFORMED
Independent evaluation       : NOT PERFORMED
Formal hypothesis testing    : BLOCKED
Reserved calibration access  : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

report_path = OUT / "reports/07_score_diagnostics_report.txt"
report_path.write_text(report)
SAVED.append(report_path)

manifest = {
    "research_name": "DSHC",
    "phase": 6,
    "script": "07",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "verified_inherited_artifacts": len(verified),
    "frozen_artifacts_verified": 422,
    "estimator_configurations": 10,
    "score_distribution_profiles": len(profiles),
    "operational_diagnostic_scores": len(operational),
    "oracle_diagnostic_scores": len(oracle),
    "total_diagnostic_scores": len(scores),
    "coefficient_profiles": len(coefficients),
    "coefficient_stability_profiles": len(stability),
    "figures_generated": 3,
    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,
    "score_diagnostics_completed": True,
    "primary_score_reconciliation_passed": True,
    "oracle_isolation_preserved": True,
    "independent_calibration_performed": False,
    "independent_evaluation_performed": False,
    "operational_threshold_selection_performed": False,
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
    V / "07_score_diagnostics_manifest.json",
    manifest
)

print(report)
