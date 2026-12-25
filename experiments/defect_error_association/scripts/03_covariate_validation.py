from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
BASE = ROOT / "experiments/baselines"
WORK = ROOT / "experiments/defect_error_association"
OUT = WORK / "outputs"

V = OUT / "validated"
T = OUT / "tables"
F = OUT / "figures"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

DEFECTS = [
    "non_conformance",
    "non_singularity",
    "ambiguity_cue_present"
]

PRIMARY = "child_exact_set_error"

CORE = [
    "log_word_count",
    "gold_child_cardinality",
    "mean_gold_label_training_prevalence",
    "any_training_absent_gold_label"
]

SENSITIVITY = [
    "contains_mandatory_modal",
    "contains_weak_modal",
    "contains_and"
]

COVARIATES = CORE + SENSITIVITY

BINARY = [
    "any_training_absent_gold_label"
] + SENSITIVITY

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

    path.write_text(json.dumps(
        data, indent=2, allow_nan=False
    ))

    SAVED.append(path)


def save_figure(filename):

    path = F / filename

    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 5 | DEFECT-ERROR ASSOCIATION")
print("03 | ADJUSTMENT COVARIATE VALIDATION")
print("=" * 72)

# ============================================================
# 1. ARTIFACT INTEGRITY
# ============================================================

for directory in [BASE / "outputs/validated", V]:

    for path in sorted(directory.glob("*manifest.json")):

        if directory == V and path.name.startswith("03_"):
            continue

        manifest = read_json(path)

        if "exported_artifacts" not in manifest:
            continue

        check(
            f"Inherited manifest: {path.name}",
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
    "Frozen release unchanged",
    release_hash == initial["frozen_release_manifest_sha256"]
)

for artifact in release["artifacts"]:
    assert sha256(
        FREEZE / artifact["path"]
    ) == artifact["sha256"]

check("Frozen artifact count", len(release["artifacts"]) == 422)

authorization = read_json(
    WORK / "configs/00_phase5_authorization.json"
)

check(
    "Development implementation authorized",
    authorization["development_implementation_allowed"]
)

check(
    "Reserved partitions remain blocked",
    not authorization["outer_test_access_allowed"]
    and not authorization["reserved_calibration_access_allowed"]
)

check(
    "Formal hypothesis testing remains blocked",
    not authorization["formal_hypothesis_testing_allowed"]
)

# ============================================================
# 2. LOAD AND VALIDATE COVARIATES
# ============================================================

datasets = {}
profiles = []
support_rows = []

for fold, expected in {1: 860, 2: 934, 3: 779}.items():

    frame = pd.read_csv(
        V / f"fold_{fold}/01_association_dataset.csv",
        dtype={
            "requirementID": str,
            "projectID": str,
            "leakage_group": str
        },
        keep_default_na=False
    )

    check(
        f"Fold {fold}: expected population",
        len(frame) == expected
        and frame["requirementID"].is_unique
        and frame["outer_fold"].eq(fold).all()
    )

    check(
        f"Fold {fold}: required covariates",
        set(COVARIATES) <= set(frame.columns)
    )

    check(
        f"Fold {fold}: finite numerical values",
        np.isfinite(
            frame[COVARIATES].to_numpy(dtype=float)
        ).all()
    )

    check(
        f"Fold {fold}: valid word counts",
        frame["word_count"].gt(0).all()
    )

    check(
        f"Fold {fold}: log word count reconciled",
        np.allclose(
            frame["log_word_count"],
            np.log1p(frame["word_count"])
        )
    )

    check(
        f"Fold {fold}: valid gold cardinality",
        frame["gold_child_cardinality"].between(1, 40).all()
        and np.equal(
            frame["gold_child_cardinality"],
            np.floor(frame["gold_child_cardinality"])
        ).all()
    )

    check(
        f"Fold {fold}: valid label prevalence",
        frame[
            "mean_gold_label_training_prevalence"
        ].between(0, 1).all()
    )

    for variable in BINARY + DEFECTS + [PRIMARY]:

        check(
            f"Fold {fold}: binary {variable}",
            frame[variable].isin([0, 1]).all()
        )

    for variable in COVARIATES:

        values = frame[variable]

        profiles.append({
            "outer_fold": fold,
            "covariate": variable,
            "records": len(values),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "mean": float(values.mean()),
            "median": float(values.median()),
            "standard_deviation": float(values.std()),
            "unique_values": int(values.nunique()),
            "constant": values.nunique() == 1
        })

    for variable in BINARY:

        for level in [0, 1]:

            subset = frame.loc[frame[variable].eq(level)]

            support_rows.append({
                "outer_fold": fold,
                "covariate": variable,
                "value": level,
                "records": len(subset),
                "errors": int(subset[PRIMARY].sum()),
                "correct": int(subset[PRIMARY].eq(0).sum()),
                "components": subset["leakage_group"].nunique()
            })

    datasets[fold] = frame

check(
    "All development slots available",
    sum(map(len, datasets.values())) == 2573
)

save_csv(T / "03_covariate_profiles.csv", profiles)
save_csv(T / "03_binary_covariate_support.csv", support_rows)

# ============================================================
# 3. STANDARDIZED MEAN DIFFERENCES
# ============================================================

def standardized_mean_difference(a, b):

    if len(a) < 2 or len(b) < 2:
        return np.nan

    difference = float(a.mean() - b.mean())

    denominator = np.sqrt(
        (a.var(ddof=1) + b.var(ddof=1)) / 2
    )

    if denominator == 0:
        return 0.0 if difference == 0 else np.nan

    return float(difference / denominator)


balance_rows = []

for fold, frame in datasets.items():

    for defect in DEFECTS:

        exposed = frame[defect].eq(1)

        for variable in COVARIATES:

            a = frame.loc[exposed, variable]
            b = frame.loc[~exposed, variable]

            smd = standardized_mean_difference(a, b)

            balance_rows.append({
                "outer_fold": fold,
                "defect": defect,
                "covariate": variable,
                "present_records": len(a),
                "absent_records": len(b),
                "mean_present": float(a.mean()),
                "mean_absent": float(b.mean()),
                "standardized_mean_difference": smd,
                "absolute_smd": abs(smd),
                "smd_undefined": not np.isfinite(smd)
            })

balance = pd.DataFrame(balance_rows)

check(
    "Expected balance diagnostic count",
    len(balance) == 63
)

save_csv(T / "03_defect_covariate_balance.csv", balance)

# ============================================================
# 4. CORRELATION AND DESIGN DIAGNOSTICS
# ============================================================

correlation_rows = []
design_rows = []

for fold, frame in datasets.items():

    columns = DEFECTS + COVARIATES + [PRIMARY]

    correlation = frame[columns].corr(method="pearson")

    for first in columns:
        for second in columns:

            correlation_rows.append({
                "outer_fold": fold,
                "variable_1": first,
                "variable_2": second,
                "pearson_correlation":
                    correlation.loc[first, second]
            })

    for defect in DEFECTS:

        for model, controls in [
            ("A01", []),
            ("A02", CORE),
            ("A03", COVARIATES)
        ]:

            selected = [defect] + controls

            x = frame[selected].to_numpy(dtype=float)

            std = x.std(axis=0)
            variable_mask = std > 0

            standardized = np.zeros_like(x)

            standardized[:, variable_mask] = (
                x[:, variable_mask]
                - x[:, variable_mask].mean(axis=0)
            ) / std[variable_mask]

            design = np.column_stack([
                np.ones(len(frame)),
                standardized
            ])

            singular = np.linalg.svd(
                design,
                compute_uv=False
            )

            rank = np.linalg.matrix_rank(design)

            condition = (
                float(singular[0] / singular[-1])
                if rank == design.shape[1]
                else np.nan
            )

            design_rows.append({
                "outer_fold": fold,
                "defect": defect,
                "model": model,
                "records": len(frame),
                "design_columns": design.shape[1],
                "matrix_rank": int(rank),
                "rank_deficient": rank < design.shape[1],
                "condition_number": condition,
                "correct_records":
                    int(frame[PRIMARY].eq(0).sum()),
                "diagnostic_scope":
                    "Within-fold design; fold indicators excluded"
            })

correlations = pd.DataFrame(correlation_rows)
designs = pd.DataFrame(design_rows)

save_csv(
    T / "03_covariate_correlations.csv",
    correlations
)

save_csv(
    T / "03_regression_design_diagnostics.csv",
    designs
)

check(
    "Expected design diagnostics",
    len(designs) == 27
)

# ============================================================
# 5. JOINT EXPOSURE-OUTCOME SUPPORT
# ============================================================

joint_rows = []

for fold, frame in datasets.items():

    for defect in DEFECTS:

        for exposure in [0, 1]:

            for outcome in [0, 1]:

                subset = frame.loc[
                    frame[defect].eq(exposure)
                    & frame[PRIMARY].eq(outcome)
                ]

                joint_rows.append({
                    "outer_fold": fold,
                    "defect": defect,
                    "exposure": exposure,
                    "error": outcome,
                    "records": len(subset),
                    "components":
                        subset["leakage_group"].nunique()
                })

joint = pd.DataFrame(joint_rows)

save_csv(
    T / "03_joint_exposure_outcome_support.csv",
    joint
)

check("Expected joint support profiles", len(joint) == 36)

# ============================================================
# 6. FIGURES
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

# Figure 1: Primary defect covariate balance.

nc = balance.loc[
    balance["defect"].eq("non_conformance")
]

positions = np.arange(len(COVARIATES))

plt.figure(figsize=(10, 6))

for index, fold in enumerate([1, 2, 3]):

    subset = (
        nc.loc[nc["outer_fold"].eq(fold)]
        .set_index("covariate")
        .loc[COVARIATES]
    )

    plt.barh(
        positions + (index - 1) * 0.24,
        subset["standardized_mean_difference"],
        height=0.24,
        label=f"Fold {fold}"
    )

plt.axvline(0, color="black", linewidth=0.8)
plt.yticks(
    positions,
    [name.replace("_", " ") for name in COVARIATES]
)
plt.xlabel("Standardized mean difference")
plt.title("Non-conformance Covariate Balance")
plt.legend()

save_figure("03_non_conformance_covariate_balance.png")

# Figure 2: Requirement length by defect status.

length_data = []
length_labels = []

for fold, frame in datasets.items():

    for exposure in [0, 1]:

        length_data.append(
            frame.loc[
                frame["non_conformance"].eq(exposure),
                "word_count"
            ].to_numpy()
        )

        length_labels.append(
            f"F{fold} {'NC' if exposure else 'No NC'}"
        )

plt.figure(figsize=(9, 5))
plt.boxplot(length_data, tick_labels=length_labels)
plt.ylabel("Requirement word count")
plt.title("Requirement Length by Non-conformance Status")

save_figure("03_requirement_length_by_non_conformance.png")

# Figure 3: Covariate correlations per fold.

fig, axes = plt.subplots(1, 3, figsize=(14, 5))

for ax, (fold, frame) in zip(axes, datasets.items()):

    matrix = frame[COVARIATES].corr()

    image = ax.imshow(
        matrix,
        vmin=-1,
        vmax=1,
        cmap="coolwarm"
    )

    ax.set_xticks(range(len(COVARIATES)))
    ax.set_yticks(range(len(COVARIATES)))

    ax.set_xticklabels(
        [f"X{i+1}" for i in range(len(COVARIATES))],
        rotation=45
    )

    ax.set_yticklabels(
        [f"X{i+1}" for i in range(len(COVARIATES))]
    )

    ax.set_title(f"Fold {fold}")

fig.colorbar(image, ax=axes, shrink=0.7)
fig.suptitle("Adjustment Covariate Correlations")

path = F / "03_covariate_correlation_matrices.png"
fig.savefig(path, dpi=300, bbox_inches="tight")
plt.close(fig)
SAVED.append(path)

# ============================================================
# 7. ADJUSTMENT CONFIGURATION
# ============================================================

contract = {
    "primary_outcome": PRIMARY,
    "primary_exposure": "non_conformance",
    "secondary_exposure": "non_singularity",
    "exploratory_exposure": "ambiguity_cue_present",

    "models": {
        "A01": [],
        "A02": CORE + ["outer_fold"],
        "A03": COVARIATES + ["outer_fold"]
    },

    "outer_fold_encoding":
        "Categorical indicators with a reference fold",

    "primary_adjustment_model": "A02",
    "sensitivity_adjustment_model": "A03",
    "primary_estimand": "Adjusted marginal risk difference",

    "gold_covariates_diagnostic_only": True,
    "covariate_selection_based_on_observed_effects": False,
    "automatic_covariate_removal_allowed": False,
    "rank_deficiency_requires_feasibility_review": True,
    "undefined_smd_policy": "Report missing",
    "association_is_causal": False,

    "development_diagnostics_only": True,
    "independent_record_pooling_allowed": False,
    "formal_hypothesis_testing_performed": False,
    "association_models_fitted": False,
    "outer_test_access": False,
    "reserved_calibration_access": False
}

save_json(
    WORK / "configs/03_adjustment_covariate_contract.json",
    contract
)

save_csv(
    T / "03_covariate_index.csv",
    [
        {"index": f"X{i+1}", "covariate": variable}
        for i, variable in enumerate(COVARIATES)
    ]
)

# ============================================================
# 8. ARTIFACT PRESERVATION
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

check(
    "Three diagnostic figures generated",
    sum(p.suffix == ".png" for p in SAVED) == 3
)

save_csv(
    T / "03_covariate_validation_checks.csv",
    CHECKS
)

# ============================================================
# 9. MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",
    "phase": 5,
    "script": "03",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,
    "development_oof_slots": 2573,
    "adjustment_covariates": len(COVARIATES),
    "covariate_profiles": len(profiles),
    "balance_diagnostics": len(balance),
    "design_diagnostics": len(designs),
    "rank_deficient_designs":
        int(designs["rank_deficient"].sum()),
    "figures_generated": 3,
    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,
    "covariate_validation_completed": True,
    "association_models_fitted": False,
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
    V / "03_covariate_validation_manifest.json",
    manifest
)

# ============================================================
# 10. COMPACT TERMINAL SUMMARY
# ============================================================

nc_summary = nc.pivot(
    index="covariate",
    columns="outer_fold",
    values="standardized_mean_difference"
).loc[COVARIATES]

nc_summary.columns = ["Fold_1", "Fold_2", "Fold_3"]

report = f"""
========================================================================
03 | FINAL COVARIATE VALIDATION SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Development OOF slots        : 2573
Adjustment covariates        : 7
Balance diagnostics          : {len(balance)}
Regression design diagnostics: {len(designs)}
Rank-deficient designs       : {designs["rank_deficient"].sum()}
Zero joint-support cells     : {joint["records"].eq(0).sum()}
Figures generated            : 3
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

PRIMARY DEFECT COVARIATE BALANCE (SMD)
{nc_summary.round(4).to_string()}

RESEARCH STATUS
Covariate validation         : COMPLETED
Adjustment specifications    : REGISTERED
Association model fitting    : NOT STARTED
Formal hypothesis testing    : BLOCKED
Reserved calibration access  : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

print(report)

(
    OUT / "reports/03_covariate_validation_report.txt"
).write_text(report)
