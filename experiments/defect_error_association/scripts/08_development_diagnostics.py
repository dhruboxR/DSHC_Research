from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dshc_adjusted_association import detect_separation

ROOT = Path.home() / "ACRS_CONFERENCE_RESEARCH"
BASE = ROOT / "experiments/baselines"
WORK = ROOT / "experiments/defect_error_association"
OUT = WORK / "outputs"

V = OUT / "validated"
T = OUT / "tables"
F = OUT / "figures"
C = WORK / "configs"

FREEZE = ROOT / "dataset/preparation/outputs/frozen/DSHC_v1"

DEFECTS = [
    "non_conformance",
    "non_singularity",
    "ambiguity_cue_present"
]

OUTCOME = "child_exact_set_error"

CONTROLS = [
    "log_word_count",
    "gold_child_cardinality",
    "mean_gold_label_training_prevalence"
]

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


def save_figure(filename):

    path = F / filename
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 5 | DEFECT-ERROR ASSOCIATION")
print("08 | DEVELOPMENT DIAGNOSTICS")
print("=" * 72)

# ============================================================
# 1. INHERITED ARTIFACT VERIFICATION
# ============================================================

completed = set()

for directory in [BASE / "outputs/validated", V]:

    for path in sorted(directory.glob("*manifest.json")):

        if directory == V and path.name.startswith("08_"):
            continue

        manifest = read_json(path)

        if "exported_artifacts" not in manifest:
            continue

        check(
            path.name,
            manifest["all_validation_checks_passed"]
        )

        if directory == V:
            completed.add(str(manifest["script"]))

        for artifact in manifest["exported_artifacts"]:

            relative = artifact["path"]
            expected = artifact["sha256"]

            assert sha256(ROOT / relative) == expected

            if relative in VERIFIED:
                assert VERIFIED[relative] == expected

            VERIFIED[relative] = expected

check(
    "All eight preceding Phase 5 scripts",
    {f"{i:02d}" for i in range(8)} <= completed
)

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

auth = read_json(C / "00_phase5_authorization.json")

check(
    "Development diagnostics authorized",
    auth["development_implementation_allowed"]
)

check(
    "Formal testing and reserved partitions blocked",
    not auth["formal_hypothesis_testing_allowed"]
    and not auth["outer_test_access_allowed"]
    and not auth["reserved_calibration_access_allowed"]
)

# ============================================================
# 2. RECONCILE PREVIOUS MODEL RESULTS
# ============================================================

a01 = pd.read_csv(
    T / "04_A01_unadjusted_associations.csv"
)

adjusted = pd.read_csv(
    T / "05_adjusted_association_diagnostics.csv"
)

sensitivity = pd.read_csv(
    T / "07_separation_sensitivity_results.csv"
)

check(
    "Nine A01 models estimable",
    len(a01) == 9
    and a01["status"].eq("ESTIMABLE").all()
)

check(
    "Eighteen primary adjusted attempts separated",
    len(adjusted) == 18
    and adjusted["status"].eq(
        "QUASI_COMPLETE_SEPARATION"
    ).all()
)

check(
    "Thirty-six sensitivity attempts",
    len(sensitivity) == 36
)

a04 = sensitivity.loc[
    sensitivity["model"].eq("A04")
].copy()

a05 = sensitivity.loc[
    sensitivity["model"].eq("A05")
].copy()

check(
    "All 27 penalized models estimable",
    len(a04) == 27
    and a04["status"].eq("ESTIMABLE").all()
)

check(
    "Supported-label feasibility reconciled",
    len(a05) == 9
    and a05["status"].eq("ESTIMABLE").sum() == 3
    and a05["status"].eq(
        "QUASI_COMPLETE_SEPARATION"
    ).sum() == 6
)

# ============================================================
# 3. RESIDUAL SEPARATION DIAGNOSTICS
# ============================================================

# Diagnose individual predictors and the joint design.
# No predictor is removed from a registered model.

separation_rows = []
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
        f"Fold {fold}: population",
        len(frame) == expected
        and frame["requirementID"].is_unique
    )

    supported = frame.loc[
        frame["any_training_absent_gold_label"].eq(0)
    ].copy()

    y = supported[OUTCOME].to_numpy(dtype=int)

    def diagnose(columns):

        x = supported[columns].to_numpy(dtype=float)

        std = x.std(axis=0)

        if np.any(std == 0):
            return "CONSTANT_PREDICTOR"

        z = (x - x.mean(axis=0)) / std

        design = np.column_stack([
            np.ones(len(z)),
            z
        ])

        if np.linalg.matrix_rank(design) < design.shape[1]:
            return "RANK_DEFICIENT"

        return detect_separation(design, y)

    for variable in DEFECTS + CONTROLS:

        separation_rows.append({
            "outer_fold": fold,
            "design": "SINGLE_PREDICTOR",
            "predictors": variable,
            "status": diagnose([variable]),
            "records": len(supported)
        })

    for defect in DEFECTS:

        status = diagnose([defect] + CONTROLS)

        previous = a05.loc[
            a05["outer_fold"].eq(fold)
            & a05["defect"].eq(defect)
        ]

        check(
            f"Fold {fold}/{defect}: previous model unique",
            len(previous) == 1
        )

        expected_status = (
            "NO_SEPARATION"
            if previous.iloc[0]["status"] == "ESTIMABLE"
            else previous.iloc[0]["status"]
        )

        check(
            f"Fold {fold}/{defect}: separation reproduced",
            status == expected_status
        )

        separation_rows.append({
            "outer_fold": fold,
            "design": "JOINT_A05",
            "predictors": ";".join([defect] + CONTROLS),
            "status": status,
            "records": len(supported)
        })

    # Inspect label cardinality and error support.

    for cardinality, part in supported.groupby(
        "gold_child_cardinality"
    ):

        support_rows.append({
            "outer_fold": fold,
            "gold_child_cardinality": int(cardinality),
            "records": len(part),
            "errors": int(part[OUTCOME].sum()),
            "correct": int(part[OUTCOME].eq(0).sum()),
            "components": part["leakage_group"].nunique(),
            "error_rate": float(part[OUTCOME].mean())
        })

separation = pd.DataFrame(separation_rows)
support = pd.DataFrame(support_rows)

check(
    "Twenty-seven separation diagnostics",
    len(separation) == 27
)

check(
    "Supported population reconciled",
    support["records"].sum() == 2525
)

save_csv(
    T / "08_residual_separation_diagnostics.csv",
    separation
)

save_csv(
    T / "08_supported_cardinality_error_profiles.csv",
    support
)

# ============================================================
# 4. REGULARIZATION STABILITY
# ============================================================

stability_rows = []

for (fold, defect), part in a04.groupby(
    ["outer_fold", "defect"]
):

    check(
        f"Fold {fold}/{defect}: fixed C grid",
        set(part["C"]) == {0.1, 1.0, 10.0}
        and len(part) == 3
    )

    rd = part["risk_difference"]

    stability_rows.append({
        "outer_fold": fold,
        "defect": defect,
        "minimum_rd": float(rd.min()),
        "maximum_rd": float(rd.max()),
        "rd_range": float(rd.max() - rd.min()),
        "direction_consistent": bool(
            rd.gt(0).all()
            or rd.lt(0).all()
            or rd.eq(0).all()
        ),
        "positive_settings": int(rd.gt(0).sum()),
        "negative_settings": int(rd.lt(0).sum())
    })

stability = pd.DataFrame(stability_rows)

save_csv(
    T / "08_regularization_stability.csv",
    stability
)

# ============================================================
# 5. MATCHED DEVELOPMENT EVIDENCE
# ============================================================

reference = a04.loc[a04["C"].eq(1.0)]

comparison = a01[[
    "outer_fold",
    "defect",
    "risk_difference"
]].rename(columns={
    "risk_difference": "A01_rd"
})

comparison = comparison.merge(
    reference[[
        "outer_fold",
        "defect",
        "risk_difference"
    ]].rename(columns={
        "risk_difference": "A04_rd"
    }),
    on=["outer_fold", "defect"],
    validate="one_to_one"
)

comparison = comparison.merge(
    a05[[
        "outer_fold",
        "defect",
        "status",
        "risk_difference"
    ]].rename(columns={
        "status": "A05_status",
        "risk_difference": "A05_rd"
    }),
    on=["outer_fold", "defect"],
    validate="one_to_one"
)

comparison["A04_minus_A01"] = (
    comparison["A04_rd"] - comparison["A01_rd"]
)

comparison["direction_reversal"] = (
    comparison["A01_rd"] * comparison["A04_rd"] < 0
)

check("Nine matched development comparisons", len(comparison) == 9)

save_csv(
    T / "08_matched_association_comparison.csv",
    comparison
)

primary = comparison.loc[
    comparison["defect"].eq("non_conformance")
].sort_values("outer_fold")

check(
    "Primary defect direction reversals reproduced",
    primary["direction_reversal"].sum() == 2
)

# ============================================================
# 6. FIGURES
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

# Figure 1: Unadjusted versus penalized associations.

positions = np.arange(3)

plt.figure(figsize=(8, 5))

plt.bar(
    positions - 0.18,
    primary["A01_rd"] * 100,
    width=0.36,
    label="A01: Unadjusted"
)

plt.bar(
    positions + 0.18,
    primary["A04_rd"] * 100,
    width=0.36,
    label="A04: Penalized adjusted"
)

plt.axhline(0, color="black", linewidth=0.8)
plt.axhline(3, linestyle="--", color="gray",
            label="Practical RD reference")

plt.xticks(positions, ["Fold 1", "Fold 2", "Fold 3"])
plt.ylabel("Risk difference (percentage points)")
plt.title("Development Non-conformance Associations")
plt.legend()

save_figure("08_non_conformance_adjustment_comparison.png")

# Figure 2: Sensitivity to regularization.

plt.figure(figsize=(8, 5))

for fold in [1, 2, 3]:

    part = a04.loc[
        a04["outer_fold"].eq(fold)
        & a04["defect"].eq("non_conformance")
    ].sort_values("C")

    plt.plot(
        part["C"],
        part["risk_difference"] * 100,
        marker="o",
        label=f"Fold {fold}"
    )

plt.xscale("log")
plt.xticks([0.1, 1, 10], ["0.1", "1", "10"])
plt.axhline(0, color="black", linewidth=0.8)
plt.xlabel("Regularization C")
plt.ylabel("Risk difference (percentage points)")
plt.title("Penalized Association Sensitivity")
plt.legend()

save_figure("08_regularization_sensitivity.png")

# Figure 3: Regression feasibility.

feasibility = pd.DataFrame({
    "model": ["A01", "A02", "A03", "A04", "A05"],
    "estimable": [9, 0, 0, 27, 3],
    "infeasible": [0, 9, 9, 0, 6]
})

plt.figure(figsize=(8, 5))

plt.bar(
    feasibility["model"],
    feasibility["estimable"],
    label="Estimable"
)

plt.bar(
    feasibility["model"],
    feasibility["infeasible"],
    bottom=feasibility["estimable"],
    label="Infeasible"
)

plt.ylabel("Development model attempts")
plt.title("Association Model Feasibility")
plt.legend()

save_figure("08_association_model_feasibility.png")

save_csv(
    T / "08_association_model_feasibility.csv",
    feasibility
)

# ============================================================
# 7. METHODOLOGICAL DECISION PROPOSAL
# ============================================================

proposal = {
    "research_name": "DSHC",
    "primary_hypothesis_changed": False,
    "primary_model": "A02",
    "primary_model_replaced": False,
    "primary_analysis_if_separated": "Report infeasible",
    "A03_role": "Original adjustment sensitivity",
    "A04_role": "Exploratory penalized sensitivity",
    "A05_role": "Restricted-population sensitivity",
    "A04_reference_C": 1.0,
    "A04_sensitivity_C": [0.1, 1.0, 10.0],
    "selection_based_on_effect_direction": False,
    "negative_development_findings_preserved": True,
    "automatic_covariate_removal": False,
    "primary_hypothesis_status": "UNTESTED",
    "sensitivity_protocol_approved": False,
    "formal_hypothesis_testing_performed": False,
    "outer_test_access": False,
    "reserved_calibration_access": False
}

save_json(
    C / "08_methodological_decision_proposal.json",
    proposal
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
    T / "08_development_diagnostic_validation_checks.csv",
    CHECKS
)

# ============================================================
# 9. MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",
    "phase": 5,
    "script": "08",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,
    "separation_diagnostics": len(separation),
    "regularization_diagnostics": len(stability),
    "matched_association_comparisons": len(comparison),
    "primary_direction_reversals": 2,
    "figures_generated": 3,
    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,
    "development_diagnostics_completed": True,
    "primary_model_changed": False,
    "negative_findings_preserved": True,
    "sensitivity_protocol_approved": False,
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
    V / "08_development_diagnostics_manifest.json",
    manifest
)

# ============================================================
# 10. COMPACT TERMINAL SUMMARY
# ============================================================

display = primary[[
    "outer_fold", "A01_rd", "A04_rd", "A05_rd"
]].copy()

for column in ["A01_rd", "A04_rd", "A05_rd"]:
    display[column] *= 100

single = separation.loc[
    separation["design"].eq("SINGLE_PREDICTOR")
    & separation["status"].ne("NO_SEPARATION")
]

report = f"""
========================================================================
08 | FINAL DEVELOPMENT DIAGNOSTICS SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Separation diagnostics       : {len(separation)}
Regularization diagnostics   : {len(stability)}
Matched comparisons          : {len(comparison)}
Primary direction reversals  : 2
Figures generated            : 3
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

PRIMARY ASSOCIATIONS (percentage points)
{display.round(4).to_string(index=False)}

SINGLE-PREDICTOR SEPARATION
{single[["outer_fold", "predictors", "status"]].to_string(index=False)}

RESEARCH STATUS
Development diagnostics      : COMPLETED
Original primary model       : PRESERVED
Negative findings            : PRESERVED
Sensitivity protocol approval: PENDING
Formal hypothesis testing    : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

print(report)

(
    OUT / "reports/08_development_diagnostics_report.txt"
).write_text(report)
