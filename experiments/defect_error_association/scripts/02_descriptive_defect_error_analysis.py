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

DEFECTS = {
    "non_conformance": "Non-conformance",
    "non_singularity": "Non-singularity",
    "ambiguity_cue_present": "Ambiguity cues"
}

OUTCOMES = [
    "child_exact_set_error",
    "child_omission",
    "child_commission",
    "parent_exact_set_error",
    "empty_child_prediction"
]

PRIMARY = "child_exact_set_error"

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


def save_figure(name):

    path = F / name

    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    SAVED.append(path)


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 5 | DEFECT-ERROR ASSOCIATION")
print("02 | DESCRIPTIVE DEFECT-ERROR ANALYSIS")
print("=" * 72)

# ============================================================
# 1. ARTIFACT INTEGRITY
# ============================================================

for directory in [BASE / "outputs/validated", V]:

    for path in sorted(directory.glob("*manifest.json")):

        if directory == V and path.name.startswith("02_"):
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

            assert sha256(ROOT / relative) == expected, relative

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
    "Development association analysis authorized",
    authorization["development_implementation_allowed"]
    and authorization["gold_defects_allowed_for_association_analysis"]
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
# 2. LOAD DEVELOPMENT DATASETS
# ============================================================

datasets = {}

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

    for column in list(DEFECTS) + OUTCOMES:

        check(
            f"Fold {fold}: binary variable {column}",
            frame[column].isin([0, 1]).all()
        )

    datasets[fold] = frame

check(
    "All development slots available",
    sum(map(len, datasets.values())) == 2573
)

# ============================================================
# 3. CONTINGENCY TABLE ANALYSIS
# ============================================================

def safe_ratio(numerator, denominator):

    if denominator == 0:
        return np.nan

    return float(numerator / denominator)


def descriptive_association(frame, defect, outcome):

    exposed = frame[defect].eq(1)
    error = frame[outcome].eq(1)

    a = int((exposed & error).sum())
    b = int((exposed & ~error).sum())
    c = int((~exposed & error).sum())
    d = int((~exposed & ~error).sum())

    risk_exposed = safe_ratio(a, a + b)
    risk_unexposed = safe_ratio(c, c + d)

    rd = risk_exposed - risk_unexposed

    rr = safe_ratio(
        risk_exposed,
        risk_unexposed
    )

    odds_ratio = safe_ratio(a * d, b * c)

    positive_components = set(
        frame.loc[exposed, "leakage_group"]
    )

    negative_components = set(
        frame.loc[~exposed, "leakage_group"]
    )

    return {
        "records": len(frame),
        "defect_present": a + b,
        "defect_absent": c + d,
        "defect_present_error": a,
        "defect_present_correct": b,
        "defect_absent_error": c,
        "defect_absent_correct": d,
        "risk_defect_present": risk_exposed,
        "risk_defect_absent": risk_unexposed,
        "risk_difference": rd,
        "risk_ratio": rr,
        "odds_ratio": odds_ratio,
        "defect_positive_components": len(
            positive_components
        ),
        "defect_negative_components": len(
            negative_components
        ),
        "mixed_defect_components": len(
            positive_components & negative_components
        ),
        "zero_contingency_cell": min(a, b, c, d) == 0
    }


rows = []

for fold, frame in datasets.items():

    for defect in DEFECTS:

        for outcome in OUTCOMES:

            result = descriptive_association(
                frame, defect, outcome
            )

            check(
                f"Fold {fold}/{defect}/{outcome}: contingency count",
                sum([
                    result["defect_present_error"],
                    result["defect_present_correct"],
                    result["defect_absent_error"],
                    result["defect_absent_correct"]
                ]) == len(frame)
            )

            rows.append({
                "outer_fold": fold,
                "defect": defect,
                "outcome": outcome,
                **result
            })

results = pd.DataFrame(rows)

check(
    "Expected descriptive comparison count",
    len(results) == 45
)

save_csv(
    T / "02_fold_specific_defect_error_associations.csv",
    results
)

primary = results.loc[
    results["outcome"].eq(PRIMARY)
].copy()

save_csv(
    T / "02_primary_outcome_associations.csv",
    primary
)

# ============================================================
# 4. CROSS-FOLD DESCRIPTIVE SUMMARY
# ============================================================

summary_rows = []

for defect in DEFECTS:

    subset = primary.loc[
        primary["defect"].eq(defect)
    ]

    rd = subset["risk_difference"]

    summary_rows.append({
        "defect": defect,
        "folds": len(subset),
        "mean_fold_risk_present": subset[
            "risk_defect_present"
        ].mean(),
        "mean_fold_risk_absent": subset[
            "risk_defect_absent"
        ].mean(),
        "mean_fold_risk_difference": rd.mean(),
        "minimum_fold_risk_difference": rd.min(),
        "maximum_fold_risk_difference": rd.max(),
        "positive_association_folds": int(rd.gt(0).sum()),
        "negative_association_folds": int(rd.lt(0).sum()),
        "zero_association_folds": int(rd.eq(0).sum()),
        "undefined_risk_differences": int(rd.isna().sum()),
        "interpretation_scope": "Descriptive development only"
    })

summary = pd.DataFrame(summary_rows)

save_csv(
    T / "02_cross_fold_descriptive_summary.csv",
    summary
)

# ============================================================
# 5. DEFECT OVERLAP ANALYSIS
# ============================================================

overlap_rows = []

for fold, frame in datasets.items():

    defect_count = frame[list(DEFECTS)].sum(axis=1)

    for count in range(4):

        subset = frame.loc[defect_count.eq(count)]

        overlap_rows.append({
            "outer_fold": fold,
            "defect_count": count,
            "records": len(subset),
            "classification_errors": int(
                subset[PRIMARY].sum()
            ),
            "classification_error_rate": (
                float(subset[PRIMARY].mean())
                if len(subset) else np.nan
            )
        })

overlap = pd.DataFrame(overlap_rows)

save_csv(
    T / "02_defect_count_error_profiles.csv",
    overlap
)

check(
    "Defect overlap population reconciled",
    overlap["records"].sum() == 2573
)

# ============================================================
# 6. FIGURES
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

# Figure 1: Primary defect error rates

nc = primary.loc[
    primary["defect"].eq("non_conformance")
].sort_values("outer_fold")

positions = np.arange(3)
width = 0.35

plt.figure(figsize=(8, 5))

plt.bar(
    positions - width / 2,
    nc["risk_defect_absent"] * 100,
    width,
    label="Non-conformance absent"
)

plt.bar(
    positions + width / 2,
    nc["risk_defect_present"] * 100,
    width,
    label="Non-conformance present"
)

plt.xticks(positions, ["Fold 1", "Fold 2", "Fold 3"])
plt.ylabel("Child exact-set error rate (%)")
plt.ylim(0, 110)
plt.title("Non-conformance and Classification Error")
plt.legend()

save_figure("02_non_conformance_error_rates.png")

# Figure 2: Risk differences across defects

plt.figure(figsize=(9, 5))

for index, defect in enumerate(DEFECTS):

    subset = primary.loc[
        primary["defect"].eq(defect)
    ].sort_values("outer_fold")

    plt.bar(
        positions + (index - 1) * 0.25,
        subset["risk_difference"] * 100,
        width=0.25,
        label=DEFECTS[defect]
    )

plt.axhline(0, color="black", linewidth=0.8)
plt.xticks(positions, ["Fold 1", "Fold 2", "Fold 3"])
plt.ylabel("Risk difference (percentage points)")
plt.title("Descriptive Defect-Error Associations")
plt.legend()

save_figure("02_defect_error_risk_differences.png")

# Figure 3: Contingency tables for primary defect

fig, axes = plt.subplots(1, 3, figsize=(11, 4))

for ax, (_, row) in zip(axes, nc.iterrows()):

    matrix = np.array([
        [
            row["defect_absent_correct"],
            row["defect_absent_error"]
        ],
        [
            row["defect_present_correct"],
            row["defect_present_error"]
        ]
    ])

    ax.imshow(matrix, cmap="Blues")

    for i in range(2):
        for j in range(2):

            ax.text(
                j, i, int(matrix[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[i, j] > matrix.max() / 2
                    else "black"
                )
            )

    ax.set_xticks([0, 1], ["Correct", "Error"])
    ax.set_yticks([0, 1], ["NC absent", "NC present"])
    ax.set_title(f"Fold {int(row['outer_fold'])}")

fig.suptitle("Non-conformance Contingency Tables")

save_figure("02_non_conformance_contingency_tables.png")

# Figure 4: Number of defects and error rate

plt.figure(figsize=(8, 5))

for fold in datasets:

    subset = overlap.loc[
        overlap["outer_fold"].eq(fold)
    ]

    plt.plot(
        subset["defect_count"],
        subset["classification_error_rate"] * 100,
        marker="o",
        label=f"Fold {fold}"
    )

plt.xticks(range(4))
plt.xlabel("Number of annotated defects or cues")
plt.ylabel("Classification error rate (%)")
plt.title("Defect Count and Classification Error")
plt.legend()

save_figure("02_defect_count_error_relationship.png")

# ============================================================
# 7. FINAL VALIDATION
# ============================================================

check(
    "Nine primary outcome comparisons",
    len(primary) == 9
)

check(
    "Primary exposed and unexposed populations available",
    primary["defect_present"].gt(0).all()
    and primary["defect_absent"].gt(0).all()
)

check(
    "Primary risk differences within valid range",
    primary["risk_difference"].between(-1, 1).all()
)

check(
    "Primary risk differences reproduced",
    np.allclose(
        primary["risk_difference"],
        primary["risk_defect_present"]
        - primary["risk_defect_absent"]
    )
)

check(
    "Four figures generated",
    sum(path.suffix == ".png" for path in SAVED) == 4
)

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
    T / "02_descriptive_analysis_validation_checks.csv",
    CHECKS
)

# ============================================================
# 8. MANIFEST
# ============================================================

manifest = {
    "research_name": "DSHC",
    "phase": 5,
    "script": "02",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "verified_inherited_artifacts": len(VERIFIED),
    "frozen_artifacts_verified": 422,
    "development_oof_slots": 2573,
    "descriptive_comparisons": len(results),
    "primary_outcome_comparisons": len(primary),
    "figures_generated": 4,
    "validation_checks": len(CHECKS),
    "all_validation_checks_passed": True,
    "descriptive_association_completed": True,
    "association_models_fitted": False,
    "independent_record_pooling_performed": False,
    "empirical_hypotheses_tested": False,
    "causal_association_claimed": False,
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
    V / "02_descriptive_defect_error_manifest.json",
    manifest
)

# ============================================================
# 9. COMPACT TERMINAL OUTPUT
# ============================================================

display = primary[[
    "outer_fold",
    "defect",
    "risk_defect_present",
    "risk_defect_absent",
    "risk_difference"
]].copy()

for column in [
    "risk_defect_present",
    "risk_defect_absent",
    "risk_difference"
]:
    display[column] *= 100

display = display.rename(columns={
    "risk_defect_present": "present_pct",
    "risk_defect_absent": "absent_pct",
    "risk_difference": "RD_pp"
})

report = f"""
========================================================================
02 | FINAL DESCRIPTIVE ASSOCIATION SUMMARY
========================================================================
Inherited artifacts verified : {len(VERIFIED)}
Frozen artifacts verified    : 422
Development OOF slots        : 2573
Descriptive comparisons      : {len(results)}
Primary outcome comparisons  : {len(primary)}
Figures generated            : 4
Validation checks            : {len(CHECKS)}
Failed validation checks     : 0

PRIMARY OUTCOME ASSOCIATIONS
{display.round(3).to_string(index=False)}

RESEARCH STATUS
Descriptive analysis         : COMPLETED
Adjusted association          : PENDING
Association model fitting    : NOT STARTED
Formal hypothesis testing    : BLOCKED
Reserved calibration access  : BLOCKED
Outer test access            : BLOCKED
Frozen artifacts modified    : NO
"""

print(report)

(
    OUT / "reports/02_descriptive_defect_error_analysis_report.txt"
).write_text(report)
