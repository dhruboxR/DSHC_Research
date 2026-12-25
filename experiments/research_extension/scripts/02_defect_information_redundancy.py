from pathlib import Path
import hashlib
import json
import re

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score
from sklearn.metrics import roc_auc_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE = Path("experiments/independent_evaluation")
WORK = Path("experiments/research_extension")

TABLES = WORK / "outputs/tables"
VALIDATED = WORK / "outputs/validated"
FIGURES = WORK / "outputs/figures"

PREVIOUS = VALIDATED / "01_failure_analysis_manifest.json"

EXPECTED_HASH = (
    "6810213b9d0127fe2484f2451adb4a0b"
    "15d96733559654e8f677c30f7cf2b564"
)

CHECKS = []
SOURCES = {}
SAVED = []


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed
    })

    if not passed:
        raise RuntimeError(name)


def verify(path, digest):

    check(
        f"Verified: {path}",
        Path(path).is_file()
        and sha256(path) == digest
    )

    SOURCES[str(path)] = digest


def save_table(frame, name):

    path = TABLES / f"02_{name}.csv"

    frame.to_csv(path, index=False)
    SAVED.append(path)


def correlation(a, b, method):

    if len(a) < 2:
        return np.nan

    a = pd.Series(a)
    b = pd.Series(b)

    if a.nunique() < 2 or b.nunique() < 2:
        return np.nan

    return a.corr(b, method=method)


def ranking_metrics(y, scores):

    if len(np.unique(y)) < 2:
        return np.nan, np.nan

    return (
        average_precision_score(y, scores),
        roc_auc_score(y, scores)
    )


print("=" * 72)
print("DSHC RESEARCH")
print("PHASE 11 | EXTENDED DSHC RESEARCH")
print("02 | DEFECT INFORMATION REDUNDANCY")
print("=" * 72)

# 1. Verify inherited research artifacts.

verify(PREVIOUS, EXPECTED_HASH)

previous = json.loads(PREVIOUS.read_text())

for path, digest in previous["source_artifacts"].items():
    verify(path, digest)

for item in previous["exported_artifacts"]:
    verify(item["path"], item["sha256"])

# 2. Recover locked evaluation records.

outcome_path = (
    BASE / "outputs/validated/"
    "phase10_outer_test_outcome_manifest.json"
)

outcome = json.loads(outcome_path.read_text())

frames = []

for fold in [1, 2, 3]:

    filename = (
        f"test_outer_{fold:02d}_evaluation_supervision.csv"
    )

    matches = [
        item for item in outcome["exported_artifacts"]
        if Path(item["path"]).name == filename
    ]

    check(
        f"Fold {fold}: unique evaluation artifact",
        len(matches) == 1
    )

    item = matches[0]

    verify(item["path"], item["sha256"])

    frame = pd.read_csv(
        item["path"],
        dtype={"requirementID": str}
    ).copy()

    frame["diagnostic_fold"] = fold

    frames.append(frame)

data = pd.concat(frames, ignore_index=True)

check(
    "Complete unique population",
    len(data) == 1726
    and data["requirementID"].is_unique
)

y = data["child_exact_set_error"].to_numpy(dtype=int)
defect = data["non_conformance"].to_numpy(dtype=int)

check("Original error count", y.sum() == 1393)
check("Original defect count", defect.sum() == 1138)

# 3. Recover model scores using original performance results.

reference_path = (
    BASE / "outputs/tables/"
    "phase10_02C_empirical_probability_metrics.csv"
)

reference = pd.read_csv(reference_path)

SOURCES[str(reference_path)] = sha256(reference_path)

reference = reference.loc[
    reference["fold"].astype(str).eq("POOLED")
].set_index("model")

scores = {}
score_register = []


def recover_score(model):

    target = defect if model == "D02" else y

    pattern = re.compile(
        rf"(?<![A-Z0-9]){model}(?![A-Z0-9])",
        flags=re.IGNORECASE
    )

    candidates = [
        col for col in data.columns
        if pattern.search(col)
        and "recalibrat" not in col.lower()
    ]

    valid = []

    for column in candidates:

        values = pd.to_numeric(
            data[column],
            errors="coerce"
        ).to_numpy(dtype=float)

        if (
            not np.isfinite(values).all()
            or (values < 0).any()
            or (values > 1).any()
        ):
            continue

        ap, auc = ranking_metrics(target, values)

        brier = np.mean((values - target) ** 2)

        expected = reference.loc[model]

        if np.allclose(
            [ap, auc, brier],
            [
                expected["average_precision"],
                expected["auroc"],
                expected["brier_score"]
            ],
            atol=1e-9,
            rtol=0
        ):

            valid.append((column, values))

    check(
        f"{model}: original score metrics reproduced",
        len(valid) > 0
    )

    if len(valid) > 1:

        check(
            f"{model}: duplicate score candidates identical",
            all(
                np.array_equal(values, valid[0][1])
                for _, values in valid[1:]
            )
        )

    column, values = sorted(
        valid,
        key=lambda item: item[0]
    )[0]

    score_register.append({
        "model": model,
        "source_column": column,
        "verification": "AP_AUROC_BRIER_MATCH"
    })

    print(f"Recovered {model}: {column}")

    return values


for model in ["D02", "E00", "E03", "E04"]:
    scores[model] = recover_score(model)

# 4. Recover empty child prediction status.

prediction_columns = [
    col for col in data.columns
    if col.startswith("pred__child__")
]

check(
    "Complete predicted child taxonomy",
    len(prediction_columns) == 40
)

predictions = data[prediction_columns].to_numpy(dtype=int)

empty = predictions.sum(axis=1) == 0

check(
    "Original empty prediction count",
    empty.sum() == 1265
)

check(
    "Empty predictions are exact-set errors",
    (y[empty] == 1).all()
)

# 5. Score redundancy diagnostics.

correlation_rows = []

populations = [
    ("POOLED", np.ones(len(data), dtype=bool)),
    ("NONEMPTY", ~empty)
]

for fold in [1, 2, 3]:

    populations.append((
        f"FOLD_{fold}",
        data["diagnostic_fold"].eq(fold).to_numpy()
    ))

pairs = [
    ("D02", "E00"),
    ("D02", "E03"),
    ("D02", "E04"),
    ("E00", "E03"),
    ("E03", "E04")
]

for scope, mask in populations:

    for first, second in pairs:

        a = scores[first][mask]
        b = scores[second][mask]

        correlation_rows.append({
            "scope": scope,
            "records": int(mask.sum()),
            "score_1": first,
            "score_2": second,
            "pearson": correlation(a, b, "pearson"),
            "spearman": correlation(a, b, "spearman"),
            "mean_absolute_difference": np.mean(
                np.abs(a - b)
            )
        })

correlations = pd.DataFrame(correlation_rows)

# 6. Error-ranking performance by prediction availability.

subgroup_rows = []

subgroups = [
    ("ALL_REQUIREMENTS", np.ones(len(data), dtype=bool)),
    ("EMPTY_PREDICTION", empty),
    ("NONEMPTY_PREDICTION", ~empty)
]

for scope, mask in subgroups:

    target = y[mask]

    for model, values in scores.items():

        ap, auc = ranking_metrics(
            target,
            values[mask]
        )

        subgroup_rows.append({
            "scope": scope,
            "model": model,
            "records": int(mask.sum()),
            "error_records": int(target.sum()),
            "error_prevalence": target.mean(),
            "error_detection_ap": ap,
            "error_detection_auroc": auc,
            "estimable": len(np.unique(target)) == 2
        })

subgroup_results = pd.DataFrame(subgroup_rows)

# 7. Matched incremental AP comparison.

increment_rows = []

for scope, mask in populations:

    target = y[mask]

    control_ap, control_auc = ranking_metrics(
        target,
        scores["E03"][mask]
    )

    defect_ap, defect_auc = ranking_metrics(
        target,
        scores["E04"][mask]
    )

    difference = (
        scores["E04"][mask]
        - scores["E03"][mask]
    )

    increment_rows.append({
        "scope": scope,
        "records": int(mask.sum()),
        "error_prevalence": target.mean(),
        "E03_AP": control_ap,
        "E04_AP": defect_ap,
        "AP_gain": defect_ap - control_ap,
        "AUROC_gain": defect_auc - control_auc,
        "mean_absolute_score_change": np.abs(
            difference
        ).mean(),
        "mean_signed_score_change": difference.mean()
    })

increment_results = pd.DataFrame(increment_rows)

# 8. Defect-error relationship within conventional risk strata.

risk_band = pd.cut(
    scores["E03"],
    bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
    labels=[
        "0-20%",
        "20-40%",
        "40-60%",
        "60-80%",
        "80-100%"
    ],
    include_lowest=True
)

check(
    "All conventional risk scores assigned",
    not pd.isna(risk_band).any()
)

stratum_rows = []

for scope, mask in populations:

    for band in risk_band.categories:

        selected = mask & (risk_band == band)

        if not selected.any():
            continue

        low = selected & (scores["D02"] < 0.5)
        high = selected & (scores["D02"] >= 0.5)

        low_count = int(low.sum())
        high_count = int(high.sum())

        low_error = (
            y[low].mean() if low_count else np.nan
        )

        high_error = (
            y[high].mean() if high_count else np.nan
        )

        stratum_rows.append({
            "scope": scope,
            "E03_risk_stratum": band,
            "records": int(selected.sum()),
            "low_defect_score_records": low_count,
            "high_defect_score_records": high_count,
            "low_defect_score_error_rate": low_error,
            "high_defect_score_error_rate": high_error,
            "descriptive_risk_difference": (
                high_error - low_error
            )
        })

strata = pd.DataFrame(stratum_rows)

check(
    "Pooled risk strata account for all requirements",
    strata.loc[
        strata["scope"].eq("POOLED"),
        "records"
    ].sum() == 1726
)

# 9. Save diagnostic results.

save_table(
    pd.DataFrame(score_register),
    "score_source_register"
)

save_table(correlations, "score_correlation_profiles")

save_table(
    subgroup_results,
    "prediction_availability_performance"
)

save_table(
    increment_results,
    "incremental_error_detection_profiles"
)

save_table(strata, "conditional_risk_strata")

# 10. Draw redundancy diagnostic figure.

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

axes[0].scatter(
    scores["D02"],
    scores["E03"],
    s=9,
    alpha=0.35,
    color="#3568A8",
    rasterized=True
)

axes[0].set_xlabel("Predicted defect probability (D02)")
axes[0].set_ylabel("Conventional error score (E03)")
axes[0].set_title("Defect and conventional error scores")

axes[1].scatter(
    scores["E03"],
    scores["E04"],
    s=9,
    alpha=0.35,
    color="#D18B32",
    rasterized=True
)

axes[1].plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="#83909E"
)

axes[1].set_xlabel("Conventional error score (E03)")
axes[1].set_ylabel("Defect-informed error score (E04)")
axes[1].set_title("Incremental score changes")

for ax in axes:

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.15)

fig.tight_layout()

for suffix in ["png", "pdf"]:

    path = FIGURES / f"02_defect_information_redundancy.{suffix}"

    fig.savefig(path, dpi=300, bbox_inches="tight")

    SAVED.append(path)

plt.close(fig)

# 11. Register exploratory protocol and manifest.

protocol = {
    "research_name": "DSHC",
    "phase": 11,
    "analysis": "DEFECT_INFORMATION_REDUNDANCY",
    "research_role": "POST_TEST_EXPLORATORY",
    "risk_strata_edges": [0, 0.2, 0.4, 0.6, 0.8, 1],
    "defect_score_split": 0.5,
    "single_class_ranking_metrics": "UNDEFINED",
    "correlations_are_causal_evidence": False,
    "additional_model_training": False,
    "original_primary_results_changed": False
}

protocol_path = (
    WORK / "configs/02_redundancy_protocol.json"
)

protocol_path.write_text(
    json.dumps(protocol, indent=2)
)

SAVED.append(protocol_path)

validation_path = (
    VALIDATED / "02_redundancy_validation_checks.csv"
)

pd.DataFrame(CHECKS).to_csv(
    validation_path,
    index=False
)

SAVED.append(validation_path)

SOURCES[str(Path(__file__))] = sha256(__file__)

manifest = {
    "research_name": "DSHC",
    "phase": 11,
    "status": "EXPLORATORY_REDUNDANCY_ANALYSIS_COMPLETED",
    "records": 1726,
    "additional_model_training": False,
    "source_artifacts": SOURCES,
    "exported_artifacts": [
        {
            "path": str(path),
            "sha256": sha256(path)
        }
        for path in SAVED
    ]
}

manifest_path = (
    VALIDATED / "02_redundancy_manifest.json"
)

manifest_path.write_text(
    json.dumps(manifest, indent=2)
)

# 12. Final summary.

print("\n" + "=" * 72)
print("02 | FINAL REDUNDANCY ANALYSIS SUMMARY")
print("=" * 72)

print(f"Requirements analyzed        : {len(data)}")
print(f"Empty predictions            : {empty.sum()}")
print(f"Nonempty predictions         : {(~empty).sum()}")
print(f"Score correlation profiles   : {len(correlations)}")
print(f"Subgroup performance profiles: {len(subgroup_results)}")
print(f"Conditional risk profiles     : {len(strata)}")
print(f"Validation checks             : {len(CHECKS)}")
print("Failed validation checks      : 0")

print("\nPOOLED SCORE CORRELATIONS")
print(
    correlations.loc[
        correlations["scope"].eq("POOLED")
    ].to_string(index=False)
)

print("\nNONEMPTY PREDICTION ERROR DETECTION")
print(
    subgroup_results.loc[
        subgroup_results["scope"].eq("NONEMPTY_PREDICTION")
    ].to_string(index=False)
)

print("\nINCREMENTAL ERROR DETECTION")
print(increment_results.to_string(index=False))

print("\nPOOLED CONDITIONAL RISK STRATA")
print(
    strata.loc[
        strata["scope"].eq("POOLED")
    ].to_string(index=False)
)

print("\nRESEARCH STATUS")
print("Defect score redundancy       : ANALYZED")
print("Original Phase 10 research    : PRESERVED")
print("Research role                 : EXPLORATORY")
print("Additional model training     : NO")
print("Oracle defect evaluation      : PENDING")
print("Frozen artifacts modified     : NO")

print("\nManifest checksum:")
print(sha256(manifest_path))

print("\n" + "=" * 72)
print("02 | DEFECT INFORMATION REDUNDANCY COMPLETED")
print("=" * 72)
